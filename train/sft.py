"""SFT：只对 assistant 回复计算 loss。

数据：jsonl，每行 {"messages": [...], "style": ..., "task": ...}；
有 style 字段且 messages 中没有 system 时，自动在开头插入风格 token。

    python -m train.sft --config configs/sft_chat.yaml
    torchrun --nproc_per_node=8 -m train.sft --config configs/sft_style.yaml

backend=hf 时加载 HF 模型（如 Qwen3-0.6B）作为微调对照线，风格 token 会被加入词表。
"""
import argparse
import math
import os
import random

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from data_pipeline.textutil import read_jsonl
from model.generation import generate
from model.io import load_model, save_model
from tokenizer.chat import IGNORE, encode_prompt, encode_sft, style_message
from tokenizer.special import IM_END, PAD, STYLES, TASKS

from .common import (Dist, Logger, autocast_ctx, build_optimizer, cosine_lr, load_config, save_state,
                     seed_all, unwrap)


def prepare_messages(row: dict) -> list[dict]:
    msgs = row["messages"]
    if row.get("style") and not any(m["role"] == "system" for m in msgs):
        msgs = style_message(row["style"], row.get("task")) + msgs
    return msgs


def load_examples(path: str, tok, max_len: int, desc: str):
    out = []
    for row in tqdm(read_jsonl(path), desc=desc):
        ids, labels = encode_sft(tok, prepare_messages(row), max_len)
        if any(l != IGNORE for l in labels):
            out.append((ids, labels))
    return out


def batches(examples, bs: int, pad_id: int, shuffle: bool, seed: int, rank: int, world: int):
    """按长度分桶：先打乱，再在 100 个 batch 的窗口内按长度排序，减少 padding。"""
    idx = list(range(len(examples)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    if world > 1:
        # 每个 rank 的 batch 数必须一致，否则 DDP 会卡住
        idx = idx[: len(idx) // (world * bs) * (world * bs)]
    idx = idx[rank::world]
    win = bs * 100
    groups = []
    for i in range(0, len(idx), win):
        chunk = sorted(idx[i : i + win], key=lambda j: len(examples[j][0]))
        groups += [chunk[k : k + bs] for k in range(0, len(chunk), bs)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        L = max(len(examples[j][0]) for j in g)
        x = torch.full((len(g), L), pad_id, dtype=torch.long)
        y = torch.full((len(g), L), IGNORE, dtype=torch.long)
        for r, j in enumerate(g):
            ids, labels = examples[j]
            x[r, : len(ids)] = torch.tensor(ids)
            y[r, : len(labels)] = torch.tensor(labels)
        yield x, y


class NativeBackend:
    def __init__(self, cfg, device):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(cfg["tokenizer"])
        self.model = load_model(cfg["init_from"], device=device)
        self.max_len = min(cfg.get("max_len", 10**9), self.model.config.max_seq_len)

    def loss(self, model, x, y):
        return model(x, labels=y)[1]

    def save(self, model, out_dir):
        save_model(unwrap(model), os.path.join(out_dir, "model.pt"))

    def respond(self, model, messages) -> str:
        stop = (self.tok.token_to_id(IM_END),)
        ids = generate(unwrap(model), encode_prompt(self.tok, messages), max_new_tokens=160,
                       temperature=0.7, stop_ids=stop)
        unwrap(model).train()
        return self.tok.decode(ids)


class HFBackend:
    """微调对照线。Qwen 系列本身就是 ChatML，可直接复用同一套编码。"""

    def __init__(self, cfg, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.hf_tok = AutoTokenizer.from_pretrained(cfg["init_from"])
        self.hf_tok.add_special_tokens({"additional_special_tokens": list(STYLES.values()) + list(TASKS.values())})
        self.tok = self.hf_tok.backend_tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(cfg["init_from"], dtype=torch.float32)
        self.model.resize_token_embeddings(len(self.hf_tok))
        self.model.to(device)
        self.max_len = cfg.get("max_len", 1024)

    def loss(self, model, x, y):
        return model(input_ids=x, labels=y).loss

    def save(self, model, out_dir):
        unwrap(model).save_pretrained(os.path.join(out_dir, "hf"))
        self.hf_tok.save_pretrained(os.path.join(out_dir, "hf"))

    def respond(self, model, messages) -> str:
        m = unwrap(model)
        m.eval()
        ids = torch.tensor([encode_prompt(self.tok, messages)], device=m.device)
        out = m.generate(ids, max_new_tokens=160, do_sample=True, temperature=0.7,
                         eos_token_id=self.hf_tok.convert_tokens_to_ids(IM_END))
        m.train()
        return self.hf_tok.decode(out[0, ids.size(1):], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    d = Dist()
    seed_all(cfg["seed"])
    device = d.device
    ctx = autocast_ctx(device, cfg["dtype"])
    out_dir = cfg["out_dir"]
    log = Logger(out_dir, cfg, d.master)

    backend = (HFBackend if cfg.get("backend") == "hf" else NativeBackend)(cfg, device)
    model = backend.model
    pad_id = backend.tok.token_to_id(PAD) if backend.tok.token_to_id(PAD) is not None else 0

    train = load_examples(cfg["train_file"], backend.tok, backend.max_len, "encode train")
    val = load_examples(cfg["val_file"], backend.tok, backend.max_len, "encode val") if cfg.get("val_file") else []

    bs = cfg["micro_batch_size"]
    accum = max(1, cfg["grad_accum"] // d.world)
    steps_per_epoch = math.ceil(len(train) / d.world / bs / accum)
    max_steps = steps_per_epoch * cfg["epochs"]
    if d.master:
        print(f"train={len(train)} val={len(val)} steps/epoch={steps_per_epoch} total={max_steps}")

    optimizer = build_optimizer(model, cfg["lr"], cfg["weight_decay"], cfg.get("betas", [0.9, 0.95]), device)
    if d.enabled:
        model = DDP(model, device_ids=[d.local_rank])
    model.train()

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = n = 0
        for x, y in batches(val, bs, pad_id, False, 0, d.rank, d.world):
            with ctx:
                tot += backend.loss(model, x.to(device), y.to(device)).item()
            n += 1
        model.train()
        v = torch.tensor(tot / max(n, 1), device=device)
        return d.all_reduce_mean(v).item()

    step = 0
    for epoch in range(cfg["epochs"]):
        it = batches(train, bs, pad_id, True, cfg["seed"] + epoch, d.rank, d.world)
        done = False
        while not done:
            lr = cosine_lr(step, max_steps, cfg["lr"], cfg["min_lr"], cfg["warmup_steps"])
            for g in optimizer.param_groups:
                g["lr"] = lr
            loss_acc = 0.0
            for micro in range(accum):
                try:
                    x, y = next(it)
                except StopIteration:
                    done = True
                    break
                if d.enabled:
                    model.require_backward_grad_sync = micro == accum - 1
                with ctx:
                    loss = backend.loss(model, x.to(device), y.to(device))
                (loss / accum).backward()
                loss_acc += loss.item() / accum
            if loss_acc == 0.0:
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % cfg["log_interval"] == 0:
                log.log(step, epoch=epoch, loss=loss_acc, lr=lr)
            if val and step % cfg["eval_interval"] == 0:
                log.log(step, val_loss=evaluate())

        if val:
            log.log(step, epoch=epoch, val_loss=evaluate())
        if d.master:
            for p in cfg.get("sample_prompts", []):
                msgs = style_message(p.get("style"), p.get("task")) + [{"role": "user", "content": p["user"]}]
                log.text(step, f"[{p.get('style')}/{p.get('task', 'chat')}] {p['user']}", backend.respond(model, msgs))
            if cfg.get("backend") != "hf":
                save_state(os.path.join(out_dir, "state.pt"), model, optimizer, step)
        d.barrier()

    if d.master:
        backend.save(model, out_dir)
        print(f"done -> {out_dir}")
    d.close()


if __name__ == "__main__":
    main()
