"""从零预训练。

单卡:  python -m train.pretrain --config configs/pretrain.yaml
多卡:  torchrun --nproc_per_node=8 -m train.pretrain --config configs/pretrain.yaml
覆盖:  ... --set max_steps=100 micro_batch_size=4
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from model.config import ModelConfig
from model.generation import generate
from model.io import save_model
from model.modeling import CausalLM

from .common import (Dist, Logger, autocast_ctx, build_optimizer, cosine_lr, load_config, save_state,
                     seed_all, unwrap)


class TokenBin:
    """uint16 token 流，随机取长度为 seq_len 的窗口（模型内部做错位，labels 即输入本身）。"""

    def __init__(self, path: str, seq_len: int, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        assert len(self.data) > seq_len, f"{path} 太小"

    def batch(self, bs: int, device):
        ix = self.rng.integers(0, len(self.data) - self.seq_len + 1, size=bs)
        x = torch.from_numpy(np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix]))
        if str(device).startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
        return x


@torch.no_grad()
def evaluate(model, val_sets: dict, n_batches: int, bs: int, device, ctx) -> dict:
    model.eval()
    out = {}
    for name, ds in val_sets.items():
        losses = []
        for _ in range(n_batches):
            x = ds.batch(bs, device)
            with ctx:
                _, loss, _ = model(x, labels=x)
            losses.append(loss.item())
        out[f"val/{name}"] = float(np.mean(losses))
    model.train()
    return out


def sample(model, tok, prompts, device) -> str:
    raw = unwrap(model)
    lines = []
    for p in prompts:
        ids = generate(raw, tok.encode(p).ids, max_new_tokens=80, temperature=0.8, top_k=50)
        lines.append(p + " ▶ " + tok.decode(ids))
    raw.train()
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    d = Dist()
    seed_all(cfg["seed"] + d.rank)
    device = d.device
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ctx = autocast_ctx(device, cfg["dtype"])
    out_dir = cfg["out_dir"]
    log = Logger(out_dir, cfg, d.master)

    mcfg = ModelConfig.from_yaml(cfg["model"])
    seq_len = cfg.get("seq_len", mcfg.max_seq_len)
    assert seq_len <= mcfg.max_seq_len, f"seq_len={seq_len} 超过模型 max_seq_len={mcfg.max_seq_len}"
    model = CausalLM(mcfg).to(device)
    optimizer = build_optimizer(model, cfg["lr"], cfg["weight_decay"], cfg["betas"], device)

    step = 0
    state_path = os.path.join(out_dir, "state.pt")
    if cfg.get("resume", True) and os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        step = st["step"]
        if d.master:
            print(f"从 step {step} 继续")

    if d.master:
        print(f"params: {model.num_params() / 1e6:.1f}M (non-emb {model.num_params(True) / 1e6:.1f}M)")

    if cfg.get("compile"):
        model = torch.compile(model)
    if d.enabled:
        model = DDP(model, device_ids=[d.local_rank])

    train = TokenBin(cfg["train_bin"], seq_len, seed=cfg["seed"] + 1000 * d.rank + step)
    val_sets = {
        os.path.basename(p)[len("val_"):-len(".bin")]: TokenBin(p, seq_len, seed=cfg["seed"])
        for p in sorted(glob.glob(cfg["val_glob"]))
    }

    tok = None
    if cfg.get("sample_prompts") and d.master:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(cfg["tokenizer"])

    assert cfg["grad_accum"] % d.world == 0, "grad_accum 需能被 GPU 数整除"
    accum = cfg["grad_accum"] // d.world
    mbs = cfg["micro_batch_size"]
    tokens_per_step = mbs * seq_len * cfg["grad_accum"]
    if d.master:
        print(f"tokens/step={tokens_per_step:,}  total={tokens_per_step * cfg['max_steps'] / 1e9:.2f}B")

    model.train()
    t0 = time.time()
    while step < cfg["max_steps"]:
        lr = cosine_lr(step, cfg["max_steps"], cfg["lr"], cfg["min_lr"], cfg["warmup_steps"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_acc = torch.zeros((), device=device)
        for micro in range(accum):
            x = train.batch(mbs, device)
            if d.enabled:
                model.require_backward_grad_sync = micro == accum - 1
            with ctx:
                _, loss, _ = model(x, labels=x)
            (loss / accum).backward()
            loss_acc += loss.detach() / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % cfg["log_interval"] == 0:
            loss_val = d.all_reduce_mean(loss_acc).item()
            dt = time.time() - t0
            t0 = time.time()
            log.log(step, loss=loss_val, lr=lr, gnorm=gnorm.item(),
                    tok_per_s=int(tokens_per_step * cfg["log_interval"] / dt))

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            if d.master and val_sets:
                log.log(step, **evaluate(unwrap(model), val_sets, cfg["eval_batches"], mbs, device, ctx))
            d.barrier()

        if tok is not None and step % cfg["sample_interval"] == 0:
            log.text(step, "samples", sample(model, tok, cfg["sample_prompts"], device))

        if d.master and (step % cfg["save_interval"] == 0 or step == cfg["max_steps"]):
            save_state(state_path, model, optimizer, step)
        d.barrier()

    if d.master:
        save_model(unwrap(model), os.path.join(out_dir, "model.pt"))
        print(f"done -> {out_dir}/model.pt")
    d.close()


if __name__ == "__main__":
    main()
