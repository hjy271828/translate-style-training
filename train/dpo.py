"""DPO：在 SFT 模型上用偏好对微调，参考模型为冻结的初始权重。

    python -m train.dpo --config configs/dpo.yaml
"""
import argparse
import copy
import os
import random

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data_pipeline.textutil import read_jsonl
from model.io import load_model, save_model
from tokenizer.chat import IGNORE, encode_sft, style_message
from tokenizer.special import PAD

from .common import Logger, autocast_ctx, build_optimizer, cosine_lr, load_config, seed_all


def encode_pair(tok, row, max_len):
    base = style_message(row["style"], row.get("task")) + row["prompt"]
    c = encode_sft(tok, base + [{"role": "assistant", "content": row["chosen"]}], max_len)
    r = encode_sft(tok, base + [{"role": "assistant", "content": row["rejected"]}], max_len)
    return c, r


def collate(seqs, pad_id, device):
    L = max(len(ids) for ids, _ in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), L), IGNORE, dtype=torch.long)
    for i, (ids, labels) in enumerate(seqs):
        x[i, : len(ids)] = torch.tensor(ids)
        y[i, : len(labels)] = torch.tensor(labels)
    return x.to(device), y.to(device)


def seq_logprob(model, x, y):
    logits = model(x)[0][:, :-1].float()
    tgt = y[:, 1:]
    mask = tgt != IGNORE
    lp = torch.gather(logits.log_softmax(-1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_all(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = autocast_ctx(device, cfg["dtype"])
    log = Logger(cfg["out_dir"], cfg, True)

    tok = Tokenizer.from_file(cfg["tokenizer"])
    pad_id = tok.token_to_id(PAD)
    policy = load_model(cfg["init_from"], device=device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    max_len = min(cfg.get("max_len", 10**9), policy.config.max_seq_len)

    pairs = [encode_pair(tok, r, max_len) for r in read_jsonl(cfg["train_file"])]
    print(f"pairs={len(pairs)}")
    bs, beta = cfg["micro_batch_size"], cfg["beta"]
    max_steps = cfg["epochs"] * (len(pairs) // bs)
    opt = build_optimizer(policy, cfg["lr"], 0.0, [0.9, 0.95], device)

    step = 0
    policy.train()
    for epoch in range(cfg["epochs"]):
        random.Random(cfg["seed"] + epoch).shuffle(pairs)
        for i in range(0, len(pairs) - bs + 1, bs):
            batch = pairs[i : i + bs]
            x, y = collate([c for c, _ in batch] + [r for _, r in batch], pad_id, device)
            lr = cosine_lr(step, max_steps, cfg["lr"], cfg["lr"] * 0.1, cfg["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr
            with ctx:
                pol = seq_logprob(policy, x, y)
                with torch.no_grad():
                    rf = seq_logprob(ref, x, y)
            pc, pr = pol[:bs], pol[bs:]
            rc, rr = rf[:bs], rf[bs:]
            margin = beta * ((pc - rc) - (pr - rr))
            loss = -F.logsigmoid(margin).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg["log_interval"] == 0:
                log.log(step, epoch=epoch, loss=loss.item(), acc=(margin > 0).float().mean().item(),
                        margin=margin.mean().item(), lr=lr)

    save_model(policy, os.path.join(cfg["out_dir"], "model.pt"))
    print(f"done -> {cfg['out_dir']}/model.pt")


if __name__ == "__main__":
    main()
