import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """读取 YAML，支持 key=value 覆盖（值按 YAML 解析）。"""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    # PyYAML 把 "3e-4" 这类不带小数点的科学计数法读成字符串
    for k, v in cfg.items():
        if isinstance(v, str):
            try:
                cfg[k] = float(v) if any(c in v for c in "eE.") else v
            except ValueError:
                pass
    return cfg


class Dist:
    def __init__(self):
        self.enabled = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
        if self.enabled:
            dist.init_process_group("nccl")
            self.rank = dist.get_rank()
            self.world = dist.get_world_size()
            self.local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(self.local_rank)
            self.device = f"cuda:{self.local_rank}"
        else:
            self.rank, self.world, self.local_rank = 0, 1, 0
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def master(self) -> bool:
        return self.rank == 0

    def all_reduce_mean(self, x: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            dist.all_reduce(x, op=dist.ReduceOp.AVG)
        return x

    def barrier(self):
        if self.enabled:
            dist.barrier()

    def close(self):
        if self.enabled:
            dist.destroy_process_group()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (lr - min_lr)


def build_optimizer(model, lr, weight_decay, betas, device):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas), fused=str(device).startswith("cuda"))


def autocast_ctx(device: str, dtype: str):
    if not str(device).startswith("cuda") or dtype == "fp32":
        return torch.autocast("cpu", enabled=False)
    return torch.autocast("cuda", dtype=torch.bfloat16 if dtype == "bf16" else torch.float16)


class Logger:
    """stdout + jsonl；配置了 wandb 且已安装时同步上报。"""

    def __init__(self, out_dir: str, cfg: dict, enabled: bool):
        self.enabled = enabled
        self.wandb = None
        if not enabled:
            return
        os.makedirs(out_dir, exist_ok=True)
        self.f = open(os.path.join(out_dir, "log.jsonl"), "a")
        if cfg.get("wandb_project"):
            try:
                import wandb

                self.wandb = wandb.init(project=cfg["wandb_project"], name=cfg.get("run_name"), config=cfg)
            except ImportError:
                print("wandb 未安装，跳过")
        self.t0 = time.time()

    def log(self, step: int, **metrics):
        if not self.enabled:
            return
        metrics = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()}
        rec = {"step": step, "time": round(time.time() - self.t0, 1), **metrics}
        print(" ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        if self.wandb:
            self.wandb.log(metrics, step=step)

    def text(self, step: int, title: str, body: str):
        if self.enabled:
            print(f"--- [{step}] {title}\n{body}\n---", flush=True)
            self.f.write(json.dumps({"step": step, "sample": title, "text": body}, ensure_ascii=False) + "\n")


def save_state(path: str, model, optimizer, step: int, extra: dict | None = None):
    raw = getattr(model, "module", model)
    raw = getattr(raw, "_orig_mod", raw)
    tmp = path + ".tmp"
    torch.save(
        {
            "config": raw.config.to_dict(),
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            **(extra or {}),
        },
        tmp,
    )
    os.replace(tmp, path)


def unwrap(model):
    model = getattr(model, "module", model)
    return getattr(model, "_orig_mod", model)
