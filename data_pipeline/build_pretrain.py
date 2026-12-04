"""按配置的 token 配额混合各类语料，分词并写成 uint16 .bin。

    python -m data_pipeline.build_pretrain --mix configs/data_mix.yaml

输出：train.bin、每个类别一个 val_<category>.bin、stats.json。
"""
import argparse
import glob
import json
import os

import numpy as np
import yaml
from tokenizers import Tokenizer
from tqdm import tqdm

from tokenizer.special import ENDOFTEXT

from .textutil import read_jsonl, text_hash


def iter_docs(files: list[str]):
    for p in files:
        for r in read_jsonl(p):
            yield r["text"]


def encode_stream(tok: Tokenizer, docs, eot: int, batch: int = 1024):
    buf = []
    for d in docs:
        buf.append(d)
        if len(buf) == batch:
            for t, e in zip(buf, tok.encode_batch(buf)):
                yield t, e.ids + [eot]
            buf = []
    if buf:
        for t, e in zip(buf, tok.encode_batch(buf)):
            yield t, e.ids + [eot]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    args = ap.parse_args()
    with open(args.mix) as f:
        mix = yaml.safe_load(f)

    tok = Tokenizer.from_file(mix["tokenizer"])
    assert tok.get_vocab_size() < 65536
    eot = tok.token_to_id(ENDOFTEXT)
    out_dir = mix["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    val_tokens = int(mix.get("val_tokens_per_category", 1_000_000))
    val_frac = float(mix.get("val_fraction", 0.005))
    max_repeat = mix.get("max_repeat", 4)

    stats = {}
    with open(os.path.join(out_dir, "train.bin"), "wb") as ftrain:
        for cat, spec in mix["categories"].items():
            files = sorted(f for g in spec["files"] for f in glob.glob(g))
            if not files:
                print(f"[skip] {cat}: 没有文件")
                continue
            budget = int(float(spec["tokens"]))
            n_train = n_val = epoch = 0
            val_buf = []
            pbar = tqdm(total=budget, desc=cat, unit="tok", unit_scale=True)
            while n_train < budget and epoch < max_repeat:
                for text, ids in encode_stream(tok, iter_docs(files), eot):
                    # 按文本哈希固定划分验证集，各轮次一致，与训练集不相交
                    if int(text_hash(text)[:8], 16) / 0xFFFFFFFF < val_frac:
                        if epoch == 0 and n_val < val_tokens:
                            val_buf.append(np.asarray(ids, dtype=np.uint16))
                            n_val += len(ids)
                        continue
                    np.asarray(ids, dtype=np.uint16).tofile(ftrain)
                    n_train += len(ids)
                    pbar.update(len(ids))
                    if n_train >= budget:
                        break
                epoch += 1
            pbar.close()
            if val_buf:
                np.concatenate(val_buf).tofile(os.path.join(out_dir, f"val_{cat}.bin"))
            stats[cat] = {"train_tokens": n_train, "budget": budget, "epochs": epoch, "val_tokens": n_val}
            print(cat, stats[cat])

    total = sum(s["train_tokens"] for s in stats.values())
    for s in stats.values():
        s["share"] = round(s["train_tokens"] / max(total, 1), 4)
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump({"total_tokens": total, "categories": stats}, f, indent=2)
    print(f"total {total / 1e9:.3f}B tokens -> {out_dir}")


if __name__ == "__main__":
    main()
