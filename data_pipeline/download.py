"""下载并转换数据源为统一格式。只在服务器上运行。

    python -m data_pipeline.download --list
    python -m data_pipeline.download --only niutrans swift_classical
    python -m data_pipeline.download --all
"""
import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from collections import defaultdict

# huggingface_hub 在导入时读取超时设置，必须在任何导入之前设置；镜像连接卡住时超时后重试
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import yaml
from tqdm import tqdm

from .textutil import han_ratio, normalize, read_jsonl

ROOT = "data"

_cc = None


def t2s(text: str) -> str:
    """繁转简。未安装 opencc 时原样返回。"""
    global _cc
    if _cc is None:
        try:
            import opencc

            try:
                _cc = opencc.OpenCC("t2s")
            except Exception:
                _cc = opencc.OpenCC("t2s.json")
        except ImportError:
            print("[warn] 未安装 opencc，跳过繁简转换")
            _cc = False
    return _cc.convert(text) if _cc else text


class Sink:
    """按需打开输出文件的 jsonl 写入器。"""

    def __init__(self):
        self.files = {}
        self.counts = defaultdict(int)

    def write(self, path: str, row: dict):
        if path not in self.files:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.files[path] = open(path, "w", encoding="utf-8")
        self.files[path].write(json.dumps(row, ensure_ascii=False) + "\n")
        self.counts[path] += 1

    def close(self):
        for f in self.files.values():
            f.close()
        for p, n in self.counts.items():
            print(f"  {n:>10,}  {p}")


def text_path(cat, name):
    return f"{ROOT}/text/{cat}/{name}.jsonl"


def pair_path(style, name):
    return f"{ROOT}/pairs/{style}/{name}.jsonl"


def sft_path(name):
    return f"{ROOT}/sft_raw/{name}.jsonl"


def raw_dir(name):
    d = f"{ROOT}/raw/{name}"
    os.makedirs(d, exist_ok=True)
    return d


def fetch(url: str, dest: str, tries: int = 30) -> str:
    """下载到 dest，支持断点续传：连接中断后从已下载的位置继续（HTTP Range）。"""
    import time

    if os.path.exists(dest):
        return dest
    tmp = dest + ".part"
    print(f"下载 {url}")
    for i in range(tries):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:  # 服务器不支持续传，从头开始
                    have = 0
                total = have + int(resp.headers.get("Content-Length", 0))
                with open(tmp, "ab" if have else "wb") as f, \
                        tqdm(total=total, initial=have, unit="B", unit_scale=True, desc=os.path.basename(dest)) as bar:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            if os.path.getsize(tmp) >= total:
                os.replace(tmp, dest)
                return dest
            print(f"[retry {i + 1}] 连接提前结束（{os.path.getsize(tmp):,}/{total:,} 字节）")
        except Exception as e:  # 超时、连接重置等，续传重试
            print(f"[retry {i + 1}] {e}")
        time.sleep(min(60, 5 * (i + 1)))
    raise RuntimeError(f"下载失败：{url}")


def hf_file(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


def chunk_lines(lines: list[str], size: int):
    for i in range(0, len(lines), size):
        block = [l for l in lines[i : i + size] if l]
        if block:
            yield block


# ---------------------------------------------------------------- 通用文本


def hf_parquet_files(repo: str, spec: dict) -> list[str]:
    """数据集仓库中属于该配置的 parquet 文件，按名称排序。"""
    import fnmatch

    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    if spec.get("data_files"):
        pat = spec["data_files"]
    else:
        pat = f"{spec['config']}/*.parquet"
    return sorted(f for f in files if fnmatch.fnmatch(f, pat))


def hf_download_retry(repo: str, filename: str, local_dir: str, tries: int = 5) -> str:
    """下载单个文件；连接卡住时由 HF_HUB_DOWNLOAD_TIMEOUT 超时后重试（断点续传）。"""
    import time

    from huggingface_hub import hf_hub_download

    for i in range(tries):
        try:
            return hf_hub_download(repo, filename, repo_type="dataset", local_dir=local_dir)
        except Exception as e:  # 网络错误种类多（超时、连接重置、5xx），统一重试
            if i == tries - 1:
                raise
            print(f"[retry {i + 1}] {filename}: {e}")
            time.sleep(10 * (i + 1))


def src_hf_stream(name, spec, sink):
    """逐个下载 parquet 文件、读取后删除，直到达到字符预算。

    不用 datasets 的 streaming：镜像连接卡住时它会无限期挂起。
    """
    import pyarrow.parquet as pq

    files = hf_parquet_files(spec["repo"], spec)
    assert files, f"{spec['repo']} 中没有匹配的 parquet 文件"
    budget = float(spec.get("max_chars", float("inf")))
    tmp = raw_dir(name)
    n = 0
    with tqdm(total=budget, unit="char", unit_scale=True, desc=name) as pbar:
        for fn in files:
            path = hf_download_retry(spec["repo"], fn, tmp)
            for batch in pq.ParquetFile(path).iter_batches(columns=[spec["field"]], batch_size=1000):
                for raw in batch.column(0).to_pylist():
                    text = t2s(normalize(raw or ""))
                    if len(text) < 50:
                        continue
                    sink.write(text_path(spec["category"], name), {"text": text})
                    n += len(text)
                    pbar.update(len(text))
                    if n >= budget:
                        break
                if n >= budget:
                    break
            os.remove(path)
            if n >= budget:
                break
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  {name}: {n / 1e6:.1f}M 字符，用了 {files.index(fn) + 1}/{len(files)} 个文件")


def src_minimind_pretrain(name, spec, sink):
    path = hf_file("jingyaogong/minimind_dataset", spec["file"])
    budget = float(spec.get("max_chars", float("inf")))
    n = 0
    for r in read_jsonl(path):
        sink.write(text_path(spec["category"], name), {"text": r["text"]})
        n += len(r["text"])
        if n >= budget:
            break


def src_minimind_sft(name, spec, sink):
    path = hf_file("jingyaogong/minimind_dataset", spec["file"])
    for r in read_jsonl(path):
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["conversations"]
                if m.get("role") in ("user", "assistant", "system") and m.get("content")]
        if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
            sink.write(sft_path(name), {"messages": msgs, "style": None, "task": "chat"})


# ---------------------------------------------------------------- 古文


def parse_bitext(path: str):
    """NiuTrans bitext.txt：'古文：...\\n现代文：...\\n\\n' 块。"""
    src = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("古文："):
                src = line[3:]
            elif line.startswith("现代文：") and src is not None:
                yield src, line[4:]
                src = None


def emit_parallel_docs(name, cat, pairs, sink, chunk=40):
    """把一篇的句对写成预训练文档：原文段 + 译文段。"""
    for block in chunk_lines(pairs, chunk):
        src = "".join(s for s, _ in block)
        tgt = "".join(t for _, t in block)
        sink.write(text_path(cat, name), {"text": f"原文：\n{src}\n\n译文：\n{tgt}"})
        sink.write(text_path(cat, name + "_modern"), {"text": tgt})


def src_niutrans(name, spec, sink):
    d = raw_dir(name)
    repo = os.path.join(d, "Classical-Modern")
    if not os.path.exists(repo):
        subprocess.run(["git", "clone", "--depth", "1", spec["url"], repo], check=True)
    files = sorted(glob.glob(os.path.join(repo, "双语数据", "**", "bitext.txt"), recursive=True))
    for p in tqdm(files, desc=name):
        book = os.path.relpath(os.path.dirname(p), os.path.join(repo, "双语数据"))
        pairs = list(parse_bitext(p))
        for s, t in pairs:
            sink.write(pair_path("classical", name), {"src": s, "tgt": t, "book": book})
        emit_parallel_docs(name, "classical", pairs, sink)


def src_erya(name, spec, sink):
    from huggingface_hub import hf_hub_download

    d = raw_dir(name)
    for fn in spec["files"]:
        tgz = hf_hub_download("RUCAIBox/Erya-dataset", fn, repo_type="dataset")
        out = os.path.join(d, fn.replace(".tgz", ""))
        if not os.path.exists(out):
            with tarfile.open(tgz) as tf:
                tf.extractall(out, filter="data")
    for src_file in sorted(glob.glob(os.path.join(d, "**", "*.src"), recursive=True)):
        tgt_file = src_file[:-4] + ".tgt"
        if not os.path.exists(tgt_file):
            continue
        with open(src_file, encoding="utf-8") as fs, open(tgt_file, encoding="utf-8") as ft:
            pairs = [(s.strip(), t.strip()) for s, t in zip(fs, ft) if s.strip() and t.strip()]
        rel = os.path.relpath(src_file, d)
        for s, t in pairs:
            sink.write(pair_path("classical", name), {"src": s, "tgt": t, "book": rel})
        emit_parallel_docs(name, "classical", pairs, sink)


def _swift_turns(raw: str) -> list[dict]:
    turns = json.loads(raw) if isinstance(raw, str) else raw
    role = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}
    return [{"role": role[t["from"]], "content": t["value"]} for t in turns if t.get("from") in role]


def src_swift_classical(name, spec, sink):
    path = fetch(spec["url"], os.path.join(raw_dir(name), "output.jsonl"))
    for r in read_jsonl(path):
        styled = _swift_turns(r["conversations"])
        origin = _swift_turns(r.get("origin") or "[]")
        if len(styled) >= 2:
            sink.write(sft_path(name), {"messages": styled, "style": "classical", "task": "chat",
                                        "origin": origin or None})
            sink.write(text_path("classical", name),
                       {"text": "\n".join(m["content"] for m in styled if m["role"] == "assistant")})


# ---------------------------------------------------------------- 英文 / 日文


def src_benson(name, spec, sink):
    d = raw_dir(name)
    styled = fetch(f"{spec['base']}/3_TranslationalDialogues.jsonl", os.path.join(d, "styled.jsonl"))
    plain = fetch(f"{spec['base']}/2_Dialogues.jsonl", os.path.join(d, "plain.jsonl"))
    origin = {r["问"]: r["答"] for r in read_jsonl(plain)}
    for r in read_jsonl(styled):
        q, a = r["问"], r["答"]
        sink.write(sft_path(name), {
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "style": "english", "task": "chat", "origin_answer": origin.get(q),
        })


def src_translation2019zh(name, spec, sink):
    path = hf_file(spec["repo"], spec["file"])
    buf = []
    for r in tqdm(read_jsonl(path), desc=name):
        en, zh = r["english"].strip(), r["chinese"].strip()
        if not en or not zh:
            continue
        sink.write(pair_path("english", name), {"src": en, "tgt": zh})
        buf.append(zh)
        if len(buf) == 20:
            sink.write(text_path("english", name), {"text": "\n".join(buf)})
            buf = []


def parse_opus(zip_path: str, src_lang: str):
    """按电影聚合字幕行，yield (doc_id, [(src, zh), ...])。"""
    pair = f"{src_lang}-zh_cn"
    with zipfile.ZipFile(zip_path) as z:
        fs = z.open(f"OpenSubtitles.{pair}.{src_lang}")
        fz = z.open(f"OpenSubtitles.{pair}.zh_cn")
        fi = z.open(f"OpenSubtitles.{pair}.ids")
        cur, lines = None, []
        for s, t, ids in zip(fs, fz, fi):
            doc = ids.decode().split("\t")[1]
            if doc != cur and lines:
                yield cur, lines
                lines = []
            cur = doc
            lines.append((s.decode().strip(), t.decode().strip()))
        if lines:
            yield cur, lines


def clean_sub(line: str) -> str:
    line = line.lstrip("-–— ").replace("  ", "，")
    return t2s(line.strip())


def emit_subtitle_doc(name, style, lines, sink, chunk=30):
    zh = [clean_sub(t) for _, t in lines]
    for s, t in zip((s for s, _ in lines), zh):
        if s and t and han_ratio(t) > 0.3:
            sink.write(pair_path(style, name), {"src": s, "tgt": t})
    zh = [t for t in zh if t and han_ratio(t) > 0.3]
    for block in chunk_lines(zh, chunk):
        sink.write(text_path(style, name), {"text": "\n".join(block)})


def src_opus(name, spec, sink):
    path = fetch(spec["url"], os.path.join(raw_dir(name), os.path.basename(spec["url"])))
    for _, lines in tqdm(parse_opus(path, spec["src_lang"]), desc=name, unit="doc"):
        emit_subtitle_doc(name, spec["style"], lines, sink)


def list_hf_dir(repo: str, path: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(repo, path_in_repo=path, repo_type="dataset", recursive=True)
    return sorted(f.path for f in files if f.path.endswith("gz"))


def parse_mnbvc(path: str, src_lang: str):
    """MNBVC 平行语料：按文件名聚合，yield (文件名, [(src, zh), ...])。"""
    cur, lines = None, []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("是否重复"):
                continue
            s, t = (r.get(f"{src_lang}_text") or "").strip(), (r.get("zh_text") or "").strip()
            if not t:
                continue
            fn = r.get("文件名")
            if fn != cur and lines:
                yield cur, lines
                lines = []
            cur = fn
            lines.append((s, t))
    if lines:
        yield cur, lines


def src_mnbvc(name, spec, sink):
    from huggingface_hub import hf_hub_download

    files = list_hf_dir("liwu/MNBVC", spec["dir"])[: spec.get("max_files")]
    for fn in tqdm(files, desc=name):
        local = hf_hub_download("liwu/MNBVC", fn, repo_type="dataset")
        for _, lines in parse_mnbvc(local, spec["src_lang"]):
            if spec["dir"] == "game":
                lines = [(s, t) for s, t in lines if s]  # 只要有日文原文的段落
            emit_subtitle_doc(name, spec["style"], lines, sink)


SOURCES = {
    "hf_stream": src_hf_stream,
    "minimind_pretrain": src_minimind_pretrain,
    "minimind_sft": src_minimind_sft,
    "niutrans": src_niutrans,
    "erya": src_erya,
    "swift_classical": src_swift_classical,
    "benson": src_benson,
    "translation2019zh": src_translation2019zh,
    "opus": src_opus,
    "mnbvc": src_mnbvc,
}


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sources.yaml")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--root", default="data")
    args = ap.parse_args()
    ROOT = args.root
    with open(args.config) as f:
        sources = yaml.safe_load(f)

    if args.list or not (args.only or args.all):
        for k, v in sources.items():
            print(f"{k:<22} {v['kind']}")
        return

    for name in args.only or sources:
        spec = sources[name]
        print(f"== {name}")
        sink = Sink()
        try:
            SOURCES[spec["kind"]](name, spec, sink)
        finally:
            sink.close()


if __name__ == "__main__":
    main()
