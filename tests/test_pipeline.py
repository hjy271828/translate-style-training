"""端到端冒烟测试：清洗 -> 分词器 -> 打包 -> 预训练 -> SFT -> 推理，全部在 CPU 上用玩具数据跑通。"""
import json
import random
import subprocess
import sys

import yaml

PY = [sys.executable, "-m"]


def run(*args):
    subprocess.run([*PY, *args], check=True, capture_output=True, text=True)


def test_end_to_end(tmp_path):
    rng = random.Random(0)
    chars = list("呜呼从古至今的智者们没有不认为读书是好事这正圣人所说道理吗哦我上帝听着伙计那个果然还不行呢事到如今")
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps({"text": "".join(rng.choices(chars, k=rng.randint(30, 150)))},
                                      ensure_ascii=False) + "\n" for _ in range(1500)), encoding="utf-8")
    (tmp_path / "clean" / "general").mkdir(parents=True)
    clean = tmp_path / "clean" / "general" / "a.jsonl"
    run("data_pipeline.clean", "--inputs", str(raw), "--out", str(clean))

    tok = tmp_path / "tok.json"
    run("tokenizer.train_tokenizer", "--inputs", str(clean), "--out", str(tok), "--vocab_size", "600")

    mix = tmp_path / "mix.yaml"
    mix.write_text(yaml.safe_dump({
        "tokenizer": str(tok), "out_dir": str(tmp_path / "pt"), "val_fraction": 0.05,
        "categories": {"general": {"tokens": 30000, "files": [str(clean)]}},
    }))
    run("data_pipeline.build_pretrain", "--mix", str(mix))

    model_cfg = tmp_path / "m.yaml"
    model_cfg.write_text(yaml.safe_dump({"vocab_size": 640, "hidden_size": 64, "num_layers": 2, "num_heads": 4,
                                         "num_kv_heads": 2, "intermediate_size": 128, "max_seq_len": 128}))
    run("train.pretrain", "--config", "configs/pretrain_small.yaml", "--set", f"model={model_cfg}",
        f"tokenizer={tok}", f"train_bin={tmp_path}/pt/train.bin", f"val_glob={tmp_path}/pt/val_*.bin",
        f"out_dir={tmp_path}/ckpt_pt", "seq_len=128", "micro_batch_size=4", "grad_accum=1", "max_steps=20",
        "compile=false", "dtype=fp32", "eval_interval=10", "eval_batches=1", "save_interval=10",
        "sample_interval=100")

    # 同一句输入：改写任务和对话任务给出不同的回复，验证任务 token 生效
    sft = tmp_path / "sft.jsonl"
    rewrite = {"style": "classical", "task": "rewrite", "messages": [
        {"role": "user", "content": "读书好"}, {"role": "assistant", "content": "呜呼！没有不认为读书是好事的"}]}
    chat = {"style": "classical", "task": "chat", "messages": [
        {"role": "user", "content": "读书好"}, {"role": "assistant", "content": "听着伙计"}]}
    sft.write_text((json.dumps(rewrite, ensure_ascii=False) + "\n" + json.dumps(chat, ensure_ascii=False) + "\n") * 32,
                   encoding="utf-8")
    run("train.sft", "--config", "configs/sft_style.yaml", "--set", f"init_from={tmp_path}/ckpt_pt/model.pt",
        f"tokenizer={tok}", f"train_file={sft}", f"val_file={sft}", f"out_dir={tmp_path}/ckpt_sft",
        "dtype=fp32", "epochs=40", "micro_batch_size=16", "grad_accum=1", "lr=3e-3", "min_lr=3e-4",
        "warmup_steps=2", "eval_interval=1000", "sample_prompts=[]")

    from model.chat import ChatEngine

    eng = ChatEngine(str(tmp_path / "ckpt_sft" / "model.pt"), str(tok))
    msgs = [{"role": "user", "content": "读书好"}]
    assert eng.reply(msgs, "classical", task="rewrite", temperature=0) == "呜呼！没有不认为读书是好事的"
    assert eng.reply(msgs, "classical", temperature=0) == "听着伙计"
