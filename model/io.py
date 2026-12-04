"""checkpoint 读写与 HF 格式导出。"""
import json
import os

import torch

from .config import ModelConfig
from .modeling import CausalLM


def save_model(model: CausalLM, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    torch.save({"config": raw.config.to_dict(), "model": raw.state_dict()}, path)


def load_model(path: str, device="cpu", dtype=None) -> CausalLM:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = CausalLM(cfg)
    model.load_state_dict(ckpt["model"])
    if dtype is not None:
        model = model.to(dtype)
    return model.to(device)


def export_hf(model: CausalLM, out_dir: str, tokenizer_path: str | None = None, chat_template: str | None = None):
    """导出为 transformers 可直接加载的 LlamaForCausalLM 目录。"""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    cfg = model.config
    sd = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    if cfg.tie_embeddings:
        sd.pop("lm_head.weight", None)
    save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})

    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_heads,
        "num_key_value_heads": cfg.num_kv_heads,
        "max_position_embeddings": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "hidden_act": "silu",
        "tie_word_embeddings": cfg.tie_embeddings,
        "attention_bias": False,
        "mlp_bias": False,
        "torch_dtype": "float32",
    }

    if tokenizer_path:
        from tokenizers import Tokenizer

        import shutil

        tok = Tokenizer.from_file(tokenizer_path)
        shutil.copy(tokenizer_path, os.path.join(out_dir, "tokenizer.json"))
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": None,
            "eos_token": "<|im_end|>",
            "pad_token": "<|pad|>",
            "model_max_length": cfg.max_seq_len,
        }
        if chat_template:
            tok_cfg["chat_template"] = chat_template
        with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
            json.dump(tok_cfg, f, ensure_ascii=False, indent=2)
        hf_cfg["eos_token_id"] = tok.token_to_id("<|im_end|>")
        hf_cfg["pad_token_id"] = tok.token_to_id("<|pad|>")

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_cfg, f, indent=2)
