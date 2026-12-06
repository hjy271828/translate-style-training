"""推理引擎：统一加载自训练模型（.pt）或 HF 模型目录，按 ChatML + 风格 token 生成回复。"""
import os

import torch

from tokenizer.chat import encode_prompt, style_message
from tokenizer.special import IM_END, STYLES, TASKS


class ChatEngine:
    def __init__(self, model_path: str, tokenizer_path: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf = os.path.isdir(model_path)
        if self.hf:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.hf_tok = AutoTokenizer.from_pretrained(model_path)
            missing = [t for t in [*STYLES.values(), *TASKS.values()] if t not in self.hf_tok.get_vocab()]
            assert not missing, f"HF 模型词表缺少风格 token: {missing}"
            self.tok = self.hf_tok.backend_tokenizer
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(self.device).eval()
        else:
            from tokenizers import Tokenizer

            from .io import load_model

            assert tokenizer_path, "自训练模型需要 --tokenizer"
            self.tok = Tokenizer.from_file(tokenizer_path)
            self.model = load_model(model_path, device=self.device).eval()
        self.stop_id = self.tok.token_to_id(IM_END)

    def stream(self, messages: list[dict], style: str | None = None, task: str | None = None, max_new_tokens: int = 256,
               temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50, repetition_penalty: float = 1.1):
        """messages 不含风格 system；task="rewrite" 表示改写，其余为对话。yield 增量文本。"""
        ids = encode_prompt(self.tok, style_message(style, task) + messages)
        if self.hf:
            text = self._hf_generate(ids, max_new_tokens, temperature, top_p, top_k, repetition_penalty)
            yield text
            return
        from .generation import stream_generate

        out: list[int] = []
        prev = ""
        for t in stream_generate(self.model, ids, max_new_tokens=max_new_tokens, temperature=temperature,
                                 top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
                                 stop_ids=(self.stop_id,)):
            out.append(t)
            text = self.tok.decode(out)
            if text.endswith("�"):  # 多字节字符未解码完整
                continue
            yield text[len(prev):]
            prev = text

    @torch.no_grad()
    def _hf_generate(self, ids, max_new_tokens, temperature, top_p, top_k, repetition_penalty) -> str:
        # 与自训练模型的生成一致：超长时截断 prompt 左侧，最多为生成预留一半窗口
        max_len = self.model.config.max_position_embeddings
        max_new_tokens = min(max_new_tokens, max_len // 2)
        ids = ids[-(max_len - max_new_tokens):]
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(
            x, max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
            top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty, eos_token_id=self.stop_id,
        )
        return self.hf_tok.decode(out[0, x.size(1):], skip_special_tokens=True)

    def reply(self, messages, style=None, task=None, **kw) -> str:
        return "".join(self.stream(messages, style, task, **kw))
