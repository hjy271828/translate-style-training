"""对话模板与 SFT 样本编码。

<|im_start|>system\n<|style:classical|><|im_end|>\n
<|im_start|>user\n...<|im_end|>\n
<|im_start|>assistant\n...<|im_end|>\n
"""
from tokenizers import Tokenizer

from .special import IM_END, IM_START, STYLES, TASKS

IGNORE = -100

# 导出到 HF 时使用的 jinja 模板，与 render() 保持一致
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def style_message(style: str | None, task: str | None = None) -> list[dict]:
    """风格 system 消息；task="rewrite" 时追加任务 token，其余（chat/None）不加。"""
    if not style:
        return []
    return [{"role": "system", "content": STYLES[style] + TASKS.get(task or "", "")}]


def _turn(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def render(messages: list[dict], add_generation_prompt: bool = False) -> str:
    s = "".join(_turn(m["role"], m["content"]) for m in messages)
    if add_generation_prompt:
        s += f"{IM_START}assistant\n"
    return s


def encode_prompt(tok: Tokenizer, messages: list[dict]) -> list[int]:
    return tok.encode(render(messages, add_generation_prompt=True)).ids


def encode_sft(tok: Tokenizer, messages: list[dict], max_len: int) -> tuple[list[int], list[int]]:
    """返回 (input_ids, labels)。只有 assistant 回复（含结尾 <|im_end|>）参与 loss。"""
    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        if m["role"] == "assistant":
            head = tok.encode(f"{IM_START}assistant\n").ids
            body = tok.encode(f"{m['content']}{IM_END}").ids
            tail = tok.encode("\n").ids
            ids += head + body + tail
            labels += [IGNORE] * len(head) + body + [IGNORE] * len(tail)
        else:
            t = tok.encode(_turn(m["role"], m["content"])).ids
            ids += t
            labels += [IGNORE] * len(t)
    return ids[:max_len], labels[:max_len]
