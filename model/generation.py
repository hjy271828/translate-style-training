import torch

from .modeling import CausalLM


def _sample(logits, generated, temperature, top_k, top_p, repetition_penalty):
    logits = logits.float()
    if repetition_penalty != 1.0 and generated:
        idx = torch.tensor(sorted(set(generated)), device=logits.device)
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if 0 < top_p < 1:
        sp, si = torch.sort(probs, descending=True)
        cum = sp.cumsum(-1)
        sp[(cum - sp) > top_p] = 0
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
        probs /= probs.sum()
    return int(torch.multinomial(probs, 1))


@torch.no_grad()
def stream_generate(
    model: CausalLM,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    stop_ids: tuple[int, ...] = (),
):
    """逐个 yield 新 token id，遇到 stop_ids 停止（不 yield stop token）。"""
    model.eval()
    device = next(model.parameters()).device
    max_len = model.config.max_seq_len
    # 超长时截断 prompt 左侧，最多为生成预留一半窗口；窗口写满即停止
    keep = max_len - min(max_new_tokens, max_len // 2)
    prompt_ids = prompt_ids[-keep:]

    x = torch.tensor([prompt_ids], device=device)
    logits, _, kvs = model(x, last_only=True)
    pos = len(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        tok = _sample(logits[0, -1], generated, temperature, top_k, top_p, repetition_penalty)
        if tok in stop_ids or pos >= max_len:
            return
        generated.append(tok)
        yield tok
        if pos + 1 >= max_len:
            return
        logits, _, kvs = model(torch.tensor([[tok]], device=device), past_kvs=kvs, start_pos=pos)
        pos += 1


def generate(model, prompt_ids, **kw) -> list[int]:
    return list(stream_generate(model, prompt_ids, **kw))
