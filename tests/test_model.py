import torch

from model.config import ModelConfig
from model.generation import generate
from model.modeling import CausalLM

CFG = ModelConfig(vocab_size=128, hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2,
                  intermediate_size=128, max_seq_len=64)


def test_forward_and_loss():
    torch.manual_seed(0)
    m = CausalLM(CFG)
    x = torch.randint(0, 128, (2, 16))
    logits, loss, _ = m(x, labels=x)
    assert logits.shape == (2, 16, 128)
    assert abs(loss.item() - torch.log(torch.tensor(128.0)).item()) < 0.5


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = CausalLM(CFG).eval()
    x = torch.randint(0, 128, (1, 12))
    full, _, _ = m(x)
    _, _, kvs = m(x[:, :8])
    step = []
    for i in range(8, 12):
        out, _, kvs = m(x[:, i : i + 1], past_kvs=kvs, start_pos=i)
        step.append(out)
    assert torch.allclose(full[:, 8:], torch.cat(step, 1), atol=1e-5)


def test_greedy_generate_runs():
    m = CausalLM(CFG)
    out = generate(m, [1, 2, 3], max_new_tokens=10, temperature=0)
    assert len(out) <= 10


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    m = CausalLM(CFG)
    x = torch.randint(0, 128, (4, 32))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss, _ = m(x, labels=x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_large_max_new_tokens_keeps_prompt():
    torch.manual_seed(0)
    m = CausalLM(CFG).eval()
    prompt = list(range(1, 21))
    # 用前缀条件化的确定性输出比较：两种 max_new_tokens 下前几个 token 应一致
    a = generate(m, prompt, max_new_tokens=5, temperature=0, repetition_penalty=1.0)
    b = generate(m, prompt, max_new_tokens=1000, temperature=0, repetition_penalty=1.0)
    assert b[:5] == a
    assert len(prompt) + len(b) <= CFG.max_seq_len
