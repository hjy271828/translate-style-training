from tokenizers import trainers, pre_tokenizers

from tokenizer.chat import IGNORE, encode_prompt, encode_sft, render, style_message
from tokenizer.special import IM_END, SPECIAL_TOKENS
from tokenizer.train_tokenizer import build_tokenizer

CORPUS = ["呜呼！从古至今的智者们没有不认为读书是好事的。", "哦，我的上帝，听着伙计。", "果然还是不行呢的说。"] * 50


def make_tok():
    tok = build_tokenizer()
    tr = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIAL_TOKENS,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(CORPUS, tr)
    return tok


def test_special_tokens_are_single_ids():
    tok = make_tok()
    for t in SPECIAL_TOKENS:
        assert len(tok.encode(t).ids) == 1
    assert tok.token_to_id("<|endoftext|>") == 0


def test_roundtrip_chinese():
    tok = make_tok()
    s = "大家都觉得牛逼！"
    assert tok.decode(tok.encode(s).ids) == s


def test_sft_labels_only_cover_assistant():
    tok = make_tok()
    msgs = style_message("classical") + [
        {"role": "user", "content": "读书好"},
        {"role": "assistant", "content": "呜呼！"},
    ]
    ids, labels = encode_sft(tok, msgs, max_len=512)
    assert len(ids) == len(labels)
    assert tok.decode(ids, skip_special_tokens=False) == render(msgs)
    target = [i for i, l in zip(ids, labels) if l != IGNORE]
    assert tok.decode(target, skip_special_tokens=False) == "呜呼！" + IM_END


def test_prompt_is_prefix_of_full():
    tok = make_tok()
    msgs = [{"role": "user", "content": "你好"}]
    p = encode_prompt(tok, msgs)
    full, _ = encode_sft(tok, msgs + [{"role": "assistant", "content": "听着"}], 512)
    assert full[: len(p)] == p


def test_rewrite_task_token():
    from tokenizer.special import STYLES, TASKS

    tok = make_tok()
    assert style_message("classical", "rewrite")[0]["content"] == STYLES["classical"] + TASKS["rewrite"]
    assert style_message("classical", "chat") == style_message("classical") == style_message("classical", None)
    assert style_message(None, "rewrite") == []
    user = [{"role": "user", "content": "读书好"}]
    chat_ids = encode_prompt(tok, style_message("classical") + user)
    rw_ids = encode_prompt(tok, style_message("classical", "rewrite") + user)
    assert len(rw_ids) == len(chat_ids) + 1 and tok.token_to_id(TASKS["rewrite"]) in rw_ids
