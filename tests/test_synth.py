import json

from data_pipeline.synth_pairs import build_body, parse_output_line, request_line, to_record


def test_request_line_format():
    line = json.loads(request_line("abc", build_body("decolor", "classical", "呜呼！", "qwen-flash")))
    assert line["custom_id"] == "abc" and line["method"] == "POST" and line["url"] == "/v1/chat/completions"
    body = line["body"]
    assert body["model"] == "qwen-flash" and body["enable_thinking"] is False
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_parse_output_line():
    ok = {"id": "1", "custom_id": "a", "error": None, "response": {"status_code": 200, "body": {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "唉"}}]}}}
    filtered = {"id": "2", "custom_id": "b", "error": None, "response": {"status_code": 200, "body": {
        "choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}}}
    err = {"id": "3", "custom_id": "c", "response": {"status_code": 400}, "error": {"code": "x", "message": "y"}}
    assert parse_output_line(json.dumps(ok)) == ("a", "唉")
    assert parse_output_line(json.dumps(filtered)) == ("b", None)
    assert parse_output_line(json.dumps(err)) == ("c", None)


def test_to_record():
    r = to_record("decolor", "classical", "呜呼！", "唉")
    assert r["messages"][0]["content"] == "唉" and r["messages"][1]["content"] == "呜呼！"
    assert to_record("score", "english", "x", "2")["score"] == 2
    assert to_record("score", "english", "x", "无法判断") is None


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeClient:
    """模拟 DashScope Batch：每个请求回复固定文本，'坏' 字开头的输入返回错误。"""

    def __init__(self):
        self.files_store, self.batches_store = {}, {}
        outer = self

        class Files:
            def create(self, file, purpose):
                fid = f"file-{len(outer.files_store)}"
                outer.files_store[fid] = file.read().decode()
                return _Obj(id=fid)

            def content(self, fid):
                return _Obj(text=outer.files_store[fid])

        class Batches:
            def create(self, input_file_id, endpoint, completion_window):
                ok, bad = [], []
                for line in outer.files_store[input_file_id].splitlines():
                    req = json.loads(line)
                    user = req["body"]["messages"][-1]["content"]
                    if user.startswith("坏"):
                        bad.append(json.dumps({"custom_id": req["custom_id"], "error": {"code": "e", "message": "m"}}))
                    else:
                        ok.append(json.dumps({"custom_id": req["custom_id"], "error": None, "response": {
                            "status_code": 200, "body": {"choices": [{"finish_reason": "stop",
                                                                      "message": {"content": "白话" + user}}]}}}))
                outer.files_store["out"] = "\n".join(ok)
                outer.files_store["err"] = "\n".join(bad)
                bid = f"batch-{len(outer.batches_store)}"
                outer.batches_store[bid] = _Obj(id=bid, status="completed", output_file_id="out", error_file_id="err",
                                                request_counts=_Obj(total=len(ok) + len(bad), completed=len(ok),
                                                                    failed=len(bad)))
                return outer.batches_store[bid]

            def retrieve(self, bid):
                return outer.batches_store[bid]

        self.files, self.batches = Files(), Batches()


def test_submit_collect_roundtrip(tmp_path):
    from argparse import Namespace

    from data_pipeline.synth_pairs import cmd_collect, cmd_submit

    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps({"tgt": t}, ensure_ascii=False) + "\n"
                           for t in ["呜呼哀哉，悲夫", "没有不认为好的", "坏的输入条目"]), encoding="utf-8")
    out = str(tmp_path / "out.jsonl")
    args = Namespace(task="decolor", style="classical", input=str(inp), field="tgt", limit=0, seed=0,
                     min_chars=2, max_chars=400, truncate=False, sentences=False, retry_failed=False, model="qwen-flash", out=out)
    client = FakeClient()
    cmd_submit(args, client)
    cmd_collect(args, client)
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert sorted(r["messages"][1]["content"] for r in rows) == ["呜呼哀哉，悲夫", "没有不认为好的"]
    assert rows[0]["messages"][0]["content"].startswith("白话")
    # 再次提交：成功和失败的都跳过
    before = len(client.batches_store)
    cmd_submit(args, client)
    assert len(client.batches_store) == before


def test_collect_without_submit_is_skipped(tmp_path, capsys):
    from argparse import Namespace

    from data_pipeline.synth_pairs import cmd_collect

    cmd_collect(Namespace(out=str(tmp_path / "none.jsonl")), FakeClient())
    assert "跳过" in capsys.readouterr().out


def test_load_inputs_stops_early_for_small_limit(tmp_path):
    from data_pipeline.synth_pairs import load_inputs

    p = tmp_path / "big.jsonl"
    p.write_text("".join(json.dumps({"text": f"第{i}条文本内容"}, ensure_ascii=False) + "\n" for i in range(10000)),
                 encoding="utf-8")
    items = load_inputs(str(p), "text", 10, 0, 2, 400)
    assert len(items) == 10 and len(set(items)) == 10
    assert all(int(t[1:-5]) < 500 for t in items)  # 只扫描了前 limit*50 条


def test_truncated_reply_is_rejected():
    trunc = {"custom_id": "t", "error": None, "response": {"status_code": 200, "body": {
        "choices": [{"finish_reason": "length", "message": {"content": "我听说……"}}]}}}
    assert parse_output_line(json.dumps(trunc)) == ("t", None)


def test_meme_request_carries_length_limit():
    from data_pipeline.synth_pairs import meme_limit

    body = build_body("meme", "classical", "我好累", "qwen-flash")
    assert body["messages"][1]["content"].endswith(f"（改写结果不超过 {meme_limit('我好累')} 字）")
    assert meme_limit("我好累") == 40 and meme_limit("一" * 30) == 90 and meme_limit("一" * 80) == 150
    assert build_body("chat", "classical", "我好累", "qwen-flash")["messages"][1]["content"] == "我好累"


def test_sentence_inputs(tmp_path):
    from data_pipeline.synth_pairs import load_inputs, split_sentences

    text = "早睡早起有助于身体健康。你可以试试每天10点睡觉！**注意**：不要喝咖啡。“坚持下去，你会看到变化的。”"
    assert split_sentences(text) == ["早睡早起有助于身体健康。", "坚持下去，你会看到变化的。"]
    p = tmp_path / "sft.jsonl"
    p.write_text(json.dumps({"messages": [{"role": "user", "content": "怎么早起？"},
                                          {"role": "assistant", "content": text}]}, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    assert sorted(load_inputs(str(p), "assistant", 0, 0, 8, 40, sentences=True)) == sorted(split_sentences(text))
