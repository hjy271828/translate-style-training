import gzip
import json
import zipfile

from data_pipeline.download import _swift_turns, clean_sub, parse_bitext, parse_mnbvc, parse_opus


def test_parse_bitext(tmp_path):
    p = tmp_path / "bitext.txt"
    p.write_text("古文：假之以便。\n现代文：故意露出破绽。\n\n古文：断其援应。\n现代文：切断援兵。\n\n", encoding="utf-8")
    assert list(parse_bitext(str(p))) == [("假之以便。", "故意露出破绽。"), ("断其援应。", "切断援兵。")]


def test_parse_opus_groups_by_doc(tmp_path):
    zp = tmp_path / "en-zh_cn.txt.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("OpenSubtitles.en-zh_cn.en", "Hi\nBye\nYes\n")
        z.writestr("OpenSubtitles.en-zh_cn.zh_cn", "你好\n再见\n是的\n")
        z.writestr("OpenSubtitles.en-zh_cn.ids",
                   "en/1/a.xml.gz\tzh_cn/1/a.xml.gz\t1\t1\n"
                   "en/1/a.xml.gz\tzh_cn/1/a.xml.gz\t2\t2\n"
                   "en/2/b.xml.gz\tzh_cn/2/b.xml.gz\t1\t1\n")
    docs = list(parse_opus(str(zp), "en"))
    assert [len(l) for _, l in docs] == [2, 1]
    assert docs[0][1][1] == ("Bye", "再见")


def test_parse_mnbvc_skips_duplicates(tmp_path):
    p = tmp_path / "a.jsonl.gz"
    rows = [
        {"文件名": "x", "en_text": "Wait!", "zh_text": "等等  你沒必要相信", "是否重复": False},
        {"文件名": "x", "en_text": "dup", "zh_text": "重复", "是否重复": True},
        {"文件名": "y", "en_text": "Go", "zh_text": "走", "是否重复": False},
    ]
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    docs = list(parse_mnbvc(str(p), "en"))
    assert [d for d, _ in docs] == ["x", "y"]
    assert docs[0][1] == [("Wait!", "等等  你沒必要相信")]


def test_swift_turns_and_subtitle_cleanup():
    raw = json.dumps([{"from": "user", "value": "你好"}, {"from": "assistant", "value": "我听说"}])
    assert _swift_turns(raw) == [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "我听说"}]
    assert _swift_turns("[]") == []
    assert clean_sub("- 等等  你").startswith("等等，")
