"""风格强度分类器：字符 n-gram TF-IDF + 逻辑回归，每种风格一个二分类器，输出 P(浓度 >= 2)。

训练数据来自 synth_pairs score 任务（{"text","style","score"}），可额外给地道文本作负例。
    python -m eval.style_classifier train --scores data/synth/*_score.jsonl \
        --negatives data/clean/general/wiki_zh.jsonl --out data/style_clf.pkl
    python -m eval.style_classifier predict --model data/style_clf.pkl --style classical --text "呜呼！……"
"""
import argparse
import itertools
import pickle
import random
from collections import defaultdict

from data_pipeline.textutil import read_jsonl

STYLES = ("classical", "english", "japanese")


class StyleClassifier:
    def __init__(self, models: dict):
        self.models = models

    @classmethod
    def load(cls, path: str) -> "StyleClassifier":
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.models, f)

    def score(self, texts: list[str], style: str) -> list[float]:
        return self.models[style].predict_proba(texts)[:, 1].tolist()


def build_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, max_features=300_000, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
    )


def train(score_files, negative_files, n_neg, threshold, seed):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    data = defaultdict(list)
    for p in score_files:
        for r in read_jsonl(p):
            data[r["style"]].append((r["text"], int(r["score"] >= threshold)))
    negs = []
    for p in negative_files:
        negs += [r["text"][:400] for r in itertools.islice(read_jsonl(p), n_neg)]

    rng = random.Random(seed)
    models = {}
    for style in STYLES:
        rows = data.get(style, [])
        # 其他风格的高分样本也是本风格的负例
        rows += [(t, 0) for s, rs in data.items() if s != style for t, y in rs if y == 1]
        rows += [(t, 0) for t in rng.sample(negs, min(len(negs), max(len(rows), 1)))]
        if len({y for _, y in rows}) < 2:
            print(f"[skip] {style}: 数据不足")
            continue
        X, y = zip(*rows)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=y)
        clf = build_pipeline().fit(Xtr, ytr)
        auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
        print(f"{style}: n={len(rows)} pos={sum(y)} AUC={auc:.3f}")
        models[style] = build_pipeline().fit(X, y)
    return StyleClassifier(models)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--scores", nargs="+", required=True)
    t.add_argument("--negatives", nargs="*", default=[])
    t.add_argument("--n_neg", type=int, default=20000)
    t.add_argument("--threshold", type=int, default=2)
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--style", required=True, choices=STYLES)
    p.add_argument("--text", required=True)
    args = ap.parse_args()

    if args.cmd == "train":
        train(args.scores, args.negatives, args.n_neg, args.threshold, args.seed).save(args.out)
        print(f"-> {args.out}")
    else:
        print(f"{StyleClassifier.load(args.model).score([args.text], args.style)[0]:.3f}")


if __name__ == "__main__":
    main()
