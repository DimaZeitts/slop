import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from detectors import combine, fit_base, fit_combiner, margins, threshold
from evaluate import evaluate
from representations import cut, feature_rows
from splits import public_splits


def aligned_embeddings(path, frame):
    data = np.load(path)
    positions = pd.Index(data["id"]).get_indexer(frame.id)
    if min(positions) < 0:
        raise ValueError(f"{path} lacks embeddings for some documents")
    return data["x"][positions]


def save_predictions(folder, ids, columns, thresholds, indices):
    for method, scores in columns.items():
        name = folder / f"{method}.csv"
        frame = pd.DataFrame(dict(id=ids.iloc[indices], score=scores,
                                  pred=(scores >= thresholds[method]).astype(int)))
        frame.to_csv(name, mode="a", index=False, header=not name.exists())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--embed", required=True)
    parser.add_argument("--out", default="results")
    parser.add_argument("--weights", default="weights.joblib")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "public"
    folder.mkdir(exist_ok=True)
    for method in ["char", "word", "style", "embedding", "ensemble"]:
        (folder / f"{method}.csv").unlink(missing_ok=True)
    df = pd.read_parquet(args.public)
    assignments = public_splits(df)
    assignments.to_csv(out / "public_splits.csv", index=False)
    y = df.label.to_numpy()
    f = assignments.fold.to_numpy()
    texts = np.array([cut(text) for text in df.text], dtype=object)
    x = feature_rows(texts)
    e = aligned_embeddings(args.embed, df)
    for fold in range(5):
        val_fold = (fold + 1) % 5
        test, val = np.flatnonzero(f == fold), np.flatnonzero(f == val_fold)
        train = np.flatnonzero((f != fold) & (f != val_fold))
        models = fit_base(texts[train], x[train], e[train], y[train])
        dev = margins(models, texts[val], x[val], e[val])
        model_args = fit_combiner(dev, y[val])
        dev["ensemble"] = combine(dev, model_args)
        thresholds = {k: threshold(y[val], s) for k, s in dev.items()}
        scores = margins(models, texts[test], x[test], e[test])
        scores["ensemble"] = combine(scores, model_args)
        save_predictions(folder, df.id, scores, thresholds, test)
        joined = df.iloc[test].assign(group_id=assignments.group_id.iloc[test])
        print(fold, len(train), len(val), len(test),
              {k: round(evaluate(joined, pd.DataFrame({"id": joined.id, "score": s,
                                                       "pred": (s >= thresholds[k]).astype(int)}), 0)["pr_auc"], 4)
               for k, s in scores.items()}, flush=True)
        if fold == 0:
            release = {k: models[k] for k in ("char", "word", "style")}
            joblib.dump(dict(models=release, params=model_args, threshold=thresholds["ensemble"]),
                        args.weights, compress=3)
            joblib.dump(dict(models=models, params=model_args, thresholds=thresholds),
                        out / "study_weights.joblib", compress=3)


if __name__ == "__main__":
    main()
