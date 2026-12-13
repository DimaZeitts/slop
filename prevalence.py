import argparse
import json

import joblib
import numpy as np
import pandas as pd

from predict import score_texts

SEED, BOOT = 42, 2500


def beta_counts(k, n, rng):
    return rng.beta(k + 0.5, n - k + 0.5, BOOT)


def cluster_draws(frame, group, rng):
    counts = frame.groupby(group).pred.agg(["sum", "count"]).to_numpy()
    if len(counts) == 1 or frame.pred.nunique() == 1:
        return beta_counts(frame.pred.sum(), len(frame), rng)
    output = np.empty(BOOT)
    for start in range(0, BOOT, 100):
        selected = rng.integers(len(counts), size=(min(100, BOOT - start), len(counts)))
        k, n = counts[selected].sum(axis=1).T
        output[start:start + len(n)] = k / n
    return output


def rates(frame, rng):
    human, llm = (frame[frame.label.eq(label)] for label in (0, 1))
    fpr, tpr = human.pred.mean(), llm.pred.mean()
    f = cluster_draws(human, "group_id", rng)
    t = cluster_draws(llm, "group_id", rng)
    return dict(n_human=len(human), n_llm=len(llm), fpr=fpr, tpr=tpr), f, t


def estimate(sample, calibration, out, rates_file):
    rng = np.random.default_rng(SEED)
    by_lang = {lang: rates(frame, rng) for lang, frame in calibration.groupby("lang") if lang in {"en", "ru"}}
    top = set(sample.domain.value_counts().sort_index().nlargest(15).index)
    rows = []
    for (year, lang), part in sample.groupby(["year", "lang"]):
        stats, fpr, tpr = by_lang[lang]
        gap = stats["tpr"] - stats["fpr"]
        if gap <= 0:
            raise ValueError(f"Non-positive calibration gap for {lang}")
        groups = [("__all__", part), *list(part[part.domain.isin(top)].groupby("domain"))]
        for domain, group in groups:
            q = group.pred.mean()
            q_draws = cluster_draws(group, "domain", rng)
            usable = tpr > fpr
            draws = np.clip((q_draws[usable] - fpr[usable]) / (tpr[usable] - fpr[usable]), 0, 1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            point = np.clip((q - stats["fpr"]) / gap, 0, 1)
            rows.append(dict(year=year, lang=lang, domain=domain, n_docs=len(group), raw_share=q,
                             corrected_share=point, ci_low=min(lo, point), ci_high=max(hi, point)))
    pd.DataFrame(rows).to_csv(out, index=False)
    with open(rates_file, "w", encoding="utf-8") as handle:
        json.dump({lang: values[0] for lang, values in by_lang.items()}, handle, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--splits", default="results/public_splits.csv")
    parser.add_argument("--weights", default="weights.joblib")
    parser.add_argument("--out", default="cc_share.csv")
    parser.add_argument("--scored", default="results/cc_scores.parquet")
    parser.add_argument("--rates", default="results/cc_calibration.json")
    parser.add_argument("--reference", default="results/cc_2017_reference.json")
    args = parser.parse_args()
    model = joblib.load(args.weights)
    labels = pd.read_parquet(args.public)
    splits = pd.read_csv(args.splits, dtype={"id": str})
    held = labels.merge(splits, on="id").query("fold == 0").copy()
    held["pred"] = (score_texts(model, held.text) >= model["threshold"]).astype(int)
    sample = pd.read_parquet(args.sample).copy()
    sample = sample[~sample.url.isin(labels.url) & ~sample.text.isin(labels.text)]
    sample["score"] = np.concatenate([score_texts(model, sample.text.iloc[i:i + 256])
                                     for i in range(0, len(sample), 256)])
    sample["pred"] = (sample.score >= model["threshold"]).astype(int)
    ref = sample[sample.year.eq(2017)].groupby("lang").pred.agg(["count", "mean"])
    with open(args.reference, "w", encoding="utf-8") as handle:
        json.dump(ref.to_dict("index"), handle, indent=2)
    sample = sample[sample.year.ge(2018)]
    sample.drop(columns="text").to_parquet(args.scored, index=False)
    estimate(sample, held, args.out, args.rates)


if __name__ == "__main__":
    main()
