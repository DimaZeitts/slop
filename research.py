import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detectors import combine, fit_base, fit_combiner, fit_embedding, fit_style, margins, style_scores, threshold
from evaluate import core, evaluate
from generate import leading
from representations import Encoder, FORMAT, cut, feature_rows
from train import aligned_embeddings


def stats(y, scores, decisions):
    if len(np.unique(y)) < 2:
        return None
    return dict(n=len(y), n_llm=int(np.sum(y)), **core(np.asarray(y), scores, decisions))


def scored(scores, limits, df, masks):
    return {name: {method: stats(df.label.to_numpy()[mask], values[mask], values[mask] >= limits[method])
                   for method, values in scores.items()}
            for name, mask in masks.items() if df.label[mask].nunique() == 2}


def confound_matrix(df, col):
    values = df[col]
    flags = np.asarray([len(FORMAT.findall(text)) for text in values])
    chars = values.str.len().to_numpy()
    return np.column_stack([np.log1p(chars), flags, values.str.count(r"\*\*|\x60|\]\("),
                            df.lang.eq("ru").astype(int)])


def covariates(df, train, test):
    result = {}
    for column in ("raw_text", "text"):
        x = confound_matrix(df, column)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(x[train], df.label[train])
        dev = model.decision_function(x[test])
        detail = {}
        for label, part in df.groupby("label"):
            detail[str(label)] = dict(median_chars=float(part[column].str.len().median()),
                                      median_words=float(part[column].str.split().str.len().median()),
                                      markdown_rate=float(part[column].map(
                                          lambda s: bool(FORMAT.search(s) or "**" in s or "`" in s)).mean()),
                                      ru_rate=float(part.lang.eq("ru").mean()))
        result[column] = dict(pr_auc=average_precision_score(df.label[test], dev),
                              roc_auc=roc_auc_score(df.label[test], dev), by_class=detail)
    return result


def cert_judge(path):
    if not path:
        return None
    return pd.read_csv(path, dtype={"id": str}).set_index("id").score


def judge_values(index, df):
    values = index.reindex(df.id)
    if values.isna().any():
        raise ValueError("Missing judge scores")
    return values.to_numpy()


def public_report(data, assign, public_dir, public_judge):
    full, fold0 = {}, {}
    labels = data.merge(assign, on="id", validate="one_to_one")
    files = sorted(public_dir.glob("*.csv"))
    for name in files:
        p = pd.read_csv(name, dtype={"id": str})
        full[name.stem] = evaluate(labels, p)
        fold0[name.stem] = evaluate(labels.query("fold == 0"), p, n_boot=0)
    if public_judge is not None:
        p = public_judge.reindex(labels.id).rename("score").reset_index()
        if p.score.isna().any():
            raise ValueError("Missing public judge scores")
        p["pred"] = p.score.ge(0).astype(int)
        p.to_csv(public_dir / "judge.csv", index=False)
        full["judge"] = evaluate(labels, p)
        fold0["judge"] = evaluate(labels.query("fold == 0"), p, n_boot=0)
    pred = pd.read_csv(public_dir / "ensemble.csv", dtype={"id": str})
    test = labels.query("fold == 0").merge(pred, on="id")
    errors = []
    for label, name, ascending in ((0, "fp", False), (1, "fn", True)):
        cases = test[test.label.eq(label) & test.pred.ne(label)].sort_values("score", ascending=ascending)
        errors.extend(dict(case=name, id=r.id, lang=r.lang, generator=r.generator,
                           length=r.length, score=r.score, excerpt=" ".join(r.text[:350].split()))
                      for r in cases.head(3).itertuples())
    return dict(full=full, heldout=fold0, errors=errors)


def logo(data, labels, texts, x, e, f, judge_index):
    result = {}
    for name in sorted(data.loc[data.label.eq(1), "generator"].unique()):
        known = data.generator.ne(name).to_numpy()
        train, val = (np.flatnonzero(mask & known) for mask in ((f > 1), (f == 1)))
        test = np.flatnonzero((f == 0) & ((labels == 0) | ~known))
        if np.unique(labels[test]).size < 2:
            continue
        training = fit_base(texts[train], x[train], e[train], labels[train])
        dev = margins(training, texts[val], x[val], e[val])
        model_args = fit_combiner(dev, labels[val])
        dev["ensemble"] = combine(dev, model_args)
        scored_test = margins(training, texts[test], x[test], e[test])
        scored_test["ensemble"] = combine(scored_test, model_args)
        results = {m: stats(labels[test], s, s >= threshold(labels[val], dev[m]))
                   for m, s in scored_test.items() if m != "word"}
        if judge_index is not None:
            s = judge_values(judge_index, data.iloc[test])
            results["judge"] = stats(labels[test], s, s >= 0)
        result[name] = results
        print("LOGO", name, flush=True)
    return result


def pair_study(df, embeds, pair_judge, bundle):
    texts = np.array([cut(text) for text in df.text], dtype=object)
    x, e = feature_rows(texts), aligned_embeddings(embeds, df)
    labels = df.label.to_numpy()
    train, val = df.split.eq("train"), df.split.eq("val")
    test = df.split.eq("test")
    web_test = test & df.genre.eq("web")
    style = fit_style(x[train], labels[train])
    embedding = fit_embedding(e[train], labels[train])
    own = dict(style=style_scores(style, x), embedding=embedding.decision_function(e))
    thresholds = {m: threshold(labels[val], s[val]) for m, s in own.items()}
    models = margins(bundle["models"], texts, x, e)
    models["ensemble"] = combine(models, bundle["params"])
    limits = bundle["thresholds"].copy()
    if pair_judge is not None:
        own["judge"] = models["judge"] = judge_values(pair_judge, df)
        thresholds["judge"] = limits["judge"] = 0
    masks = {genre: test & df.genre.eq(genre) for genre in sorted(df.genre.unique())}
    code = df.label.eq(0) & df.genre.eq("code") & df.text.str.contains(
        r"\b(?:import|function|void|def|const|var|class)\s+\w+|"
        r"\w+\s*=\s*[^=\s]|\w+\.\w+\(|</?\w+[^>]*>|=>",
        regex=True)
    masks["code_snippet"] = test & df.group_id.isin(df.group_id[code])

    return dict(trained_on_pairs=scored(own, thresholds, df, masks),
                trained_on_public=scored(models, limits, df, masks),
                confounders=covariates(df, train, web_test),
                counts=df.groupby(["split", "genre", "lang"]).size().rename("n").reset_index().to_dict("records"))


def attack_study(df, models, encoder, judge_index):
    data = df.copy()
    lengths = [min(len(a.split()), len(b.split())) for a, b in zip(data.original, data.text)]
    result = {}
    for col in ("original", "text"):
        texts = [leading(s, n) for s, n in zip(data[col], lengths)]
        scores = margins(models["models"], texts, feature_rows(texts), encoder.encode(texts))
        scores["ensemble"] = combine(scores, models["params"])
        thresholds = models["thresholds"].copy()
        if judge_index is not None:
            ids = data.id if col == "text" else data.id + "-original"
            scores["judge"] = judge_values(judge_index, data.assign(id=ids))
            thresholds["judge"] = 0
        result[col] = {case: {method: dict(n=int(mask.sum()), mean_score=float(values[mask].mean()),
                                           fired=float((values[mask] >= thresholds[method]).mean()))
                              for method, values in scores.items()}
                       for case in data.case.unique() if (mask := data.case.eq(case)).any()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--public-embed", required=True)
    parser.add_argument("--pairs", default="pairs.parquet")
    parser.add_argument("--pair-embed")
    parser.add_argument("--public-judge")
    parser.add_argument("--pair-judge")
    parser.add_argument("--attack-judge")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", default="models")
    parser.add_argument("--stage", choices=("all", "public", "logo", "pairs", "attacks"), default="all")
    args = parser.parse_args()
    stages = {"public", "logo", "pairs", "attacks"} if args.stage == "all" else {args.stage}
    folder = args.results
    public = pd.read_parquet(args.public)
    assign = pd.read_csv(folder / "public_splits.csv", dtype={"id": str})
    bundle = joblib.load(folder / "study_weights.joblib")
    public_judge = cert_judge(args.public_judge)
    outputs = {}
    if "public" in stages:
        outputs["metrics"] = public_report(public, assign, folder / "public", public_judge)
    if "logo" in stages:
        texts = np.array([cut(text) for text in public.text], dtype=object)
        outputs["logo"] = logo(public, public.label.to_numpy(), texts, feature_rows(texts),
                               aligned_embeddings(args.public_embed, public), assign.fold.to_numpy(), public_judge)
    if "pairs" in stages:
        outputs["pairs"] = pair_study(pd.read_parquet(args.pairs), args.pair_embed, cert_judge(args.pair_judge), bundle)
    if "attacks" in stages:
        outputs["attacks"] = attack_study(pd.read_parquet(folder / "attacks.parquet"), bundle,
                                          Encoder(args.models), cert_judge(args.attack_judge))
    for name, output in outputs.items():
        (folder / f"{name}.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
