import numpy as np
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


SEED = 42


def lexical(kind):
    options = dict(dtype=np.float32, sublinear_tf=True, min_df=2, max_features=180000)
    if kind == "char":
        options.update(analyzer="char_wb", ngram_range=(2, 5))
    else:
        options.update(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), max_features=90000)
    return make_pipeline(TfidfVectorizer(**options),
                         LogisticRegression(C=8 if kind == "char" else 4, max_iter=500,
                                            class_weight="balanced", solver="liblinear", random_state=SEED))


def fit_style(features, labels):
    return LGBMClassifier(n_estimators=400, learning_rate=0.035, num_leaves=15,
                          min_child_samples=15, colsample_bytree=0.8, reg_lambda=2,
                          verbosity=-1, deterministic=True, force_col_wise=True, n_jobs=2,
                          random_state=SEED, class_weight="balanced").fit(features, labels)


def fit_embedding(features, labels):
    return make_pipeline(Normalizer(), LogisticRegression(C=30, max_iter=400,
                                                          class_weight="balanced")).fit(features, labels)


def style_scores(model, features):
    return model.booster_.predict(features, raw_score=True, num_threads=2)


def threshold(labels, scores):
    p, r, values = precision_recall_curve(labels, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(values[np.argmax(f)])


def fit_base(texts, features, embedding, labels):
    return dict(char=lexical("char").fit(texts, labels),
                word=lexical("word").fit(texts, labels),
                style=fit_style(features, labels),
                embedding=fit_embedding(embedding, labels))


def margins(models, texts, features, embedding=None):
    columns = dict(char=models["char"].decision_function(texts),
                   word=models["word"].decision_function(texts),
                   style=style_scores(models["style"], features))
    if embedding is not None:
        columns["embedding"] = models["embedding"].decision_function(embedding)
    return columns


def combine(columns, params):
    matrix = np.column_stack([columns[k] for k in ("char", "word", "style")])
    return ((matrix - params["center"]) / params["scale"]) @ params["weights"]


def fit_combiner(columns, labels):
    matrix = np.column_stack([columns[k] for k in ("char", "word", "style")])
    center, scale = matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-8)
    standard = (matrix - center) / scale
    candidates = [(a, b, 5 - a - b) for a in range(6) for b in range(6 - a)]
    weights = max(candidates, key=lambda w: average_precision_score(labels, standard @ w))
    return dict(center=center, scale=scale, weights=np.array(weights) / 5)
