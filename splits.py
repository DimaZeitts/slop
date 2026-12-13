import html
import re
from hashlib import sha256
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from collect_fineweb import domain_of
from detectors import SEED
from representations import cut


def signature(text):
    return sha256(re.sub(r"\W+", "", html.unescape(text).casefold()).encode()).hexdigest()


def group_public(df):
    parents = list(range(len(df)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def link(a, b):
        parents[root(a)] = root(b)

    seen = {}
    for i, row in enumerate(df.itertuples()):
        keys = [("text", signature(row.text))]
        domain = domain_of(row.url)
        if domain:
            keys.append(("domain", domain))
        try:
            path = urlsplit(row.url).path.rstrip("/").lower()
        except ValueError:
            path = ""
        if len(path) >= 45:
            keys.append(("path", path))
        for key in keys:
            if key in seen:
                link(i, seen[key])
            else:
                seen[key] = i
    vectors = HashingVectorizer(analyzer="char", ngram_range=(5, 5), alternate_sign=False,
                               n_features=2 ** 19, binary=True, dtype=np.float32).transform(
                                   [cut(text)[:2500] for text in df.text])
    for start in range(0, len(df), 48):
        scores = vectors[start:start + 48] @ vectors.T
        scores = scores.tocoo()
        close = scores.data >= 0.88
        for row, col in zip(scores.row[close], scores.col[close]):
            if start + row < col:
                link(start + row, col)
    group = [str(root(i)) for i in range(len(df))]
    return np.array(group)


def public_splits(df):
    groups = group_public(df)
    strata = df.label.astype(str) + "_" + df.lang
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.empty(len(df), dtype=int)
    for fold, (_, test) in enumerate(splitter.split(df, strata, groups)):
        folds[test] = fold
    return pd.DataFrame(dict(id=df.id, group_id=groups, fold=folds))
