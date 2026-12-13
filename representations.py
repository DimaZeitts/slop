import re
import unicodedata
import zlib
from collections import Counter
from math import log1p
from pathlib import Path

import numpy as np

MAX_CHARS = 10000
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
TOKEN = re.compile(r"\w+|[^\w\s]")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
FORMAT = re.compile(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|[-*+•][ \t]+|\d{1,3}[.)][ \t]+|>[ \t]*)")
NOISE = re.compile(r"https?://|www\.|@\w+|©|\b(?:cookies?|javascript|privacy policy|all rights reserved)\b", re.I)
INTRO = re.compile(r"here(?: is|'s) (?:the|a) (?:rewritten|rephrased|revised|summary)|NO_REPHRASE|"
                   r"(?:вот|ниже) (?:переписанный|перефразированный|краткий пересказ)", re.I)
PUNCT = ".,:;!?…-\u2013\u2014_#*()[]{}<>/\\|=%+&@'\u0022‘’“”«»"
CONNECTORS = ("however", "moreover", "overall", "therefore", "important", "including", "additionally",
              "furthermore", "whether", "various", "provides", "offers", "can", "may", "that", "and",
              "также", "однако", "кроме", "важно", "таким", "например", "является", "позволяет",
              "может", "который", "включает", "обеспечивает", "это", "что", "для", "свой", "как")


def cut(text):
    if len(text) <= MAX_CHARS:
        return text
    middle = len(text) // 2
    return text[:5000] + "\n" + text[middle - 1250:middle + 1250] + "\n" + text[-2500:]


def plain(text):
    text = FORMAT.sub("", text)
    text = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return " ".join(re.sub(r"[*_`#]+", "", text).split())


def moments(lengths):
    if not lengths:
        return [0.0] * 6
    x = np.asarray(lengths)
    return [x.mean(), x.std(), x.min(), x.max(), *np.quantile(x, [0.25, 0.75])]


def diversity(tokens):
    n = len(tokens)
    counts = Counter(tokens)
    return [len(counts) / max(n, 1),
            sum(c == 1 for c in counts.values()) / max(n, 1),
            max(counts.values(), default=0) / max(n, 1)]


def style(text):
    ls = [line.strip() for line in text.splitlines() if line.strip()]
    words = WORD.findall(text.lower())
    chars = Counter(text)
    counts = Counter(words)
    seqs = [x for x in SENTENCE.split(text) if x.strip()]
    n, nw = max(len(text), 1), max(len(words), 1)
    raw = text.encode("utf-8")
    ngrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    categories = Counter(unicodedata.category(c)[0] for c in text)
    return [
        log1p(len(text)), log1p(len(words)), log1p(len(ls)), log1p(len(seqs)),
        len(raw) / n, len(zlib.compress(raw)) / max(len(raw), 1),
        sum(c.isdigit() for c in text) / n, sum(c.isupper() for c in text) / n,
        sum(c.isspace() for c in text) / n, sum(ord("а") <= ord(c) <= ord("я") for c in text.lower()) / n,
        sum(c.isascii() and c.isalpha() for c in text) / n,
        sum(c.istitle() for c in WORD.findall(text)) / nw,
        len(FORMAT.findall(text)) / max(len(ls), 1), len(NOISE.findall(text)) / nw,
        len(INTRO.findall(text[:500])), text.count("\n\n") / max(len(ls), 1),
        sum(len(line) < 35 for line in ls) / max(len(ls), 1),
        sum(s.endswith((".", "!", "?")) for s in seqs) / max(len(seqs), 1),
        sum(s.startswith(("*", "#", "•")) for s in ls) / max(len(ls), 1),
        len(set(ls)) / max(len(ls), 1), len(set(seqs)) / max(len(seqs), 1),
        *(categories[k] / n for k in "LNPSZCM"),
        *(chars[c] / n for c in PUNCT), *(counts[w] / nw for w in CONNECTORS),
        *moments([len(w) for w in words]), *moments([len(line) for line in ls]),
        *moments([len(WORD.findall(s)) for s in seqs]),
        *diversity(words), *diversity(words[:100]), *diversity(ngrams),
    ]


def feature_rows(texts):
    return np.asarray([style(text) + style(text[:1000]) for text in texts], dtype=np.float32)


class Encoder:
    def __init__(self, models):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        models = Path(models)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(models / "minilm.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(models / "minilm_tokenizer.json"))
        self.tokenizer.enable_truncation(128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")

    def encode(self, texts):
        windows = [part for text in texts for part in (text[:650], text[-650:])]
        rows = []
        for start in range(0, len(windows), 64):
            enc = self.tokenizer.encode_batch(windows[start:start + 64])
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            arrays = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                      "attention_mask": mask,
                      "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
            hidden = self.session.run(None, {i.name: arrays[i.name] for i in self.session.get_inputs()})[0]
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            rows.append(pooled.astype(np.float32))
        result = np.concatenate(rows)
        return np.concatenate([result[::2], result[1::2]], axis=1)
