import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np

from detectors import combine, margins
from representations import cut, feature_rows


def score_texts(bundle, raw):
    texts = [cut(text) for text in raw]
    return combine(margins(bundle["models"], texts, feature_rows(texts)), bundle["params"])


def write_batch(writer, rows, bundle):
    scores = score_texts(bundle, [r["text"] for r in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    writer.writerows((row["id"], float(score), int(score >= bundle["threshold"]))
                     for row, score in zip(rows, scores))


def predict(input_path, output_path, bundle):
    temp_path = None
    ids, batch = set(), []
    try:
        with input_path.open(encoding="utf-8") as source, NamedTemporaryFile(
                dir=output_path.parent, mode="w", encoding="utf-8", newline="", delete=False) as target:
            temp_path = Path(target.name)
            writer = csv.writer(target)
            writer.writerow(("id", "score", "pred"))
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                        or not isinstance(row.get("text"), str)):
                    raise ValueError(f"Invalid record on line {line_number}")
                if row["id"] in ids:
                    raise ValueError(f"Duplicate ID on line {line_number}")
                ids.add(row["id"])
                batch.append(row)
                if len(batch) == 128:
                    write_batch(writer, batch, bundle)
                    batch.clear()
            if batch:
                write_batch(writer, batch, bundle)
        temp_path.replace(output_path)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("weights.joblib"))
    args = parser.parse_args()
    predict(args.input, args.output, joblib.load(args.weights))


if __name__ == "__main__":
    main()
