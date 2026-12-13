import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from generate import acceptable, leading
from llm import chat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--splits", default="results/public_splits.csv")
    parser.add_argument("--server", default="http://127.0.0.1:19283")
    parser.add_argument("--out", default="results/attacks.parquet")
    args = parser.parse_args()
    splits = pd.read_csv(args.splits, dtype={"id": str})
    data = pd.read_parquet(args.public).merge(splits, on="id")
    eligible = data.query("fold == 0 and lang in ['en', 'ru'] and length >= 400")
    jobs = []
    for _, part in eligible.groupby(["lang", "label"]):
        jobs.extend(part.sample(n=min(12, len(part)), random_state=42).itertuples())

    def transform(item):
        i, row = item
        ln = "Russian" if row.lang == "ru" else "English"
        original = leading(row.text, 95)
        instruction = ("Rewrite with different vocabulary, syntax and sentence order"
                       if row.label else "Lightly copyedit the passage for grammar and clarity. Preserve wording")
        prompt = (f"{instruction}. Keep the meaning and facts. Use {ln} and about 85 words. "
                  "Output only the edited passage.\n\n" + original)
        edited = chat(args.server, prompt, 180 if row.lang == "en" else 220, 4242 + i)
        if not acceptable(edited, row.lang):
            return None
        return dict(id=row.id + "-edit", source_id=row.id, group_id=row.group_id, original=original,
                    text=edited, prompt=prompt, lang=row.lang, label=row.label,
                    generator=row.generator, case="paraphrase" if row.label else "copyedit")

    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(transform, enumerate(jobs)) if r is not None]
    pd.DataFrame(rows).to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
