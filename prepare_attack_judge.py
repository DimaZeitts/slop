import pandas as pd

from generate import leading


def main():
    df = pd.read_parquet("results/attacks.parquet")
    counts = [min(len(a.split()), len(b.split())) for a, b in zip(df.original, df.text)]
    frames = [pd.DataFrame({"id": df.id + suffix,
                            "text": [leading(s, n) for s, n in zip(df[col], counts)]})
              for col, suffix in (("original", "-original"), ("text", ""))]
    pd.concat(frames, ignore_index=True).to_parquet("results/attack_judge_input.parquet", index=False)


if __name__ == "__main__":
    main()
