import argparse

import numpy as np
import pandas as pd

from representations import Encoder, cut, plain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", required=True)
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    frame = pd.read_parquet(args.data)
    encode = Encoder(args.models)
    texts = [cut(text) for text in frame.text]
    if args.plain:
        texts = [plain(text) for text in texts]
    np.savez_compressed(args.out, id=frame.id.astype(str).to_numpy(dtype=str), x=encode.encode(texts))


if __name__ == "__main__":
    main()
