import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen, urlretrieve

import pandas as pd

import tldextract

EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
FINEWEB = "HuggingFaceFW/fineweb"
FINEWEB2 = "HuggingFaceFW/fineweb-2"
RU_URL = ("https://huggingface.co/datasets/" + FINEWEB2 +
          "/resolve/refs%2Fconvert%2Fparquet/rus_Cyrl/test/0000.parquet")
DUMPS = {2017: 43, 2018: 47, 2019: 47, 2020: 45, 2021: 43, 2022: 40,
         2023: 40, 2024: 42, 2025: 26}
OFFSETS = (400, 4600, 9800, 24300, 51600)


def domain_of(url):
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return ""
    return EXTRACT(host).top_domain_under_public_suffix or host


def get_rows(task):
    year, offset = task
    dump = f"CC-MAIN-{year}-{DUMPS[year]:02d}"
    query = urlencode(dict(dataset=FINEWEB, config=dump, split="train", offset=offset, length=100))
    for attempt in range(3):
        try:
            with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=40) as response:
                rows = json.load(response)["rows"]
            print(year, offset, len(rows), flush=True)
            return [x["row"] for x in rows]
        except OSError:
            if attempt == 2:
                raise
            sleep(attempt + 1)


def prepare(frame, lang, name):
    frame = frame[["id", "url", "text", "date", "dump"]].copy()
    frame["date"] = frame.date.astype(str)
    frame["year"] = frame.date.str[:4].astype(int)
    frame["domain"] = frame.url.map(domain_of)
    frame["lang"] = lang
    frame["source"] = name
    return frame[frame.domain.ne("") & frame.text.str.len().ge(300)].drop_duplicates(["year", "text"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ru-cache", type=Path, default=Path("fineweb2_ru_test.parquet"))
    parser.add_argument("--out", default="fineweb_sample.parquet")
    args = parser.parse_args()
    if not args.ru_cache.exists():
        download = args.ru_cache.with_suffix(".part")
        urlretrieve(RU_URL, download)
        download.replace(args.ru_cache)
    ru = prepare(pd.read_parquet(args.ru_cache), "ru", FINEWEB2)
    ru = pd.concat([part.sample(min(500, len(part)), random_state=4200 + year)
                    for year, part in ru[ru.year.between(2017, 2024)].groupby("year")])
    tasks = [(year, offset) for year in DUMPS for offset in OFFSETS]
    with ThreadPoolExecutor(12) as pool:
        pages = list(pool.map(get_rows, tasks))
    en = prepare(pd.DataFrame([row for page in pages for row in page]), "en", FINEWEB)
    result = pd.concat([en, ru], ignore_index=True)
    result.drop_duplicates(["year", "url"]).drop_duplicates("id").to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
