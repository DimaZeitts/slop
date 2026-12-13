import argparse
import json
import re
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
from bs4 import BeautifulSoup

from collect_fineweb import domain_of
from splits import signature

STACK_SITES = {
    "so": ("stackoverflow", "en", "code", 40),
    "ru_so": ("ru.stackoverflow", "ru", "code", 40),
    "math": ("math", "en", "qa", 30),
    "academia": ("academia", "en", "qa", 30),
    "forums": ("meta.stackexchange", "en", "forum", 35),
}
ARXIV = ("https://export.arxiv.org/api/query?search_query=cat:cs.CL+AND+"
         "submittedDate:%5B201801010000+TO+202101010000%5D&start=0&max_results=35")


def cached(url, path):
    if not path.exists():
        with urlopen(url, timeout=40) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def external(cache):
    rows = []
    for key, (site, lang, genre, n) in STACK_SITES.items():
        query = urlencode(dict(site=site, pagesize=n, sort="votes", fromdate=1420070400,
                               todate=1577836800, filter="withbody"))
        raw = cached(f"https://api.stackexchange.com/2.3/questions?{query}", cache / f"source_{key}")
        for item in json.loads(raw)["items"]:
            soup = BeautifulSoup(item["body"], "html.parser")
            if genre == "code" and not soup.find("pre"):
                continue
            title = BeautifulSoup(item["title"], "html.parser").get_text()
            author = item.get("owner", {}).get("display_name", "")
            rows.append(dict(text=title + "\n\n" + soup.get_text("\n"), title=title, lang=lang,
                             url=item["link"], source=site, genre=genre, author=author,
                             license=item.get("content_license", "CC BY-SA")))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(cached(ARXIV, cache / "source_arxiv"))
    for entry in root.findall("a:entry", ns):
        text = lambda field: " ".join(entry.findtext(f"a:{field}", namespaces=ns).split())
        rows.append(dict(text=text("summary"), title=text("title"), lang="en", url=text("id"),
                         source="arxiv", genre="science",
                         author=", ".join(a.text for a in entry.findall("a:author/a:name", ns)),
                         license="See arXiv item; metadata terms apply"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fineweb", required=True)
    parser.add_argument("--cache", type=Path, default=Path("source_cache"))
    parser.add_argument("--out", default="sources.parquet")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    web = pd.read_parquet(args.fineweb)
    web = web[web.year.eq(2017)].copy()
    web["title"] = web.text.map(lambda s: next((line.strip()[:140] for line in s.splitlines()
                                              if 15 <= len(line.strip()) <= 160), s[:100]))
    web["genre"], web["author"], web["license"] = "web", "", "ODC-By 1.0; underlying content retains rights"
    cols = ["text", "title", "lang", "url", "source", "genre", "author", "license"]
    frame = pd.concat([web[cols], pd.DataFrame(external(args.cache))], ignore_index=True)
    frame["fingerprint"] = frame.text.map(signature)
    frame["domain"] = frame.url.map(domain_of)
    frame = frame.drop_duplicates("fingerprint").drop_duplicates("url")
    frame = frame[frame.text.map(lambda s: len(re.findall(r"[^\W\d_]+", s)) >= 60)]
    selected = []
    for (genre, lang), part in frame.groupby(["genre", "lang"]):
        size = 48 if genre == "web" else 14
        sample = part.sample(frac=1, random_state=42)
        if genre == "web":
            sample = sample.drop_duplicates("domain")
        selected.append(sample.head(size))
    result = pd.concat(selected, ignore_index=True)
    result["group_id"] = result.apply(
        lambda row: sha256((row.domain if row.genre == "web" else row.url).encode()).hexdigest()[:20],
        axis=1)
    result["split"] = result.group_id.map(lambda g: "test" if int(g[:8], 16) % 10 < 2 else
                                         ("val" if int(g[:8], 16) % 10 < 4 else "train"))
    result.loc[result.genre.ne("web"), "split"] = "test"
    result[cols + ["domain", "group_id", "split"]].to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
