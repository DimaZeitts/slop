import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pandas as pd

from llm import chat
from representations import WORD, plain
from splits import signature

MODELS = {
    "Qwen2.5-0.5B-Instruct": "http://127.0.0.1:19281",
    "Gemma-3-270m-it": "http://127.0.0.1:19282",
    "Llama-3.2-1B-Instruct": "http://127.0.0.1:19283",
}
TASKS = ("rewrite", "title", "continue", "summary")
RU = re.compile(r"[а-яё]", re.I)


def leading(text, words):
    tokens = list(re.finditer(r"\S+", text))
    return text if len(tokens) <= words else text[:tokens[words - 1].end()]


def prompt_for(task, lang, excerpt, title, size):
    language = "Russian" if lang == "ru" else "English"
    tasks = {
        "rewrite": f"Rewrite the excerpt using different wording while preserving its facts.\n\n{excerpt}",
        "title": f"Write a standalone passage about the topic in this title.\n\n{title}",
        "continue": f"Write what comes immediately after this opening. Do not copy the opening.\n\n{leading(excerpt, 18)}",
        "summary": f"Summarize the main points in your own words.\n\n{excerpt}",
    }
    return (f"Write in {language}, about {size} words. Use ordinary prose. "
            f"Return only the text, without a heading, lists or markdown.\n\n{tasks[task]}")


def acceptable(text, lang):
    letters = WORD.findall(text)
    count_ru = len(RU.findall(text))
    n_letters = max(sum(map(len, letters)), 1)
    return (len(letters) >= 28 and len(set(w.lower() for w in letters)) / len(letters) >= 0.3
            and (count_ru / n_letters >= 0.58 if lang == "ru" else count_ru / n_letters <= 0.1))


def generate_pair(job):
    row, model, task, seed = job
    source = leading(row.text.strip(), 185)
    requested = 62 if task == "summary" else 85
    prompt = prompt_for(task, row.lang, source, row.title, requested)
    target = ""
    for offset in range(2):
        target = chat(MODELS[model], prompt, 180 if row.lang == "en" else 215, seed + 1000 * offset)
        if acceptable(target, row.lang) and signature(target) != signature(source):
            break
    else:
        return []
    raw_human = leading(source, requested)
    raw_llm = leading(target, requested)
    count = min(len(plain(raw_human).split()), len(plain(raw_llm).split()))
    if count < 26:
        return []
    human, llm = (leading(plain(text), count) for text in (raw_human, raw_llm))
    base = dict(url=row.url, title=row.title, lang=row.lang, genre=row.genre, source=row.source,
                author=row.author, license=row.license, group_id=row.group_id, split=row.split,
                task=task, prompt=prompt, pair_generator=model)
    return [
        dict(base, id=row.group_id + "-h", label=0, generator="human", text=human,
             raw_text=raw_human, length=len(human)),
        dict(base, id=row.group_id + "-g", label=1, generator=model, text=llm,
             raw_text=raw_llm, length=len(llm)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", required=True)
    parser.add_argument("--out", default="pairs.parquet")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    sources = pd.read_parquet(args.sources)
    jobs = []
    combinations = list(product(MODELS, TASKS))
    for _, part in sources.groupby(["genre", "lang"], sort=True):
        for i, row in enumerate(part.itertuples()):
            jobs.append((row, *combinations[i % len(combinations)], 42 + len(jobs)))
    jobs.sort(key=lambda job: job[3] % 17)
    with ThreadPoolExecutor(args.workers) as pool:
        rows, seen = [], set()
        for i, pair in enumerate(pool.map(generate_pair, jobs), 1):
            fingerprints = {signature(row["text"]) for row in pair}
            if len(fingerprints) == 2 and not seen.intersection(fingerprints):
                seen.update(fingerprints)
                rows.extend(pair)
            if i % 12 == 0:
                print(i, len(rows), flush=True)
    pd.DataFrame(rows).to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
