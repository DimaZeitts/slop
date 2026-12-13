import json
from urllib.request import Request, urlopen


def call(server, route, payload):
    req = Request(f"{server.rstrip('/')}/{route}", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as response:
        return json.load(response)


def chat(server, prompt, max_tokens, seed):
    data = call(server, "v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}], "temperature": 0.65,
                 "top_p": 0.9, "max_tokens": max_tokens, "seed": seed})
    return data["choices"][0]["message"]["content"].strip()

