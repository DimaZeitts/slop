# Детектор сгенерированного веб-текста

## Разметка закрытой выборки

Linux x86-64, Python 3.12.16, CPU, 4 ГБ RAM, OpenMP (`libgomp1` в Ubuntu). Разметка работает офлайн без CUDA. Веса [weights.joblib](weights.joblib) входят в комплект.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

Вход: UTF-8 JSONL с полями `id` и `text`. Выход: CSV `id,score,pred`. Высокий скор соответствует классу LLM, порог берётся из весов. Для текстов длиннее 10 000 символов используются начало (5 000), середина и конец (по 2 500).

### Самопроверка

```bash
python predict.py --input sample_input.jsonl --output sample_run.csv
python -c 'import pandas as pd; pd.read_parquet("public.parquet", columns=["id", "text"]).to_json("public_input.jsonl", orient="records", lines=True, force_ascii=False)'
python predict.py --input public_input.jsonl --output public_predictions.csv
python evaluate.py --labels public.parquet --predictions public_predictions.csv
```

Отложенные метрики приведены в [отчёте](REPORT.md).

## Воспроизведение исследования

Seed = 42. Контрольные суммы моделей приведены в [карточке данных](DATA_CARD.md).

```bash
pip install -r requirements-research.txt
mkdir -p models
curl -fL 'https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/onnx/model_quint8_avx2.onnx' -o models/minilm.onnx
curl -fL 'https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/tokenizer.json' -o models/minilm_tokenizer.json
python embed.py --data public.parquet --out public_embed.npz
python embed.py --data pairs.parquet --out pair_embed.npz
python train.py --embed public_embed.npz
python collect_fineweb.py
python prevalence.py --sample fineweb_sample.parquet
```

### Zero-shot и итоговые метрики

```bash
curl -fL 'https://huggingface.co/Xenova/flan-t5-small/resolve/main/onnx/encoder_model_quantized.onnx' -o models/flan_encoder.onnx
curl -fL 'https://huggingface.co/Xenova/flan-t5-small/resolve/main/onnx/decoder_model_quantized.onnx' -o models/flan_decoder.onnx
curl -fL 'https://huggingface.co/Xenova/flan-t5-small/resolve/main/tokenizer.json' -o models/flan_tokenizer.json
python prepare_attack_judge.py
python judge.py --data public.parquet pairs.parquet results/attack_judge_input.parquet --out results/judge_scores.csv
python research.py --public-embed public_embed.npz --pair-embed pair_embed.npz --public-judge results/judge_scores.csv --pair-judge results/judge_scores.csv --attack-judge results/judge_scores.csv
```

### Пересборка корпуса и атак

Для чисел в отчёте используйте готовые `pairs.parquet` и `results/attacks.parquet`. Для новой генерации скачайте веса.

```bash
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' -o models/qwen.gguf
curl -fL 'https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf' -o models/gemma.gguf
curl -fL 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf' -o models/llama.gguf
```

Запустите три экземпляра [llama-server b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) с параметрами `-t 2 -tb 2 -c 4096 -np 4 -ngl 0 --no-ui --host 127.0.0.1`.

| Аргумент `-m` | Аргумент `--port` |
|---|---:|
| `models/qwen.gguf` | 19281 |
| `models/gemma.gguf` | 19282 |
| `models/llama.gguf` | 19283 |

```bash
python collect_sources.py --fineweb fineweb_sample.parquet
python generate.py --sources sources.parquet
python attack.py
```
