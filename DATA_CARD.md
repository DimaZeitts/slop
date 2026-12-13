# Карточка парного корпуса

`pairs.parquet` содержит 131 пару (262 текста), из них 94 en и 37 ru. Метка 0 означает авторский фрагмент, 1 означает генерацию. `group_id` связывает обе строки пары, `split` задаёт разбиение 48/16/67 пар для train/val/test. Веб сгруппирован по домену, невебовые источники целиком в test. До генерации удалены дубликаты URL и текста, после неё исключены пары с повторяющимися фрагментами.

## Источники и условия использования

| Источник | Материал | Условия |
|---|---|---|
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Английский и русский веб, срез 2017 года | ODC-By 1.0 для датасетов. У исходных страниц сохраняются условия правообладателей |
| [Stack Exchange API](https://api.stackexchange.com/docs) | Обсуждения Meta Stack Exchange, Math, Academia и вопросы с кодом Stack Overflow, включая русскую версию. Исходные вопросы 2015-2019 годов | CC BY-SA. Версия лицензии, автор и ссылка указаны в данных |
| [arXiv API](https://info.arxiv.org/help/api/) | Аннотации статей cs.CL за 2018-2020 годы | Для метаданных действуют [условия arXiv](https://info.arxiv.org/help/api/tou.html). Лицензия статьи указана на её странице |

## Генераторы

| Модель | Файл | Лицензия |
|---|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | Q4_K_M | Apache 2.0 |
| [Gemma 3 270M IT](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF) | Q8_0 | [Gemma Terms](https://ai.google.dev/gemma/terms) |
| [Llama 3.2 1B Instruct](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | Q4_K_M | Llama 3.2 Community License |

Принято 50 пар Qwen, 29 Gemma и 52 Llama. Задания и число пар: переписывание (35), генерация по заголовку (37), продолжение первых 18 слов (25), пересказ (34). Точный промпт сохранён в `prompt`. Запрошено 62 слова для пересказа, 85 для остальных заданий. Температура 0,65, top-p 0,9, до двух попыток. Отсеяны слишком короткие, повторяющиеся и написанные неподходящим алфавитом ответы.

`raw_text` хранит фрагмент до обработки. Для `text` унифицированы пробелы, удалены основные маркеры Markdown и уравнено число слов в паре. Сохранность смысла и фактов вручную не оценивалась.

## Контрольные суммы весов исследования

| Файл | SHA-256 |
|---|---|
| `qwen.gguf` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| `gemma.gguf` | `0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3` |
| `llama.gguf` | `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83` |
| `minilm.onnx` | `98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f` |
| `minilm_tokenizer.json` | `2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8` |
| `flan_encoder.onnx` | `968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90` |
| `flan_decoder.onnx` | `7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216` |
| `flan_tokenizer.json` | `d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335` |
