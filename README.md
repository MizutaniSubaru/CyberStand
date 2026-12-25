# CyberStand

Offline chat-corpus cleaner and lightweight local RAG prototype for building a personal digital twin from exported IM/WeChat logs.

- **Corpus Cleaner** (`clean_corpus.py`): Zero-dependency Python CLI that turns raw chat exports (JSON / JSONL) into clean, redacted datasets for SFT (`mlx-lm`, `LLaMA-Factory`) and RAG.
- **Local RAG** (`rag/`): Minimal local vector retriever (`bge-small-zh-v1.5` + `numpy`) paired with any OpenAI-compatible chat API (e.g., DeepSeek).

## Structure

```text
CyberStand/
├── clean_corpus.py                  # Corpus cleaning CLI (stdlib only)
├── cleaner/                         # Rules, I/O adapters, pipeline, reporting
├── config/
│   ├── cleaner_config.json          # Default cleaning thresholds & filler lexicon
│   └── sensitive_words.example.json # Custom entity redaction template
├── rag/
│   ├── build_index.py               # Turn-aware chunking + local embedding index
│   └── chat_rag.py                  # Cosine retrieval + OpenAI-compatible chat CLI
└── tests/
    └── test_cleaner.py
```

## 1. Clean Your Chat Corpus

Requires Python 3.10+ (no third-party packages).

### Configure custom redaction (optional, local only)

```bash
cp config/sensitive_words.example.json config/sensitive_words.json
```

Add `{"real_word": "replacement"}` pairs (and optional `_regex` rules) to `config/sensitive_words.json`. This file is gitignored.

### Inspect before writing

```bash
python3 clean_corpus.py -i your_chats.jsonl --inspect-only \
  --report output/report.json \
  --audit-dropped output/audit_dropped.jsonl
```

### Run full cleaning

```bash
python3 clean_corpus.py -i your_chats.jsonl \
  -o output/cleaned_corpus.jsonl \
  --split-dir output/sft \
  --rag-output output/rag_corpus.jsonl \
  --report output/report.json \
  --audit-dropped output/audit_dropped.jsonl
```

**What the cleaner does:**
- **Redaction**: Scrubs secrets (JWTs, API keys, proxy URIs, passwords), PII (phone, ID, email, bank card, verification codes), and custom dictionary terms.
- **Dirty-content removal**: Compresses spam repetitions, strips share links/URLs/courier numbers line-by-line while keeping normal text, and drops pasted logs, Markdown/AI dumps, and overlong forwards (splitting sessions at dropped turns to keep context intact).
- **Normalization**: Merges consecutive same-role turns for strict `user`/`assistant` alternation.
- **Filler downsampling**: Drops low-information micro-exchanges and deterministically downsamples filler-heavy turns (default keep rate: 8%).
- **Sliding windows & leakage-free splits**: Slices long sessions into 4–12 turn windows (2-turn overlap) and splits `train.jsonl` / `valid.jsonl` by original session ID.

**Input formats**: Auto-detects OpenAI `messages` (JSON/JSONL), ShareGPT `conversations`, and raw WeChat export JSON (`contact` + timestamped `messages`). Pass `.json` to `-o` for a JSON array or `.jsonl` for JSON Lines.

Run `python3 clean_corpus.py --help` for CLI overrides (`--min-rounds`, `--filler-keep-rate`, `--format sharegpt`, `--system-prompt`, etc.).

## 2. Try Local RAG Chat

Requires Python 3.11/3.12 with `sentence-transformers`, `openai`, and `numpy`:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python sentence-transformers openai numpy
```

### Build the local vector index

```bash
.venv/bin/python rag/build_index.py -i output/rag_corpus.jsonl
```

### Test retrieval (no API calls)

```bash
.venv/bin/python rag/chat_rag.py --search-only "写代码用什么模型比较好" --top-k 5
```

### Chat with DeepSeek (or any OpenAI-compatible API)

```bash
export DEEPSEEK_API_KEY="sk-..."
.venv/bin/python rag/chat_rag.py --debug
```

Use `--base-url` and `--model` for other OpenAI-compatible providers, or `--contact "<name>"` to scope retrieval to a specific contact.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Privacy

All cleaning and embedding run locally. `.gitignore` excludes `cyber_twin_corpus.jsonl`, `output/`, `config/sensitive_words.json`, `.venv/`, and `.env` by default—never commit personal chat logs or real redaction dictionaries.
