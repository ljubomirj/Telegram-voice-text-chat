# CAA Core — Automated Customer Support Engine

Locale-aware workflow engine with English, French, and Wolof support. Accepts
customer input as text or Telegram voice notes, produces text responses plus
mock backend actions.

## Engine versions

- **v1**: earlier English-only baseline, kept runnable for comparison
- **v2**: locale-aware engine with structured extraction and locale catalogs

Run with:

```bash
CAA_ENGINE_VERSION=v2 CAA_DEFAULT_LOCALE=en ./scripts/caa.sh repl
```

## Locale catalogs

- [en.json](data/locales/en.json)
- [fr.json](data/locales/fr.json)
- [wo.json](data/locales/wo.json)

Replay fixtures for cross-engine comparison:

- [engine_replays_en.json](data/replays/engine_replays_en.json)
- [engine_replays_fr.json](data/replays/engine_replays_fr.json)
- [engine_replays_wo.json](data/replays/engine_replays_wo.json)
- [exported_replays_en.json](data/replays/exported_replays_en.json)
- [exported_replays_fr.json](data/replays/exported_replays_fr.json)
- [exported_replays_wo.json](data/replays/exported_replays_wo.json)

## Setup

```bash
uv sync
```

Create a local `.env`:

```bash
cp .env.example .env
```

Fill in `TELEGRAM_BOT_TOKEN`, `CAA_LLM_API_KEY`, and `ASSEMBLYAI_API_KEY`.

## Running

### REPL mode (no Telegram)

```bash
./scripts/caa.sh repl
```

With locale selection:

```bash
CAA_ENGINE_VERSION=v2 CAA_DEFAULT_LOCALE=fr ./scripts/caa.sh repl
```

### Telegram mode

```bash
./scripts/caa.sh telegram
```

## Testing

```bash
./scripts/caa.sh test
```

## Quality

```bash
./scripts/caa.sh check
```

Runs `ruff`, `mypy`, `pytest`, and `py_compile`.
