# Telegram Voice & Text Chat — Automated Customer Support Prototype

A multilingual automated customer support bot for Telegram, built with a
deterministic workflow engine and LLM-based intent/slot extraction. Supports
English, French, and Wolof.

## Overview

This prototype implements a customer support assistant that handles four common
intents:

- **PIN recovery** — help a customer reset a forgotten PIN
- **Refunds** — check eligibility and submit a refund request
- **Savings vault unlock** — unlock a locked savings balance
- **General inquiries** — answer FAQ-style questions

The bot accepts text messages and Telegram voice notes (transcribed via
AssemblyAI) and responds in the user's language.

### Why this design

The core design choice is to keep the LLM narrow. The LLM is used for:

- intent classification
- slot extraction (customer ID, transaction ID, vault ID)
- grounded response wording

It is **not** used for:

- authorizing refunds
- deciding whether PIN recovery is allowed
- deciding whether a vault can be unlocked

Those decisions stay in deterministic Python code.

## Architecture

The system has two engine versions preserved side by side:

- **v1** — English-only baseline (kept for comparison)
- **v2** — locale-aware engine with English, French, and Wolof support

Both use:

- Telegram as the user interface
- **OpenCode Go** (`mimo-v2.5`) for LLM-based intent and field extraction
- a Python workflow engine for policy and decision logic
- a mock backend with fixture data
- SQLite and JSONL event logging for session tracking and replayable evaluation

### LLM provider compatibility

The model and OpenAI-compatible endpoint are configured independently:

```bash
CAA_LLM_MODEL=mimo-v2.5
CAA_LLM_BASE_URL=https://opencode.ai/zen/go/v1
```

For OpenCode Go, the extractor requests JSON-object output and includes the
complete state-specific field contract in the prompt. Model responses are
strictly validated: missing required fields, unexpected fields, or inconsistent
decision/intent combinations are rejected. Provider and validation failures are
logged with the model, dialogue state, and response format before the extractor
uses its deterministic fallback.

## Quick Start

```bash
# From the repo root
cd caa

# Sync dependencies
uv sync

# Create your .env file
cp .env.example .env
# Fill in TELEGRAM_BOT_TOKEN, CAA_LLM_API_KEY, and ASSEMBLYAI_API_KEY

# Run the REPL (no Telegram needed)
./scripts/caa.sh repl

# Validate the bot token with Telegram
./scripts/caa.sh check-telegram

# Or start the Telegram bot
./scripts/caa.sh telegram
```

### Locale selection

```bash
CAA_ENGINE_VERSION=v2 CAA_DEFAULT_LOCALE=en ./scripts/caa.sh repl
CAA_ENGINE_VERSION=v2 CAA_DEFAULT_LOCALE=fr ./scripts/caa.sh repl
CAA_ENGINE_VERSION=v2 CAA_DEFAULT_LOCALE=wo ./scripts/caa.sh repl
```

### Voice notes

The bot accepts Telegram voice notes, transcribes them via AssemblyAI, echoes
the transcript into the chat, and feeds the text through the normal support
workflow.

## Project structure

```text
README.md
scripts/
  caa.sh                  # single entrypoint for all operations
caa/
  pyproject.toml
  .env.example
  src/caa/                # Python package
  data/                    # locale catalogs, replay fixtures, mock data
  tests/                   # pytest suite
```

## Testing

```bash
./scripts/caa.sh test
```

The test suite exercises deterministic workflow logic without live LLM or
Telegram calls (uses `CAA_DISABLE_LLM=1`). Tests cover all four intents
across all three locales and include replay-based regression.

## Language support

The locale catalogs live in:

- [en.json](caa/data/locales/en.json)
- [fr.json](caa/data/locales/fr.json)
- [wo.json](caa/data/locales/wo.json)

Each catalog contains messages, prompts, signal phrases, and examples. Adding a
new locale requires a new JSON file following the same schema.

## Quality checks

```bash
./scripts/caa.sh check
```

Runs `ruff` linting, `mypy` type checking, `pytest`, and syntax validation.

## Data collection

The prototype collects replayable event data from day one:

- SQLite session state per chat
- Append-only JSONL event logs

Transcript inspection helpers:

```bash
./scripts/caa.sh transcript CHAT_ID
./scripts/caa.sh transcript-json CHAT_ID
./scripts/caa.sh reset-chat CHAT_ID
```

## Replay framework

Saved replay fixtures support cross-engine comparison:

```bash
./scripts/caa.sh replay v1 en
./scripts/caa.sh replay v2 en
./scripts/caa.sh replay v2 fr
./scripts/caa.sh replay v2 wo
```

Replay fixtures live in `caa/data/replays/` and are versioned alongside the
code.
