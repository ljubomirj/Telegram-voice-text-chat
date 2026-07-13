#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_DIR="${ROOT_DIR}/caa"

usage() {
  cat <<'EOF'
Usage:
  scripts/caa.sh sync
  scripts/caa.sh check
  scripts/caa.sh test
  scripts/caa.sh repl
  scripts/caa.sh telegram
  scripts/caa.sh check-telegram
  scripts/caa.sh credits
  scripts/caa.sh transcript CHAT_ID
  scripts/caa.sh transcript-json CHAT_ID
  scripts/caa.sh reset-chat CHAT_ID
  scripts/caa.sh replay ENGINE_VERSION [LOCALE] [SCENARIO_ID]
  scripts/caa.sh replay-export ENGINE_VERSION LOCALE CHAT_ID SCENARIO_ID [OUTPUT_PATH] [EXTRA_EXPORT_ARGS...]
  scripts/caa.sh help

Commands:
  sync            Sync the caa project environment
  check           Run lint, type check, tests, and syntax compilation
  test            Run the caa test suite
  repl            Run the local REPL mode using .env if present
  telegram        Run the Telegram bot using .env
  check-telegram  Validate the Telegram bot token with getMe
  credits         Show OpenRouter credit and key-limit information
  transcript      Print a readable transcript for a chat_id
  transcript-json Print transcript events as JSON for a chat_id
  reset-chat      Delete backend session state for a chat_id
  replay          Replay saved scenarios against v1 or v2
  replay-export   Export one chat transcript from events.jsonl into replay fixture format
  help            Show this help
EOF
}

run_uv() {
  uv --directory "${PROJECT_DIR}" "$@"
}

load_local_env() {
  if [[ -f "${PROJECT_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_DIR}/.env"
    set +a
  fi
}

ensure_engine_defaults() {
  local engine_override="${CAA_ENGINE_VERSION-}"
  local locale_override="${CAA_DEFAULT_LOCALE-}"
  load_local_env
  export CAA_ENGINE_VERSION="${engine_override:-v2}"
  export CAA_DEFAULT_LOCALE="${locale_override:-en}"
}

print_runtime_banner() {
  printf 'caa runtime: engine=%s locale=%s\n' \
    "${CAA_ENGINE_VERSION}" "${CAA_DEFAULT_LOCALE}"
}

run_with_project_env() {
  run_uv run "$@"
}

cmd="${1:-help}"

case "${cmd}" in
  sync)
    run_uv sync
    ;;
  check)
    run_uv run ruff check src tests
    run_uv run mypy
    run_uv run pytest -q
    mapfile -t py_files < <(
      cd "${PROJECT_DIR}" && find src tests -name '*.py' -print
    )
    if [[ "${#py_files[@]}" -eq 0 ]]; then
      echo "No Python files found under src/ or tests/" >&2
      exit 1
    fi
    run_uv run python -m py_compile "${py_files[@]}"
    ;;
  test)
    run_uv run pytest -q
    ;;
  repl)
    shift || true
    ensure_engine_defaults
    print_runtime_banner
    run_with_project_env python src/caa/app.py --mode repl "$@"
    ;;
  telegram)
    shift || true
    ensure_engine_defaults
    print_runtime_banner
    run_with_project_env python src/caa/app.py --mode telegram "$@"
    ;;
  check-telegram)
    load_local_env
    if [[ -z "${TELEGRAM_BOT_TOKEN:-}" ]]; then
      echo "TELEGRAM_BOT_TOKEN is not set in caa/.env" >&2
      exit 1
    fi
    curl -fsS "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/getMe"
    ;;
  credits)
    load_local_env
    if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
      echo "OPENROUTER_API_KEY is not set in caa/.env" >&2
      exit 1
    fi
    python3 - <<'PY'
import json
import os
import sys
from urllib.request import Request, urlopen

api_key = os.environ.get("OPENROUTER_API_KEY")
headers = {"Authorization": f"Bearer {api_key}"}

def fetch(url: str):
    req = Request(url, headers=headers)
    with urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

credits = fetch("https://openrouter.ai/api/v1/credits")
key_info = fetch("https://openrouter.ai/api/v1/key")

total_credits = float(credits.get("data", {}).get("total_credits", 0.0))
total_usage = float(credits.get("data", {}).get("total_usage", 0.0))
remaining = total_credits - total_usage

summary = {
    "credits": {
        "total_credits": total_credits,
        "total_usage": total_usage,
        "remaining": remaining,
    },
    "key": key_info.get("data", key_info),
}
print(json.dumps(summary, indent=2))
PY
    ;;
  transcript)
    chat_id="${2:-}"
    if [[ -z "${chat_id}" ]]; then
      echo "Usage: scripts/caa.sh transcript CHAT_ID" >&2
      exit 1
    fi
    load_local_env
    run_with_project_env python src/caa/transcript.py --chat-id "${chat_id}"
    ;;
  transcript-json)
    chat_id="${2:-}"
    if [[ -z "${chat_id}" ]]; then
      echo "Usage: scripts/caa.sh transcript-json CHAT_ID" >&2
      exit 1
    fi
    load_local_env
    run_with_project_env python src/caa/transcript.py --chat-id "${chat_id}" --json
    ;;
  reset-chat)
    chat_id="${2:-}"
    if [[ -z "${chat_id}" ]]; then
      echo "Usage: scripts/caa.sh reset-chat CHAT_ID" >&2
      exit 1
    fi
    load_local_env
    run_with_project_env python src/caa/reset_session.py --chat-id "${chat_id}"
    ;;
  replay)
    engine_version="${2:-}"
    locale="${3:-en}"
    scenario_id="${4:-}"
    if [[ -z "${engine_version}" ]]; then
      echo "Usage: scripts/caa.sh replay ENGINE_VERSION [LOCALE] [SCENARIO_ID]" >&2
      exit 1
    fi
    if [[ -n "${scenario_id}" ]]; then
      load_local_env
      run_with_project_env python src/caa/replay.py --engine-version "${engine_version}" --locale "${locale}" --scenario-id "${scenario_id}"
    else
      load_local_env
      run_with_project_env python src/caa/replay.py --engine-version "${engine_version}" --locale "${locale}"
    fi
    ;;
  replay-export)
    engine_version="${2:-}"
    locale="${3:-}"
    chat_id="${4:-}"
    scenario_id="${5:-}"
    output_path="${6:-}"
    shift_count=5
    if [[ -z "${engine_version}" || -z "${locale}" || -z "${chat_id}" || -z "${scenario_id}" ]]; then
      echo "Usage: scripts/caa.sh replay-export ENGINE_VERSION LOCALE CHAT_ID SCENARIO_ID [OUTPUT_PATH] [EXTRA_EXPORT_ARGS...]" >&2
      exit 1
    fi
    cmd=(python src/caa/replay.py --engine-version "${engine_version}" --locale "${locale}" --events-path caa.events.jsonl --chat-id "${chat_id}" --scenario-id "${scenario_id}")
    if [[ -n "${output_path}" ]]; then
      cmd+=(--output-path "${output_path}")
      shift_count=6
    fi
    shift "${shift_count}" || true
    if [[ "$#" -gt 0 ]]; then
      cmd+=("$@")
    fi
    load_local_env
    run_with_project_env "${cmd[@]}"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: ${cmd}" >&2
    usage >&2
    exit 1
    ;;
esac
