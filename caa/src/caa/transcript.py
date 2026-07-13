"""CLI helper that reconstructs a readable chat transcript from the event log.

This tool is intentionally simple: it prints one user line and one bot line per
recorded turn. It does not try to rebuild higher-level workflow structure, so it
is best used for quick inspection and export prep rather than full analytics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-path", default="caa.events.jsonl")
    parser.add_argument("--chat-id", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    events = [
        row
        for row in load_events(Path(args.events_path))
        if str(row.get("chat_id")) == args.chat_id
    ]
    if args.json:
        print(json.dumps(events, indent=2))
        return

    print(f"Transcript for chat_id={args.chat_id}")
    for row in events:
        ts = row.get("ts_utc", "?")
        print(f"[{ts}] User: {row.get('raw_text', '')}")
        print(f"[{ts}] Bot:  {row.get('outcome_message', '')}")
        print()


if __name__ == "__main__":
    main()
