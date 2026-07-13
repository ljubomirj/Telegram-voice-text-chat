"""Deletes one chat's saved session state from SQLite.

This intentionally resets backend memory only. It does not remove the JSONL
event log, because those transcripts are still useful for replay, debugging, and
evaluation even when a chat is restarted from a clean workflow state.
"""

from __future__ import annotations

import argparse

from caa.config import load_settings
from caa.storage.db import SessionStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat-id", required=True)
    args = parser.parse_args()

    settings = load_settings()
    store = SessionStore(settings.sqlite_path)
    deleted = store.delete(args.chat_id)
    print(f"Deleted {deleted} session row(s) for chat_id={args.chat_id}")


if __name__ == "__main__":
    main()
