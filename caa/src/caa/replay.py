"""Replay runner and transcript-to-fixture exporter.

The key non-obvious rule here is that replay and export must use a fresh SQLite
state per invocation; reusing a persistent replay DB polluted expectations with
stale sessions earlier. The exporter also works best on coherent turn slices,
not entire mixed chats, because real Telegram logs often contain multiple tasks
and manual debugging turns in one conversation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, cast

from caa.app import build_orchestrator
from caa.engines.v2.orchestrator import OrchestratorV2
from caa.orchestrator import Orchestrator
from caa.schemas import SupportResponse, UserMessage


def load_replay_fixture(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def build_engine(
    project_root: Path,
    *,
    engine_version: str,
    locale: str,
    sqlite_path: Path,
) -> Orchestrator | OrchestratorV2:
    os.environ["CAA_ENGINE_VERSION"] = engine_version
    os.environ["CAA_DEFAULT_LOCALE"] = locale
    os.environ["CAA_DISABLE_LLM"] = "1"
    os.environ["CAA_SQLITE_PATH"] = str(sqlite_path)
    return build_orchestrator(project_root)


def engine_key(engine_version: str, locale: str) -> str:
    if engine_version == "v2":
        return f"v2_{locale}"
    return "v1"


def fixture_path_for_locale(project_root: Path, locale: str) -> Path:
    return project_root / "data" / "replays" / f"engine_replays_{locale}.json"


def replay_scenario(
    orchestrator: Orchestrator | OrchestratorV2,
    scenario: dict[str, Any],
    *,
    chat_id: str,
) -> list[SupportResponse]:
    responses: list[SupportResponse] = []
    for turn in scenario["turns"]:
        if turn["role"] != "user":
            continue
        response = orchestrator.handle_message(
            UserMessage(user_id="replay-user", chat_id=chat_id, text=str(turn["text"]))
        )
        responses.append(response)
    return responses


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(cast(dict[str, Any], json.loads(line)))
    return rows


def sanitize_text(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w.-]+\.\w+", "<EMAIL>", text)
    text = re.sub(r"\b\d{7,}\b", "<NUMBER>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def scenario_from_events(
    *,
    events: list[dict[str, Any]],
    scenario_id: str,
    source: str,
    replay_engine_key: str,
    responses: list[SupportResponse],
) -> dict[str, Any]:
    user_turns = [
        {"role": "user", "text": sanitize_text(str(row.get("raw_text", "")))}
        for row in events
        if str(row.get("raw_text", "")).strip()
    ]
    expectation: dict[str, Any] = {
        "statuses": [response.status.value for response in responses],
    }
    response_keys = [response.response_key for response in responses]
    if all(key is not None for key in response_keys):
        expectation["response_keys"] = response_keys
    else:
        expectation["message_contains"] = [
            [sanitize_text(response.message)] for response in responses
        ]
    return {
        "id": scenario_id,
        "source": source,
        "turns": user_turns,
        "expectations": {
            replay_engine_key: expectation,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixture-path",
        default=None,
    )
    parser.add_argument("--engine-version", choices=["v1", "v2"], required=True)
    parser.add_argument("--locale", default="en")
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--events-path", default=None)
    parser.add_argument("--chat-id", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    replay_engine_key = engine_key(args.engine_version, args.locale)
    if args.events_path and args.chat_id:
        events = [
            row
            for row in load_events(Path(args.events_path))
            if str(row.get("chat_id")) == args.chat_id
        ]
        if not events:
            raise SystemExit(f"No events found for chat_id={args.chat_id}.")
        start_label: int | None = None
        end_label: int | None = None
        if args.start_index is not None or args.end_index is not None:
            start_label = args.start_index if args.start_index is not None else 0
            end_label = args.end_index if args.end_index is not None else len(events) - 1
            if start_label < 0 or end_label < start_label or end_label >= len(events):
                raise SystemExit(
                    f"Invalid event slice start_index={args.start_index} "
                    f"end_index={args.end_index} for {len(events)} events."
                )
            events = events[start_label : end_label + 1]
        scenario_id = args.scenario_id or f"exported_{args.chat_id}"
        events_path = Path(args.events_path)
        source_suffix = ""
        if args.start_index is not None or args.end_index is not None:
            assert start_label is not None
            assert end_label is not None
            source_suffix = f":{start_label}-{end_label}"
        replay_turns: dict[str, Any] = {
            "id": scenario_id,
            "source": f"events_export:{events_path.name}:{args.chat_id}{source_suffix}",
            "turns": [
                {
                    "role": "user",
                    "text": sanitize_text(str(row.get("raw_text", ""))),
                }
                for row in events
            ],
            "expectations": {},
        }
        with tempfile.TemporaryDirectory(prefix="caa-replay-export-") as tmpdir:
            sqlite_path = Path(tmpdir) / f"replay_{args.engine_version}_{args.locale}.sqlite3"
            orchestrator = build_engine(
                project_root,
                engine_version=args.engine_version,
                locale=args.locale,
                sqlite_path=sqlite_path,
            )
            responses = replay_scenario(
                orchestrator,
                replay_turns,
                chat_id=f"replay-{replay_engine_key}-{scenario_id}",
            )
        scenario = scenario_from_events(
            events=events,
            scenario_id=scenario_id,
            source=f"events_export:{events_path.name}:{args.chat_id}{source_suffix}",
            replay_engine_key=replay_engine_key,
            responses=responses,
        )
        dataset = {
            "dataset_name": f"caa_exported_replays_{args.locale}",
            "version": "1",
            "description": "Replay fixture exported from events.jsonl conversation history.",
            "scenarios": [scenario],
        }
        rendered = json.dumps(dataset, indent=2, ensure_ascii=False)
        if args.output_path:
            Path(args.output_path).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return

    fixture_path = (
        Path(args.fixture_path)
        if args.fixture_path
        else fixture_path_for_locale(project_root, args.locale)
    )
    if not fixture_path.is_absolute():
        fixture_path = project_root / fixture_path
    fixture = load_replay_fixture(fixture_path)
    scenarios = fixture["scenarios"]
    if args.scenario_id:
        scenarios = [s for s in scenarios if s["id"] == args.scenario_id]
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="caa-replay-") as tmpdir:
        sqlite_path = Path(tmpdir) / f"replay_{args.engine_version}_{args.locale}.sqlite3"
        orchestrator = build_engine(
            project_root,
            engine_version=args.engine_version,
            locale=args.locale,
            sqlite_path=sqlite_path,
        )
        for scenario in scenarios:
            responses = replay_scenario(
                orchestrator,
                scenario,
                chat_id=f"replay-{replay_engine_key}-{scenario['id']}",
            )
            expected = scenario["expectations"][replay_engine_key]
            rows.append(
                {
                    "scenario_id": scenario["id"],
                    "engine": replay_engine_key,
                    "observed_statuses": [response.status.value for response in responses],
                    "expected_statuses": expected["statuses"],
                    "observed_response_keys": [
                        response.response_key for response in responses
                    ],
                    "expected_response_keys": expected.get("response_keys"),
                }
            )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
