from __future__ import annotations

from pathlib import Path

import pytest

from caa.replay import (
    build_engine,
    load_replay_fixture,
    replay_scenario,
    sanitize_text,
    scenario_from_events,
)

FIXTURE_PATHS = {
    "en": Path(__file__).resolve().parents[1] / "data" / "replays" / "engine_replays_en.json",
    "fr": Path(__file__).resolve().parents[1] / "data" / "replays" / "engine_replays_fr.json",
    "wo": Path(__file__).resolve().parents[1] / "data" / "replays" / "engine_replays_wo.json",
}

EXPORTED_FIXTURE_PATHS = {
    "en": Path(__file__).resolve().parents[1] / "data" / "replays" / "exported_replays_en.json",
    "fr": Path(__file__).resolve().parents[1] / "data" / "replays" / "exported_replays_fr.json",
    "wo": Path(__file__).resolve().parents[1] / "data" / "replays" / "exported_replays_wo.json",
}


def _fixture(locale: str) -> dict:
    return load_replay_fixture(FIXTURE_PATHS[locale])


def _exported_fixture(locale: str) -> dict:
    return load_replay_fixture(EXPORTED_FIXTURE_PATHS[locale])


@pytest.mark.parametrize(
    ("engine_version", "locale", "expectation_key", "fixture_locale"),
    [
        ("v1", "en", "v1", "en"),
        ("v2", "en", "v2_en", "en"),
        ("v2", "fr", "v2_fr", "fr"),
        ("v2", "wo", "v2_wo", "wo"),
    ],
)
def test_replay_fixture_scenarios(
    tmp_path: Path,
    engine_version: str,
    locale: str,
    expectation_key: str,
    fixture_locale: str,
) -> None:
    fixture = _fixture(fixture_locale)
    orchestrator = build_engine(
        Path(__file__).resolve().parents[1],
        engine_version=engine_version,
        locale=locale,
        sqlite_path=tmp_path / f"replay-{engine_version}-{locale}.sqlite3",
    )
    for scenario in fixture["scenarios"]:
        responses = replay_scenario(
            orchestrator,
            scenario,
            chat_id=f"pytest-{expectation_key}-{scenario['id']}",
        )
        expectation = scenario["expectations"][expectation_key]
        assert [response.status.value for response in responses] == expectation["statuses"]
        if "response_keys" in expectation:
            assert [response.response_key for response in responses] == expectation["response_keys"]
        if "message_contains" in expectation:
            for response, required_chunks in zip(
                responses,
                expectation["message_contains"],
                strict=True,
            ):
                for chunk in required_chunks:
                    assert chunk in response.message


@pytest.mark.parametrize(
    ("locale", "expectation_key"),
    [
        ("en", "v2_en"),
        ("fr", "v2_fr"),
        ("wo", "v2_wo"),
    ],
)
def test_exported_replay_fixture_scenarios(
    tmp_path: Path,
    locale: str,
    expectation_key: str,
) -> None:
    fixture = _exported_fixture(locale)
    orchestrator = build_engine(
        Path(__file__).resolve().parents[1],
        engine_version="v2",
        locale=locale,
        sqlite_path=tmp_path / f"exported-replay-v2-{locale}.sqlite3",
    )
    for scenario in fixture["scenarios"]:
        responses = replay_scenario(
            orchestrator,
            scenario,
            chat_id=f"pytest-exported-{expectation_key}-{scenario['id']}",
        )
        expectation = scenario["expectations"][expectation_key]
        assert [response.status.value for response in responses] == expectation["statuses"]
        assert [response.response_key for response in responses] == expectation["response_keys"]


def test_scenario_from_events_exports_replay_shape(tmp_path: Path) -> None:
    events = [
        {
            "chat_id": "chat-1",
            "raw_text": "I forgot my pin",
        },
        {
            "chat_id": "chat-1",
            "raw_text": "CUST1001",
        },
    ]
    fixture = _fixture("en")
    scenario = fixture["scenarios"][0]
    orchestrator = build_engine(
        Path(__file__).resolve().parents[1],
        engine_version="v2",
        locale="en",
        sqlite_path=tmp_path / "replay-export-shape.sqlite3",
    )
    responses = replay_scenario(orchestrator, scenario, chat_id="replay-export-shape")
    exported = scenario_from_events(
        events=events,
        scenario_id="exported_chat_1",
        source="events_export:chat-1",
        replay_engine_key="v2_en",
        responses=responses,
    )
    assert exported["id"] == "exported_chat_1"
    assert exported["expectations"]["v2_en"]["statuses"] == ["in_progress", "completed"]
    assert exported["turns"][0]["text"] == "I forgot my pin"


def test_sanitize_text_redacts_email_and_long_number() -> None:
    text = "Reach me at a@example.com and 1234567890 please"
    assert sanitize_text(text) == "Reach me at <EMAIL> and <NUMBER> please"
