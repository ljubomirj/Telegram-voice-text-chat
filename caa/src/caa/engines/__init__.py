"""Engine selector for the preserved `v1` line and the active `v2` line.

This file exists mainly to keep the version split explicit. That split is a
feature, not accidental duplication: `v1` remains runnable as a baseline while
`v2` carries the locale-aware and structured-extraction changes.
"""

from __future__ import annotations

from pathlib import Path

from caa.config import Settings
from caa.engines.v1 import build_v1_orchestrator
from caa.engines.v2 import build_v2_orchestrator
from caa.engines.v2.orchestrator import OrchestratorV2
from caa.orchestrator import Orchestrator

EngineOrchestrator = Orchestrator | OrchestratorV2


def build_orchestrator(
    settings: Settings,
    project_root: Path | None = None,
) -> EngineOrchestrator:
    if settings.engine_version == "v2":
        return build_v2_orchestrator(settings, project_root)
    return build_v1_orchestrator(settings, project_root)
