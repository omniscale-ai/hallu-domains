"""scripts/run_final_four_api_continue_claimfix.sh — finishing the CLI claim-fix run through the API. Offline
(DRY_RUN and refusals only; no call is ever made)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_final_four_api_continue_claimfix.sh"
CLI_SCI = ROOT / "results/predictions/predictions_20261015T040127Z_condRC_effort_high.jsonl"
CLI_GEN = ROOT / "results/predictions/predictions_20261015T044639Z_condRC_effort_high.jsonl"
PIN = ROOT / "results/subsets/claimfix_api_continuation_ids_general.jsonl"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None or not (CLI_SCI.exists() and CLI_GEN.exists()),
                                reason="needs bash and the CLI run's two answer files")


def _run(**env: str) -> subprocess.CompletedProcess:
    return subprocess.run([BASH, str(SCRIPT)], cwd=ROOT, env={**os.environ, "MODEL": "", **env},
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


def _ids(path: Path) -> set[str]:
    return {json.loads(line)["item_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def test_nothing_refuses_it_on_the_full_benchmark_and_its_first_own_check_is_the_cap():
    """Sonnet 5.5 on the API runs on the full benchmark, so this continuation is not refused there: without a cap it
    stops at its own first check, before anything is read or called."""
    out = _run(CAP_USD="")
    assert out.returncode == 2, out.stdout + out.stderr
    assert "not run on the full benchmark" not in out.stdout
    assert out.stdout.startswith("NOT STARTING: set CAP_USD"), out.stdout
    assert "src.run" not in out.stdout


def _published_in_part(predictions: Path) -> bool:
    """Whether this copy of the repository holds only part of a run's rows (its manifest says so)."""
    from src.final_benchmark import PUBLISHED_ROWS_FIELD

    manifest = ROOT / "manifest" / f"{predictions.stem.removeprefix('predictions_')}.json"
    return manifest.is_file() and PUBLISHED_ROWS_FIELD in json.loads(manifest.read_text(encoding="utf-8"))


@pytest.mark.skipif(_published_in_part(CLI_GEN), reason="this copy holds only part of the CLI run's rows")
def test_its_pin_is_still_the_statements_the_cli_left():
    """The committed pin of the API part (written when the continuation could run) stays what it says: the general
    statements the paused CLI run left, the CLI's and the pin's together the general half, once each."""
    general = _ids(ROOT / "items" / "items_bandmatched_four_general.jsonl")
    pinned, answered = _ids(PIN), _ids(CLI_GEN)
    assert not pinned & answered and pinned | answered == general and len(pinned) == 1830 and len(answered) == 179
