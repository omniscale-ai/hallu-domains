"""`src.api_check` — the API routes' key check and probe: its guards and its pinned statements. Offline."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from src import api_check

ROOT = Path(__file__).resolve().parents[1]
PINS = {h: ROOT / "results" / "subsets" / f"api_probe_ids_{h}.jsonl" for h in api_check.HALVES}
SELF_CONTAINED = ROOT / "data" / "final_matched_benchmark" / "final_matched_benchmark.jsonl"


def _ids(path: Path) -> list[str]:
    return [json.loads(line)["item_id"] for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_the_probe_projects_each_configuration_on_the_big_pilot(tmp_path, monkeypatch, capsys):
    """The probe's rough projection is on the big pilot's 970 statements, the set the paper reports
    (each source's cost per statement, times that source's count in the half; a source the probe did not see takes the
    half's mean), not on the full benchmark's 3,965."""
    import argparse
    import shutil
    from types import SimpleNamespace

    (tmp_path / "items").mkdir()
    for half in api_check.HALVES:
        name = f"items_final_bigpilot_{half}.jsonl"
        shutil.copyfile(ROOT / "items" / name, tmp_path / "items" / name)
    monkeypatch.setattr(api_check, "ROOT", tmp_path)
    monkeypatch.setattr(api_check.Probe, "spent", lambda self: 0.0)
    probe = api_check.Probe.__new__(api_check.Probe)                     # no cache, logs or pins: report() only
    probe.args = argparse.Namespace(usd_per_eur=1.1133, max_usd=1.0, model="gpt-6-luna")
    probe.spec = SimpleNamespace(model_id="gpt-6-luna")
    probe.slug, probe.stamp = "luna", "20261030T000000Z"
    probe.results = [
        {"step": "plain", "half": "scientific", "ok": True, "cost_by_source": {"climatecheck_test": 0.001}},
        {"step": "plain", "half": "general", "ok": True, "cost_by_source": {"triviaplus_general": 0.002}},
    ]
    assert probe.report() == 0
    out = capsys.readouterr().out
    assert "rough projection on the big pilot (both halves, 970 statements; from 6 statements" in out
    # to the cent (GPT-6 Luna's caps are $1-3), in euros at the fixed ECB reference rate
    assert "  plain             ~$1.46  (~€1.31)" in out, out
    assert api_check.USD_PER_EUR_DEFAULT == 1.1133
    report = json.loads((tmp_path / "results" / "api_check" / "api_check_luna_20261030T000000Z.json")
                        .read_text(encoding="utf-8"))
    assert report["projection_usd"] == {"plain": round(479 * 0.001 + 491 * 0.002, 2)}


def test_the_probe_never_bills_without_both_opt_ins(capsys):
    assert api_check._main(["probe", "--model", "gpt-6-luna"]) == 2
    assert api_check._main(["probe", "--model", "gpt-6-luna", "--allow-paid"]) == 2
    assert "--max-usd" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["nemotron", "claude-sonnet-5-5-cc", "mimo-v2-6-pro"])
def test_only_direct_api_models_are_checked(model):
    with pytest.raises(SystemExit, match="direct API routes"):
        api_check._main(["keys", "--model", model])


def test_the_openai_key_check_sends_the_org_and_project_from_dotenv_as_the_runs_do(tmp_path, monkeypatch, capsys):
    """The runs read OPENAI_ORG_ID / OPENAI_PROJECT_ID from the environment, then from .env; the key check must
    too, or it checks the model for another organisation or project than the one the runs bill."""
    import requests

    monkeypatch.chdir(tmp_path)
    for var in ("OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test-0123456789abcdefghij\nOPENAI_ORG_ID=org-dotenv\n"
                                   "OPENAI_PROJECT_ID=proj-dotenv\n", encoding="utf-8")
    seen = {}

    class Answer:
        status_code, text = 200, ""

        @staticmethod
        def json():
            return {"id": "gpt-6-luna"}

    def fake_get(url, headers=None, timeout=None):
        seen.update(url=url, headers=headers)
        return Answer()

    monkeypatch.setattr(requests, "get", fake_get)
    assert api_check.check_keys("gpt-6-luna") == 0
    assert seen["headers"]["OpenAI-Organization"] == "org-dotenv"
    assert seen["headers"]["OpenAI-Project"] == "proj-dotenv"
    assert "PASS  OpenAI key" in (out := capsys.readouterr().out) and "(from .env) accepted" in out


def test_the_anthropic_key_check_says_where_the_key_came_from_and_flags_a_base_url(tmp_path, monkeypatch, capsys):
    """A key exported in the shell wins over .env, and ANTHROPIC_BASE_URL sends every request elsewhere: a machine
    set up for other tools may have either, so the check says so."""
    import anthropic

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.models = self

        def retrieve(self, model_id):
            return type("Info", (), {"id": model_id, "max_input_tokens": None, "max_tokens": None})()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0123456789abcdefghij")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    assert api_check.check_keys("claude-sonnet-5-5-api") == 0
    out = capsys.readouterr().out
    assert "(from the environment) accepted" in out
    assert "NOTE  ANTHROPIC_BASE_URL is set (https://gateway.example)" in out
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    assert api_check.check_keys("claude-sonnet-5-5-api") == 0 and "BASE_URL" not in capsys.readouterr().out


def test_every_grid_configuration_is_probed():
    assert set(api_check.ALL_STEPS) == {"plain", "wrapper", "wrapper_claimfix", "rationale", "critic",
                                        "summary_graph", "briefs"}
    conditions = {name: cond for name, cond, _, _ in api_check.RUN_STEPS}
    # the final benchmark runs the lenient + list prompts; the wrapper keeps RefChecker's own
    assert conditions == {"plain": "AN", "wrapper": "RC", "wrapper_claimfix": "RC", "rationale": "ARN",
                          "critic": "ACN"}


@pytest.mark.parametrize("half", api_check.HALVES)
def test_the_pins_are_verbatim_pilot_and_benchmark_statements(half):
    pins = _ids(PINS[half])
    pilot = set(_ids(ROOT / "items" / f"items_final_pilot_{half}.jsonl"))
    full = set(_ids(ROOT / "items" / f"items_bandmatched_four_{half}.jsonl"))
    assert pins and set(pins) <= pilot and set(pins) <= full
    digest, name = PINS[half].with_suffix(".sha256").read_text(encoding="utf-8").split()
    assert name == PINS[half].name and digest == hashlib.sha256(PINS[half].read_bytes()).hexdigest()


def test_the_scientific_pins_cover_every_source():
    rows = [json.loads(line) for line in PINS["scientific"].read_text(encoding="utf-8").splitlines() if line]
    assert {r["arm_source"] for r in rows} == {"cap_english", "climatecheck_test", "msumbench_medical", "covidqa"}
    general = [json.loads(line) for line in PINS["general"].read_text(encoding="utf-8").splitlines() if line]
    assert len(general) == 2 and {r["benchmark"] for r in general} == {"triviaplus"}


@pytest.mark.skipif(not SELF_CONTAINED.exists(), reason="the self-contained benchmark file is not on this machine")
def test_the_cap_pin_carries_pictures_and_the_trivia_pair_shares_a_document():
    texts = {}
    with open(SELF_CONTAINED, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            texts[row["item_id"]] = row["evidence"]
    cap = next(i for i in _ids(PINS["scientific"]) if i.startswith("cap:"))
    assert re.search(r"!\[[^\]]*\]\([^)]+\)", texts[cap])
    first, second = _ids(PINS["general"])
    assert texts[first] == texts[second]


# ── a Mac: the paid checks keep an idle Mac awake, as the run scripts do ───────────────────────────────────────────
@pytest.mark.skipif(os.name == "nt", reason="the stand-in caffeinate is a POSIX shell script")
def test_keep_mac_awake_holds_caffeinate_for_this_process_where_it_exists(tmp_path, monkeypatch):
    """macOS's `caffeinate -is -w <pid>` keeps an idle Mac (-i) and a Mac on its charger (-s) from sleeping until
    that process ends. The stand-in records what it was asked to do."""
    from src.artifacts import keep_mac_awake

    record = tmp_path / "args.txt"
    fake = tmp_path / "caffeinate"
    fake.write_text(f'#!/bin/sh\necho "$@" > "{record}"\n', encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    proc = keep_mac_awake()
    assert proc is not None and proc.wait(timeout=30) == 0
    assert record.read_text(encoding="utf-8").split() == ["-is", "-w", str(os.getpid())]


def test_keep_mac_awake_does_nothing_where_there_is_no_caffeinate(tmp_path, monkeypatch):
    from src.artifacts import keep_mac_awake

    monkeypatch.setenv("PATH", str(tmp_path))           # an empty folder: no caffeinate, as on Linux and Windows
    assert keep_mac_awake() is None


def test_both_paid_probes_keep_the_mac_awake_once_their_checks_pass(monkeypatch):
    """The two paid probes (`src.api_check probe`, `src.probe_thinking`) are plain Python commands, not run
    scripts: without this, an idle Mac could fall asleep during a paid probe and break the calls under way."""
    import src.probe_thinking as probe_thinking
    import src.run as run_module

    calls: list[str] = []
    monkeypatch.setattr(api_check, "keep_mac_awake", lambda: calls.append("src.api_check"))
    monkeypatch.setattr(probe_thinking, "keep_mac_awake", lambda: calls.append("src.probe_thinking"))

    class NoProbe:                                       # nothing is called and nothing is written
        def __init__(self, args):
            pass

        def run(self) -> int:
            return 0

    monkeypatch.setattr(api_check, "Probe", NoProbe)
    assert api_check._main(["probe", "--model", "gpt-6-luna"]) == 2              # refused: nothing kept awake
    assert api_check._main(["probe", "--model", "gpt-6-luna", "--allow-paid", "--max-usd", "1"]) == 0
    monkeypatch.setattr(run_module, "check_api_key", lambda spec: None)
    assert probe_thinking._main(["--model", "gpt-6-luna"]) == 1                    # refused (paid, no --allow-paid)
    assert probe_thinking._main(["--model", "gpt-6-luna", "--allow-paid"]) == 1    # refused (no cap)
    assert calls == ["src.api_check"]                                              # neither refusal kept it awake

    def stop(*args, **kwargs):
        raise RuntimeError("stopped before any statement is read")

    monkeypatch.setattr(probe_thinking, "_probe_items", stop)
    with pytest.raises(RuntimeError, match="stopped before"):
        probe_thinking._main(["--model", "gpt-6-luna", "--allow-paid", "--max-usd", "0.5"])
    assert calls == ["src.api_check", "src.probe_thinking"]
