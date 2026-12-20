"""The Claude Code CLI's summary-graph runner (src/summary_graph_runners/run_summary_graph_claude_mirror.py), which
runs + Summary Graph + Document on the CLI.

Pinned: the runner's --text-from extension (the texts from the final benchmark's self-contained file, the pictures
from beside it, nothing hydrated), and the hydrate path it keeps unchanged without the flag; and that the runner and
its report import no module of the repository outside src/. Offline: the subscription gate and the client are
stand-ins, and the stand-in client stops the run at its first call, so nothing reaches the Claude Code CLI.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from src.summary_graph_runners import run_summary_graph_claude_mirror as runner  # noqa: E402

from src import final_benchmark as FB  # noqa: E402
from src import media  # noqa: E402
from src.client import FatalAPIError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BIG_SCI = "items/items_final_bigpilot_scientific.jsonl"
DATA_FILE = "data/final_matched_benchmark/final_matched_benchmark.jsonl"
# the runner, its report, and every module of the package they import (directly or through each other)
COMMITTED_SCRATCHPAD = {"run_summary_graph_claude_mirror", "summary_graph_nemotron_report", "probe_summary_graph",
                        "probe_summary_graph_v2", "run_summary_graph_50", "run_summary_graph_nemotron"}


class _Stats:
    calls = cached = retries = 0


class _StopAtFirstCall:
    """A CLI client stand-in: records the first request's id, then stops the leg (a FatalAPIError), so a test sees
    everything the runner does before a call and no call is ever made."""

    min_interval_s = 0.0
    item_time_limit_s = None

    def __init__(self, spec: Any) -> None:
        self.spec, self.stats, self.calls = spec, _Stats(), []

    def build_argv(self, **kwargs: Any) -> list[str]:  # pragma: no cover - a call is never built
        raise AssertionError("no claude argv may be built here")

    def call(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["item_id"])
        raise FatalAPIError("the stand-in client: no call leaves this test")

    def evict(self, **kwargs: Any) -> None:  # pragma: no cover
        raise AssertionError("nothing to evict")


@pytest.fixture
def world(monkeypatch, tmp_path):
    from src import client_claude_cli as cli

    rows = [json.loads(line) for line in (ROOT / BIG_SCI).read_text(encoding="utf-8").splitlines() if line.strip()]
    picked = rows[:2]
    ids = tmp_path / "probe_ids.txt"
    ids.write_text("".join(r["item_id"] + "\n" for r in picked), encoding="utf-8")
    monkeypatch.setattr(cli, "resolve_claude_binary", lambda: "claude")
    monkeypatch.setattr(cli, "claude_auth_status", lambda binary: {
        "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "email": "someone@example.org",
        "subscriptionType": "max", "orgName": "Example"})
    monkeypatch.setattr(cli, "assert_usable_subscription", lambda auth: [])
    built: list[_StopAtFirstCall] = []

    def client_for(spec: Any, **kwargs: Any) -> _StopAtFirstCall:
        built.append(_StopAtFirstCall(spec))
        return built[-1]

    monkeypatch.setattr(runner, "_client_for", client_for)
    roots: list[Path] = []
    monkeypatch.setattr(media, "set_image_root", roots.append)
    texts = {r["item_id"]: {**r, "evidence": f"The document of {r['item_id']}.", "candidate": "A statement.",
                            "query": None} for r in picked}
    return {"tmp": tmp_path, "ids": ids, "picked": picked, "built": built, "roots": roots, "texts": texts}


def _data_file(w: dict[str, Any]) -> str:
    """The self-contained benchmark file to pass as --text-from: the real one where this copy has it, otherwise a
    stand-in in the test's folder (the tests replace the reader, so only the path matters)."""
    if (ROOT / DATA_FILE).is_file():
        return DATA_FILE
    stub = w["tmp"] / "final_matched_benchmark.jsonl"
    stub.write_text("{}\n", encoding="utf-8")
    return str(stub)


def _argv(w: dict[str, Any], *extra: str, items: str = BIG_SCI) -> list[str]:
    return ["--items", items, "--tag", "run9", "--cache-dir", str(w["tmp"] / "cache_run9_sgcli_test"),
            "--model", "claude-sonnet-5-5-cc", "--gen-sub", "effort_medium", "--judge-sub", "effort_high",
            "--judges", "SGD", "--probe-ids", str(w["ids"]), *extra]


def test_text_from_reads_the_self_contained_file_and_hydrates_nothing(world, monkeypatch, capsys):
    w = world
    asked: dict[str, Any] = {}

    def texts_from_file(path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        asked["path"], asked["ids"] = Path(path), [i["item_id"] for i in items]
        return [w["texts"][i["item_id"]] for i in items]

    monkeypatch.setattr(FB, "texts_from_file", texts_from_file)
    monkeypatch.setattr(runner, "hydrate", lambda rows: pytest.fail("hydrated although --text-from was given"))
    monkeypatch.setattr(FB, "check_runner_texts", lambda *a, **k: pytest.fail("checked a hydration that never ran"))
    data = _data_file(w)
    assert runner.main(_argv(w, "--text-from", data)) == 1        # the stand-in's stop, after the texts
    out = capsys.readouterr().out
    assert asked == {"path": ROOT / data, "ids": [r["item_id"] for r in w["picked"]]}
    assert w["roots"] == [(ROOT / data).parent]                    # the pictures: from beside the file
    assert f"read 2 texts from {data}, checked against the committed text digests" in out
    assert w["built"][0].calls == [w["picked"][0]["item_id"] + "#sg2:extract"]   # reached the first call, then stopped
    assert f"--text-from {data}" in out.split("Resume with the SAME line:")[1]


def test_without_text_from_it_hydrates_and_checks_exactly_as_before(world, monkeypatch, capsys):
    w = world
    checked: dict[str, Any] = {}
    monkeypatch.setattr(runner, "hydrate", lambda rows: [w["texts"][r["item_id"]] for r in rows])

    def check(items_path: Path, hydrated: Any, spec: Any, **kwargs: Any) -> str:
        checked.update(path=Path(items_path), n=len(list(hydrated)), kwargs=kwargs)
        return "big pilot: 2 hydrated statement(s) match the committed text digests"

    monkeypatch.setattr(FB, "check_runner_texts", check)
    monkeypatch.setattr(FB, "texts_from_file", lambda *a: pytest.fail("read the file although no --text-from"))
    assert runner.main(_argv(w)) == 1
    out = capsys.readouterr().out
    # no image_root: the pictures come from CAP/markdown, as on a machine that holds the original datasets
    assert checked == {"path": ROOT / BIG_SCI, "n": 2, "kwargs": {}}
    assert w["roots"] == []
    assert "big pilot: 2 hydrated statement(s) match the committed text digests" in out
    assert w["built"][0].calls == [w["picked"][0]["item_id"] + "#sg2:extract"]


def test_a_document_with_pictures_from_the_file_needs_a_model_that_reads_them(world, monkeypatch):
    w = world
    with_picture = {i: {**t, "evidence": f"A table: ![](images/{'ab' * 32}.jpg)"} for i, t in w["texts"].items()}
    monkeypatch.setattr(FB, "texts_from_file", lambda path, items: [with_picture[i["item_id"]] for i in items])
    needed: list[str] = []
    monkeypatch.setattr(media, "require_support", lambda spec: needed.append(spec.key))
    assert runner.main(_argv(w, "--text-from", _data_file(w))) == 1
    assert needed == ["claude-sonnet-5-5-cc"]


@pytest.mark.parametrize("case,match", [
    ("not_final", "--text-from reads the final matched benchmark's self-contained file"),
    ("no_file", "is not a file"),
])
def test_text_from_is_refused_before_the_gate_and_before_any_client(world, monkeypatch, case, match):
    w = world
    monkeypatch.setattr(FB, "texts_from_file", lambda *a: pytest.fail("read texts on a refused line"))
    from src import client_claude_cli as cli
    monkeypatch.setattr(cli, "claude_auth_status", lambda binary: pytest.fail("asked the CLI on a refused line"))
    if case == "not_final":
        one = w["tmp"] / "items_synthetic.jsonl"
        one.write_text(json.dumps(w["picked"][0]) + "\n", encoding="utf-8")
        argv = _argv(w, "--text-from", DATA_FILE, items=str(one))
    else:
        argv = _argv(w, "--text-from", str(w["tmp"] / "missing.jsonl"))
    with pytest.raises(SystemExit, match=match):
        runner.main(argv)
    assert w["built"] == []


PACKAGE = "src.summary_graph_runners"


def _package_imports(module: str) -> set[str]:
    """The package's modules that `module` imports; an import from a top-level folder of the repository other than
    src/ fails the test."""
    tree = ast.parse((ROOT / "src" / "summary_graph_runners" / f"{module}.py").read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else (
            [a.name for a in node.names] if isinstance(node, ast.Import) else [])
        assert not any(n.split(".")[0] != "src" and (ROOT / n.split(".")[0]).is_dir() for n in names if n), (
            module, names)
        if isinstance(node, ast.ImportFrom) and node.module == PACKAGE:
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(PACKAGE + "."):
            found.add(node.module.rsplit(".", 1)[1])
    return found


def test_the_runner_and_its_report_import_only_from_src():
    seen: set[str] = set()
    todo = ["run_summary_graph_claude_mirror", "summary_graph_nemotron_report"]
    while todo:
        module = todo.pop()
        if module not in seen:
            seen.add(module)
            todo.extend(_package_imports(module))
    assert seen == COMMITTED_SCRATCHPAD
