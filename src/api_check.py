"""Check the direct API routes on the machine that holds the keys, before the final-grid runs.

Two stages (the offline checks are the test suite and the drivers' dry runs):

    python -m src.api_check keys  --model claude-sonnet-5-5-api
        Free. The key is present and accepted, and the model id exists on the account.

    python -m src.api_check probe --model gpt-6-luna --allow-paid --max-usd 2 \
        [--text-from data/final_matched_benchmark/final_matched_benchmark.jsonl]
        Paid, capped. Every configuration of the final grid, through the same code paths the full runs
        use, on six pinned final-pilot statements (results/subsets/api_probe_ids_<half>.jsonl: a CAP
        paper with pictures, ClimateCheck, MSumBench and CovidQA; two TRIVIA+ statements sharing one
        document). Then the plain configuration again, which must be served entirely from the cache.
        Prints PASS / FAIL per configuration and half, the dollars spent, and a rough projection of
        each configuration's cost on the big pilot (970 statements: the set the paper reports and the
        only one the API models run on).

Everything the probe writes goes to fresh, dated names: a cache under caches/, a brief store and a
graph store with gitignored prefixes, logs under logs/api_check/, and a JSON report (ids, counts and
dollars only — never a source text) under results/api_check/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, keep_mac_awake
from src.models import MODELS, get_model
from src.paths import resolve_cache_dir

ROOT = Path(__file__).resolve().parents[1]
HALVES = ("scientific", "general")
VERDICTS = ("supported", "contradicted", "not_mentioned")
#: The configurations, in the grid's order. (name, condition, arm, extra src.run flags)
RUN_STEPS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("plain", "AN", "effort_high", ()),
    ("wrapper", "RC", "effort_high", ("--detector", "refchecker", "--claim-format", "triplet", "--joint")),
    ("wrapper_claimfix", "RC", "effort_high",
     ("--detector", "refchecker", "--claim-format", "triplet", "--joint", "--claim-context")),
    ("rationale", "ARN", "effort_xhigh", ()),
    ("critic", "ACN", "effort_xhigh", ()),
)
ALL_STEPS = ("plain", "wrapper", "wrapper_claimfix", "rationale", "critic", "summary_graph", "briefs")
SLUGS = {"claude-sonnet-5-5-api": "sonnet55api", "claude-opus-5-5-api": "opus55api", "gpt-6-luna": "luna"}
#: For the euro column of the projection; pass --usd-per-eur to update it.
USD_PER_EUR_DEFAULT = 1.1133   # ECB reference rate, 2026-10-28


def _direct_api_model(key: str) -> Any:
    spec = get_model(key)
    if spec.provider_api not in ("anthropic", "openai"):
        raise SystemExit(f"{key} is served by {spec.provider_api!r}; this check is for the direct API routes "
                         f"(anthropic, openai): {sorted(k for k, s in MODELS.items() if s.provider_api in ('anthropic', 'openai'))}")
    return spec


# ── stage 1: keys (free) ────────────────────────────────────────────────────────────────
def _key_source(var: str) -> str:
    """Where a key was read from. A variable set in the shell wins over ``.env`` (environment first), and a
    machine set up for other tools may export one, so the check says which key it tried."""
    return "from the environment" if (os.environ.get(var) or "").strip() else "from .env"


def check_keys(model: str) -> int:
    spec = _direct_api_model(model)
    from src.quota import redact
    try:
        if spec.provider_api == "anthropic":
            import anthropic

            from src.client_anthropic import ANTHROPIC_ENV_VAR, load_anthropic_api_key
            key = load_anthropic_api_key()
            info = anthropic.Anthropic(api_key=key, max_retries=2).models.retrieve(spec.model_id)
            print(f"PASS  Anthropic key {redact(key)} ({_key_source(ANTHROPIC_ENV_VAR)}) accepted; "
                  f"model {info.id!r} exists")
            for attr, want in (("max_input_tokens", spec.context_length), ("max_tokens", spec.max_completion_tokens)):
                got = getattr(info, attr, None)
                mark = "PASS" if got in (None, want) else "NOTE"
                print(f"{mark}  {attr}: API {got} · registry {want}")
            # the Anthropic SDK reads this variable itself: set, every request (and its bill) goes there instead
            if (os.environ.get("ANTHROPIC_BASE_URL") or "").strip():
                print(f"NOTE  ANTHROPIC_BASE_URL is set ({os.environ['ANTHROPIC_BASE_URL'].strip()}): every "
                      f"Anthropic request goes there instead of api.anthropic.com")
        else:
            import requests

            from src.client_openai import (OPENAI_ENV_VAR, OPENAI_ORG_ENV_VAR, OPENAI_PROJECT_ENV_VAR,
                                           _env_or_dotenv, load_openai_api_key)
            key = load_openai_api_key()
            headers = {"Authorization": f"Bearer {key}"}
            # as the runs send them: environment first, then .env
            for env, header in ((OPENAI_ORG_ENV_VAR, "OpenAI-Organization"), (OPENAI_PROJECT_ENV_VAR, "OpenAI-Project")):
                value = _env_or_dotenv(env, ".env")
                if value:
                    headers[header] = value
            resp = requests.get(f"https://api.openai.com/v1/models/{spec.model_id}", headers=headers, timeout=30)
            if resp.status_code != 200:
                print(f"FAIL  OpenAI answered {resp.status_code} for model {spec.model_id!r}: {resp.text[:300]}")
                return 1
            print(f"PASS  OpenAI key {redact(key)} ({_key_source(OPENAI_ENV_VAR)}) accepted; "
                  f"model {resp.json().get('id')!r} exists")
    except Exception as exc:  # noqa: BLE001 — every failure here is a finding to print, not a crash
        print(f"FAIL  {type(exc).__name__}: {str(exc)[:400]}")
        return 1
    return 0


# ── stage 2: the probe (paid, capped) ───────────────────────────────────────────────────
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Probe:
    def __init__(self, args: argparse.Namespace) -> None:
        self.spec = _direct_api_model(args.model)
        self.args = args
        self.stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.slug = SLUGS.get(args.model, re.sub(r"[^a-z0-9]", "", args.model.lower()))
        #: The summary-graph runner wants its tag inside the cache name, so one name serves both.
        self.tag = f"apicheck_{self.slug}_{self.stamp}"
        self.cache_name = f"cache_{self.tag}"
        self.cache = resolve_cache_dir(self.cache_name)
        self.logs = ROOT / "logs" / "api_check" / f"{self.slug}_{self.stamp}"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.pins = {h: ROOT / "results" / "subsets" / f"api_probe_ids_{h}.jsonl" for h in HALVES}
        self.items = {h: ROOT / "items" / f"items_final_pilot_{h}.jsonl" for h in HALVES}
        self.source = {r["item_id"]: r.get("arm_source") or r.get("benchmark")
                       for h in HALVES for r in _read_jsonl(self.pins[h])}
        self.results: list[dict[str, Any]] = []
        self.first_pass: dict[str, Path] = {}

    # -- money --------------------------------------------------------------------------
    def _entries_since(self, t0: float) -> list[dict[str, Any]]:
        out = []
        if self.cache.exists():
            for f in self.cache.rglob("*.json"):
                # a name starting with '.' is no cache entry: macOS writes '._<name>' companions on some
                # disks (exFAT, network shares), and they are not UTF-8
                if f.name.startswith(".") or f.stat().st_mtime < t0:
                    continue
                try:
                    out.append(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):             # (a JSONDecodeError or a UnicodeDecodeError)
                    pass
        return out

    def spent(self) -> float:
        return round(sum(float(e.get("cost_usd") or 0.0) for e in self._entries_since(0.0)), 6)

    def _common(self) -> list[str]:
        flags = ["--model", self.args.model, "--allow-paid", "--max-usd", f"{self.args.max_usd:.4f}",
                 "--spent-usd", f"{self.spent():.6f}"]
        if self.args.text_from:
            flags += ["--text-from", self.args.text_from]
        return flags

    def _run(self, name: str, half: str, argv: list[str]) -> tuple[int, str]:
        log = self.logs / f"{name}_{half}.log"
        cmd = [sys.executable, "-u", "-m", *argv]
        with open(log, "w", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        return proc.returncode, "\n".join(tail)

    @staticmethod
    def _newest(pattern: str, t0: float) -> Path | None:
        found = [p for p in (ROOT / "results" / "predictions").glob(pattern) if p.stat().st_mtime >= t0]
        return max(found, key=lambda p: p.stat().st_mtime) if found else None

    def _record(self, step: str, half: str, t0: float, ok: bool, detail: str, **extra: Any) -> None:
        costs: dict[str, float] = defaultdict(float)
        for e in self._entries_since(t0):
            base = str(e.get("item_id") or "").split("#")[0]
            costs[base] += float(e.get("cost_usd") or 0.0)
        row = {"step": step, "half": half, "ok": ok, "detail": detail,
               "cost_usd": round(sum(costs.values()), 6),
               "cost_by_source": self._by_source(costs), **extra}
        self.results.append(row)
        print(f"{'PASS' if ok else 'FAIL'}  {step:17s} {half:10s} ${row['cost_usd']:.4f}  {detail}", flush=True)

    def _by_source(self, costs: dict[str, float]) -> dict[str, float]:
        by: dict[str, list[float]] = defaultdict(list)
        for item_id, usd in costs.items():
            if item_id in self.source:
                by[self.source[item_id]].append(usd)
        return {s: round(sum(v) / len(v), 6) for s, v in by.items()}

    # -- steps --------------------------------------------------------------------------
    def run_step(self, step: str, cond: str, sub: str, extra: tuple[str, ...], half: str,
                 pin: Path | None = None) -> Path | None:
        t0 = time.time() - 1.0
        argv = ["src.run", "--items", str(self.items[half]), "--item-ids-from", str(pin or self.pins[half]),
                "--condition", cond, "--sub", sub, "--workers", str(self.args.workers),
                "--cache-dir", self.cache_name, *extra, *self._common()]
        code, tail = self._run(step, half, argv)
        preds = self._newest(f"predictions_*_cond{cond}_{sub}.jsonl", t0)
        if preds is None:
            self._record(step, half, t0, False, f"no predictions written (exit {code}); log {self.logs.name}/{step}_{half}.log\n{tail}")
            return None
        rows = _read_jsonl(preds)
        kinds = Counter(r.get("failure_kind") or ("ok" if r.get("pred_3class") in VERDICTS else "no_verdict")
                        for r in rows)
        bad = {k: n for k, n in kinds.items() if k not in ("ok", "refusal")}
        manifest = ROOT / "manifest" / f"{preds.stem.removeprefix('predictions_')}.json"
        usage = (json.loads(manifest.read_text(encoding="utf-8")).get("api_usage") or {}) if manifest.exists() else {}
        detail = (f"{kinds.get('ok', 0)}/{len(rows)} verdicts" + (f", {kinds['refusal']} refused" if kinds.get("refusal") else "")
                  + (f", FAILURES {bad}" if bad else "") + ("" if usage else ", manifest has no api_usage")
                  + f" · {preds.name}")
        self._record(step, half, t0, code == 0 and not bad and bool(usage), detail, predictions=preds.name)
        return preds

    def briefs(self, half: str) -> None:
        t0 = time.time() - 1.0
        store = ROOT / "results" / "briefs" / f"briefs_apicheck_{self.slug}_{self.stamp}.jsonl"
        for kind, sub in (("evidence", "effort_xhigh"), ("claim", "effort_high")):
            code, tail = self._run(f"briefs_{kind}", half, [
                "src.generate_briefs", "--items", str(self.items[half]), "--item-ids-from", str(self.pins[half]),
                "--kind", kind, "--sub", sub, "--out", str(store), "--workers", str(self.args.workers),
                "--cache-dir", self.cache_name, *self._common()])
            if code != 0:
                self._record("briefs", half, t0, False, f"{kind} generation exit {code}\n{tail}")
                return
        n = len(_read_jsonl(store)) if store.exists() else 0
        print(f"      briefs store {store.name}: {n} brief(s)", flush=True)
        self.run_step("briefs", "BRN", "effort_xhigh", ("--briefs", str(store)), half)

    def summary_graph(self, half: str) -> None:
        t0 = time.time() - 1.0
        out = ROOT / "results" / "graphs" / f"graphs_apicheck_{self.slug}_{self.stamp}_{half}.jsonl"
        code, tail = self._run("summary_graph", half, [
            "src.summary_graph.run", "--items", str(self.items[half]), "--tag", self.tag,
            "--cache-dir", self.cache_name, "--gen-sub", "effort_medium", "--judge-sub", "effort_high",
            "--judges", "SGD", "--workers", str(self.args.workers), "--probe-ids", str(self.pins[half]),
            "--probe-out", str(out), *self._common()])
        rows = _read_jsonl(out) if out.exists() else []
        verdicts = [((r.get("verdicts") or {}).get("SGD")) for r in rows]
        good = sum(1 for v in verdicts if v in VERDICTS)           # a verdict, or "FAILED:<kind>"
        refused = sum(1 for v in verdicts if v == "FAILED:refusal")
        want = len(_read_jsonl(self.pins[half]))
        self._record("summary_graph", half, t0, code == 0 and good + refused == want,
                     f"{good}/{want} graphs judged (exit {code})" + ("" if good == want else f"\n{tail}"))

    def replay(self) -> None:
        """The plain configuration again: every answer must come from the cache (resume works)."""
        half = "scientific"
        t0 = time.time() - 1.0
        argv = ["src.run", "--items", str(self.items[half]), "--item-ids-from", str(self.pins[half]),
                "--condition", "AN", "--sub", "effort_high", "--workers", str(self.args.workers),
                "--cache-dir", self.cache_name, *self._common()]
        code, _ = self._run("replay", half, argv)
        preds = self._newest("predictions_*_condAN_effort_high.jsonl", t0)
        rows = _read_jsonl(preds) if preds else []
        fresh = [r for r in rows if not r.get("from_cache")]
        self._record("cache replay", half, t0, bool(code == 0 and rows and not fresh),
                     f"{len(rows) - len(fresh)}/{len(rows)} served from the cache, {len(fresh)} new call(s)")

    # -- the whole probe ----------------------------------------------------------------
    def run(self) -> int:
        steps = self.args.steps or list(ALL_STEPS)
        print(f"probe: {self.args.model} ({self.spec.model_id}) · cap ${self.args.max_usd:.2f} · cache "
              f"caches/{self.cache_name} · logs {self.logs.relative_to(ROOT)}", flush=True)
        for name, cond, sub, extra in RUN_STEPS:
            if name not in steps:
                continue
            for half in HALVES:
                if name == "critic":
                    first = self.first_pass.get(half)
                    if first is None:
                        print(f"SKIP  critic            {half:10s} needs the rationale step's predictions")
                        continue
                    self.run_step(name, cond, sub, extra, half, pin=first)
                else:
                    preds = self.run_step(name, cond, sub, extra, half)
                    if name == "rationale" and preds is not None:
                        self.first_pass[half] = preds
        for half in HALVES:
            if "summary_graph" in steps:
                self.summary_graph(half)
            if "briefs" in steps:
                self.briefs(half)
        if "plain" in steps:   # the replay re-asks the plain configuration, so it needs it probed
            self.replay()
        return self.report()

    def report(self) -> int:
        spent = self.spent()
        counts: dict[str, Counter] = {h: Counter() for h in HALVES}
        for h in HALVES:
            # the big pilot, the only statement set the API models run on
            stem = "items_final_bigpilot"
            for r in _read_jsonl(ROOT / "items" / f"{stem}_{h}.jsonl"):
                counts[h][(r.get("strata") or {}).get("arm_source") or r.get("benchmark")] += 1
        projection: dict[str, float] = defaultdict(float)
        for row in self.results:
            if row["step"] == "cache replay":
                continue
            per_source = row["cost_by_source"]
            fallback = (sum(per_source.values()) / len(per_source)) if per_source else 0.0
            projection[row["step"]] += sum(per_source.get(src, fallback) * n for src, n in counts[row["half"]].items())
        rate = self.args.usd_per_eur
        total = sum(sum(c.values()) for c in counts.values())
        print(f"\nrough projection on the big pilot (both halves, {total:,} statements; from 6 statements, "
              "so read it as an order of magnitude):")
        for step, usd in projection.items():
            # to the cent: GPT-6 Luna's caps on the big pilot are $1-3, so whole dollars could hide an overrun
            print(f"  {step:17s} ~${usd:,.2f}  (~€{usd / rate:,.2f})")
        n_fail = sum(1 for r in self.results if not r["ok"])
        print(f"\nspent on this probe: ${spent:.4f} (~€{spent / rate:.4f}; 1 € = ${rate} ECB reference rate) · "
              f"{len(self.results) - n_fail} PASS, {n_fail} FAIL")
        out = ROOT / "results" / "api_check" / f"api_check_{self.slug}_{self.stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"model": self.args.model, "model_id": self.spec.model_id, "stamp": self.stamp,
                                   "cap_usd": self.args.max_usd, "spent_usd": spent, "results": self.results,
                                   "projection_usd": {k: round(v, 2) for k, v in projection.items()}},
                                  indent=1), encoding="utf-8")
        print(f"report: {out.relative_to(ROOT)}")
        return 0 if n_fail == 0 else 1


def _main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    keys = sub.add_parser("keys", help="free: the key works and the model exists")
    keys.add_argument("--model", required=True)
    probe = sub.add_parser("probe", help="paid, capped: every configuration on six statements")
    probe.add_argument("--model", required=True)
    probe.add_argument("--allow-paid", action="store_true")
    probe.add_argument("--max-usd", type=float, default=None, help="the probe's spend cap in US dollars")
    probe.add_argument("--text-from", default=None,
                       help="the self-contained file (data/final_matched_benchmark/final_matched_benchmark.jsonl)")
    probe.add_argument("--workers", type=int, default=4)
    probe.add_argument("--steps", nargs="+", choices=ALL_STEPS, default=None)
    probe.add_argument("--usd-per-eur", type=float, default=USD_PER_EUR_DEFAULT)
    args = parser.parse_args(argv)
    if args.stage == "keys":
        return check_keys(args.model)
    if not args.allow_paid or not args.max_usd:
        print("The probe bills the account: pass --allow-paid and a cap, e.g. --max-usd 2")
        return 2
    keep_mac_awake()      # an idle Mac must not fall asleep mid-probe, as the run scripts ensure for the runs
    return Probe(args).run()


if __name__ == "__main__":
    raise SystemExit(_main())
