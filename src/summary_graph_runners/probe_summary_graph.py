"""Helpers the summary-graph runners share, from the first summary-graph probe on three raw-Sonnet errors from the
OG pilot.

    ITEMS, RAW_SONNET_RUNS    the probe's three statements, and the three raw-Sonnet runs that got each one wrong
    render_extraction         the extraction prompt filled with a statement's document, claim and question
    A_RECEIVE, SGD_RECEIVE, SGO_RECEIVE
                              condition A's receive block, and the two judges' replacements for it
    VERDICT_WORDS             verdict wording a graph must not carry (the checks report it, never repair it)
    price_entry, entry_for    a cache entry, priced from the CLI envelope persisted in it
    use_system_prompt_file    the system prompt passed to the CLI as a file

Cost follows one fixed rule: cache reads at 0.1x the input rate, every other input token
at plain 1x (the CLI's 2x cache-write is never charged), output at 1x. The CLI reports
num_turns == 2 for a single exchange; more means it looped.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.hydrate import hydrate  # noqa: E402
from src.paths import resolve_cache_dir  # noqa: E402

#: Three raw-Sonnet errors from the frozen 10-item graph set, each wrong on all three raw
#: Sonnet passes (runs 1-3), one per gold class, 2 ClimateCheck + 1 TRIVIA+.
#: claim0025 is skipped: its gold is flagged contestable (twelve independent judgements
#: against it).
ITEMS: tuple[str, ...] = (
    "climatecheck:test:claim0742:abs0155047",
    "climatecheck:test:claim3913:abs0261617",
    "triviaplus:test:resp3106:sent00",
)
MODEL = "claude-sonnet-5-cc"
CACHE = resolve_cache_dir("cache_summary_graph_probe", root=ROOT)   # caches/, gitignored
PROMPTS = ROOT / "src/prompts"

#: $ per token, the published rates.
RATES = {"claude-sonnet-5": (2.00e-6, 10.00e-6), "claude-opus-5": (5.00e-6, 25.00e-6)}
CACHE_READ_FACTOR = 0.1

#: The raw-Sonnet run whose errors define the set, and its two replicates.
RAW_SONNET_RUNS = ("20260815T180545Z_condA_effort_high", "20260824T010355Z_condA_effort_high",
                   "20260922T144535Z_condA_effort_high")


# ---------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------

def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_extraction(system: str, user: str, query_block: str, *, document: str,
                      claim: str, query: str | None) -> list[dict[str, str]]:
    """str.replace, never str.format: the prompt embeds brace-dense JSON."""
    if query is not None and query.strip():
        text = user.replace("{{QUERY_BLOCK}}", query_block.rstrip("\n").replace("{{QUERY}}", query))
    else:
        text = user.replace("{{QUERY_BLOCK}}\n\n", "")
    text = text.replace("{{CLAIM}}", claim).replace("{{DOCUMENT}}", document)
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


A_RECEIVE = """You will receive:
  SOURCE    — a document.
  QUERY     — the question the candidate responded to. May be absent.
  CANDIDATE — the statement you must judge.
"""

SGD_RECEIVE = """You will receive:
  SOURCE       — the source document, as prose. This is the SOURCE: wherever a
                 verdict below refers to the SOURCE, judge against this text.
  SOURCE_GRAPH — a summary graph of the parts of that same document that bear on
                 the CANDIDATE. It adds nothing the SOURCE does not already
                 contain. It is an aid to reading the SOURCE, never a
                 replacement for it and never an authority over it.
  QUERY        — the question the candidate responded to. May be absent.
  CANDIDATE    — the statement you must judge.
"""

SGO_RECEIVE = """You will receive:
  SOURCE_GRAPH — the source document, supplied as a summary graph of the parts
                 of it that bear on the CANDIDATE, instead of as prose. It IS the
                 SOURCE: wherever a verdict below refers to the SOURCE, judge
                 against this graph. You will not see the original text.
  QUERY        — the question the candidate responded to. May be absent.
  CANDIDATE    — the statement you must judge.
"""


# ---------------------------------------------------------------------------------
# checks on a returned graph: a reporter, never a repair
# ---------------------------------------------------------------------------------

VERDICT_WORDS = re.compile(
    r"\b(supports? the (statement|claim)|contradicts? the (statement|claim)|the (statement|claim) is"
    r"|consistent with the (statement|claim)|confirms?|refutes?)\b", re.I)


def _count(values) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[str(v)] += 1
    return dict(out)


# ---------------------------------------------------------------------------------
# cost, from the CLI envelope persisted in each cache entry
# ---------------------------------------------------------------------------------

def price_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    raw = entry.get("cli_raw")
    if not isinstance(raw, dict):
        return None
    model = entry.get("model")
    if model not in RATES:
        return None
    rate_in, rate_out = RATES[model]
    u = raw.get("usage") or {}
    fresh = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
    read = u.get("cache_read_input_tokens", 0)
    out = u.get("output_tokens", 0)
    side = {m: v for m, v in (raw.get("modelUsage") or {}).items() if m != model}
    return {"model": model, "turns": raw.get("num_turns"), "in": fresh + read, "read": read,
            "out": out, "usd": fresh * rate_in + read * rate_in * CACHE_READ_FACTOR + out * rate_out,
            "side_models": sorted(side)}


def entry_for(cache_dir: Path, cache_key: str) -> dict[str, Any]:
    return json.loads((cache_dir / cache_key[:2] / f"{cache_key}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------

def load_items() -> list[dict[str, Any]]:
    wanted = set(ITEMS)
    rows = [json.loads(l) for l in (ROOT / "items/items_pilot.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    picked = [r for r in rows if r["item_id"] in wanted]
    if len(picked) != len(ITEMS):
        raise SystemExit(f"found {len(picked)} of {len(ITEMS)} items in the OG pilot")
    hydrated = {h["item_id"]: h for h in hydrate(picked)}
    return [hydrated[i] for i in ITEMS]


def raw_sonnet_verdicts() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {i: [] for i in ITEMS}
    for run in RAW_SONNET_RUNS:
        for line in (ROOT / f"results/predictions/predictions_{run}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["item_id"] in out:
                    out[r["item_id"]].append(r["pred_3class"])
    return out


def use_system_prompt_file(client) -> None:
    """Pass the system prompt to the CLI as a file, not as a command-line argument.

    Windows caps a command line at 32,767 characters, and the extraction system prompt
    plus the compact schema passed that (WinError 206). `--system-prompt-file` delivers the
    same text: measured on two calls, identical reply and identical input tokens (221).
    The cache key is computed from the messages, not the argv, so no key moves.
    """
    original = client.build_argv
    folder = ROOT / "caches" / "sysprompts"          # gitignored with caches/

    def build_argv(*, system_text: str, **kwargs: Any) -> list[str]:
        argv = original(system_text=system_text, **kwargs)
        i = argv.index("--system-prompt")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"sysprompt_{sha256(system_text)[:16]}.txt"
        if not path.exists():
            path.write_text(system_text, encoding="utf-8", newline="\n")
        argv[i:i + 2] = ["--system-prompt-file", str(path)]
        return argv

    client.build_argv = build_argv
