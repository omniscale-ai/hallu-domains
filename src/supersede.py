"""Partial predictions files a resume replaced go to ``superseded_<date>/`` by themselves.

A run that stops (a spent usage window, the daily cap, a kill) and is re-invoked does not append
to its old predictions file: the resume mints a new run id and writes a new file holding every
statement finished so far, the earlier ones served from the cache. Only the newest file is
complete. The older ones are moved into
``results/predictions/superseded_<date>/`` (moved, never deleted: the run id keeps resolving
through its manifest, which stays in ``manifest/``), so nobody reports from a partial file. Done by
hand, such moves were easy to miss, so `src.run` calls :func:`move_superseded_by` at
the end of every run, stopped ones included, and ``python -m src.supersede`` sweeps a whole folder
(``--dry-run`` lists and moves nothing).

An older file O is a leftover leg of the run that wrote a newer file N only when all of these hold:

1. both sit in the same folder, and O's run started before N's;
2. both manifests exist and agree on every field that says what was asked (model, route,
   condition, arm, prompt hash, item file and its sha256, number of statements, detector options,
   decoding, first pass, briefs, graphs ...): every field except those a run's own course fills
   in (:data:`COURSE_FIELDS`, the ``n_*`` counters but ``n_items``, the ``pilot_*`` answers);
3. every statement in O is in N, and every statement O answered is one N served from the cache
   with the same verdict. That is what tells a resume from a replicate: a replicate runs on a
   fresh cache, so none of its rows comes from the cache and it never qualifies. A
   statement O failed on (a transport error, a refusal) may read differently in N;
4. N adds something: more statements, or an answer where O had none. A file repeating O exactly
   is a duplicate, not a replacement: both stay, and the run says so;
5. O's run has ended: its manifest has ``finished_utc``, or (a killed run never writes it) its
   file was last written before N started and at least :data:`QUIET_S` ago.

Anything short of all five leaves the file where it is. A move never overwrites a file.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.parse import PARSE_FAILURE

log = logging.getLogger(__name__)

PREFIX = "predictions_"
SUFFIX = ".jsonl"
SUPERSEDED_PREFIX = "superseded_"

#: Manifest fields a run's own course fills in, so two legs of one run may differ on them.
#: Every other field is part of what was asked and must match. Besides these: every ``n_*``
#: counter but ``n_items``, and every ``pilot_*`` gate answer. A field missing from here makes
#: two legs look like two runs, so nothing moves: the safe way to be wrong.
COURSE_FIELDS = frozenset({
    "run_id", "started_utc", "finished_utc", "notes",
    "cli_auth", "cli_auth_warnings", "cli_usage", "api_usage", "providers_observed",
    "tokens_in", "tokens_out", "reasoning_tokens", "calls_per_item",
    "reasoning_disabled", "max_tokens_sufficient", "tool_choice_bound",
    "over_calls_not_mentioned", "seed_honoured",
})
#: Keys inside an identity field that a run's course fills in (the check-aids end-of-run store check).
COURSE_SUBKEYS = {"check_aids": frozenset({"stores_unchanged_at_end"})}

#: How long a killed run's file must have been left untouched before it counts as ended. Longer
#: than any one statement may take (the per-statement time limit: 10 minutes, 12 on Nemotron), so a live run writes a row
#: well inside it.
QUIET_S = 30 * 60


def run_id_of(path: Path) -> str:
    return path.name[len(PREFIX):-len(SUFFIX)]


def _course_field(key: str) -> bool:
    return (key in COURSE_FIELDS or key.startswith("pilot_")
            or (key.startswith("n_") and key != "n_items"))


def identity(manifest: dict[str, Any]) -> dict[str, Any]:
    """What a manifest says was asked: two legs of one run agree on all of it."""
    out: dict[str, Any] = {}
    for key, value in manifest.items():
        if _course_field(key):
            continue
        if key in COURSE_SUBKEYS and isinstance(value, dict):
            value = {k: v for k, v in value.items() if k not in COURSE_SUBKEYS[key]}
        out[key] = value
    return out


def _started(manifest: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(manifest["started_utc"])
    except (KeyError, TypeError, ValueError):
        return None


def _read_manifest(manifest_dir: Path, run_id: str) -> dict[str, Any] | None:
    path = manifest_dir / f"{run_id}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["item_id"]] = row
    return rows


def _answered(row: dict[str, Any]) -> bool:
    return row.get("pred_3class") != PARSE_FAILURE


@dataclass(frozen=True)
class Verdict:
    """Whether the older file is a leftover leg of the newer one, and why (or why not)."""

    moves: bool
    reason: str


def compare(old_rows: dict[str, dict[str, Any]],
            new_rows: dict[str, dict[str, Any]]) -> Verdict:
    """Rules 3 and 4 of the module docstring, on two files' rows."""
    missing = [i for i in old_rows if i not in new_rows]
    if missing:
        return Verdict(False, f"{len(missing)} of its statement(s) are not in the newer file")
    not_cached = [i for i, row in old_rows.items()
                  if _answered(row) and not new_rows[i].get("from_cache")]
    if not_cached:
        return Verdict(False, f"the newer run asked {len(not_cached)} of its answered "
                              f"statement(s) afresh instead of reading them from the cache: "
                              f"a separate run (a replicate), not a resume")
    changed = [i for i, row in old_rows.items()
               if _answered(row) and new_rows[i].get("pred_3class") != row.get("pred_3class")]
    if changed:
        return Verdict(False, f"{len(changed)} answered statement(s) read differently in the "
                              f"newer file")
    gained = sum(1 for i, row in old_rows.items()
                 if not _answered(row) and _answered(new_rows[i]))
    added = len(new_rows) - len(old_rows)
    if added <= 0 and not gained:
        return Verdict(False, "the newer file repeats it exactly (a duplicate, not a "
                              "replacement): both stay")
    return Verdict(True, f"a leg the newer run replaced: all {len(old_rows)} of its statements "
                         f"are in the newer file, read back from the cache"
                         + (f"; {added} more statement(s)" if added > 0 else "")
                         + (f"; {gained} failure(s) now answered" if gained else ""))


def _ended(old_path: Path, old_manifest: dict[str, Any], new_started: datetime | None,
           now: float) -> bool:
    """Rule 5: the older run is not still writing."""
    if old_manifest.get("finished_utc"):
        return True
    mtime = old_path.stat().st_mtime
    if new_started is not None and mtime >= new_started.timestamp():
        return False
    return now - mtime >= QUIET_S


def candidates_for(new_path: Path, manifest_dir: Path, *,
                   now: float | None = None) -> list[tuple[Path, Verdict]]:
    """Every older file in ``new_path``'s folder with the same configuration, and whether each
    is a leftover leg of ``new_path`` (rules 1-5). Files of another configuration are left out."""
    now = time.time() if now is None else now
    new_manifest = _read_manifest(manifest_dir, run_id_of(new_path))
    if new_manifest is None or not new_path.is_file():
        return []
    new_identity = identity(new_manifest)
    new_started = _started(new_manifest)
    new_rows: dict[str, dict[str, Any]] | None = None
    found: list[tuple[Path, Verdict]] = []
    for old_path in sorted(new_path.parent.glob(f"{PREFIX}*{SUFFIX}")):
        if old_path == new_path:
            continue
        old_manifest = _read_manifest(manifest_dir, run_id_of(old_path))
        if old_manifest is None or identity(old_manifest) != new_identity:
            continue
        old_started = _started(old_manifest)
        if old_started is None or new_started is None or old_started >= new_started:
            continue
        if not _ended(old_path, old_manifest, new_started, now):
            found.append((old_path, Verdict(False, "its run may still be writing it")))
            continue
        if new_rows is None:
            new_rows = _read_rows(new_path)
        found.append((old_path, compare(_read_rows(old_path), new_rows)))
    return found


def superseded_dir(predictions_dir: Path, when: datetime | None = None) -> Path:
    when = when or datetime.now(timezone.utc)
    return predictions_dir / f"{SUPERSEDED_PREFIX}{when:%Y%m%d}"


def move(path: Path, when: datetime | None = None) -> Path | None:
    """Move one file into its folder's ``superseded_<date>/``; None (and nothing moved) if a
    file of that name is already there."""
    target_dir = superseded_dir(path.parent, when)
    target = target_dir / path.name
    if target.exists():
        log.warning("not moved: %s already exists", target)
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    path.rename(target)
    return target


def move_superseded_by(new_path: Path, manifest_dir: Path, *,
                       now: float | None = None) -> list[str]:
    """`src.run`'s end-of-run step: move every leftover leg of the run that wrote ``new_path``.
    Returns lines for the run's output, one per older file of the same configuration."""
    lines: list[str] = []
    for old_path, verdict in candidates_for(new_path, manifest_dir, now=now):
        if verdict.moves:
            target = move(old_path)
            if target is None:
                lines.append(f"  NOT moved {old_path.name}: a file of that name is already in "
                             f"{superseded_dir(old_path.parent).name}/")
            else:
                lines.append(f"  moved {old_path.name} -> {target.parent.name}/ ({verdict.reason})")
        else:
            lines.append(f"  left {old_path.name} in place: {verdict.reason}")
    return lines


def sweep(predictions_dir: Path, manifest_dir: Path, *, dry_run: bool,
          now: float | None = None) -> list[tuple[Path, Path, str]]:
    """Every file in ``predictions_dir`` (its top level) that some newer file there replaced:
    (leftover, the newer file, why). Moved unless ``dry_run``."""
    now = time.time() if now is None else now
    files = sorted(predictions_dir.glob(f"{PREFIX}*{SUFFIX}"))
    manifests = {p: _read_manifest(manifest_dir, run_id_of(p)) for p in files}
    groups: dict[str, list[Path]] = {}
    for path, manifest in manifests.items():
        if manifest is not None and _started(manifest) is not None:
            key = json.dumps(identity(manifest), sort_keys=True, default=str)
            groups.setdefault(key, []).append(path)
    found: list[tuple[Path, Path, str]] = []
    for paths in groups.values():
        if len(paths) < 2:
            continue
        # newest first: a leftover is attributed to the newest file that replaces it
        for new_path in sorted(paths, key=lambda p: _started(manifests[p]), reverse=True):
            for old_path, verdict in candidates_for(new_path, manifest_dir, now=now):
                if verdict.moves and old_path.exists() and all(old_path != f[0] for f in found):
                    found.append((old_path, new_path, verdict.reason))
    if not dry_run:
        found = [f for f in found if move(f[0]) is not None]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions-dir", default="results/predictions")
    parser.add_argument("--manifest-dir", default="manifest")
    parser.add_argument("--dry-run", action="store_true", help="list only, move nothing")
    args = parser.parse_args(argv)
    found = sweep(Path(args.predictions_dir), Path(args.manifest_dir), dry_run=args.dry_run)
    verb = "would move" if args.dry_run else "moved"
    for old_path, new_path, reason in found:
        print(f"{verb} {old_path.name}\n    replaced by {new_path.name}\n    {reason}")
    print(f"{len(found)} file(s) {verb}"
          + ("" if args.dry_run or not found
             else f" into {superseded_dir(Path(args.predictions_dir)).name}/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
