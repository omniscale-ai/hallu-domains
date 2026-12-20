"""Re-asked refusals: a later run that asked again only statements an earlier run refused, whose answers
then replace those refusals (plain Sonnet 5.5's two big-pilot CovidQA refusals were asked again and
answered; the seat a re-ask runs on changes nothing).

A re-ask is taken only when
- its run is the same configuration as the run it fills: every manifest field in ``SAME_FIELDS`` (model key, provider,
  detector, condition, effort, prompt) is equal; the date and the seat may differ;
- its run was made on the final matched benchmark or the big pilot (``final_benchmark.statement_set_of``), whose texts
  are pinned by digest, so a re-asked statement is the very statement the run refused;
- every statement it holds is a refusal row of the run it fills (never an answered statement, never an absent one);
- no statement is re-asked twice.
An answer replaces the refusal; a statement not answered again (refused again, or any other failure) keeps its
refusal and is listed. Anything else stops (``ReaskError``). A re-ask is declared, never inferred:
``src.bigpilot_reuse.REUSED[<key>]["reasked"]`` names it.

One rule for every reader, so the tables and the comparisons cannot disagree: the report's cut (``src.report --cut
--reask``), the statistics (``analysis.final_benchmark_stats.load_run(reask=)``, which the comparisons list uses) and
``analysis.mvkg_vs_raw_counts``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

__all__ = ["ANSWERED", "REFUSAL", "SAME_FIELDS", "Reask", "ReaskError", "load_reask", "reask_note"]

#: the manifest fields a re-ask must share with the run it fills (the seat, ``cli_auth``, may differ)
SAME_FIELDS: Final[tuple[str, ...]] = ("model_key", "provider", "detector", "prompt_condition", "sub_condition",
                                       "prompt_sha256")
REFUSAL: Final[str] = "refusal"
ANSWERED: Final[str] = "tool_call"


class ReaskError(ValueError):
    """A re-ask that does not fill refusals of the same configuration: nothing is replaced."""


@dataclass(frozen=True)
class Reask:
    """One re-ask run: the rows that replace refusals (item_id -> its row) and the statements not answered again."""

    run_id: str
    replaces: dict[str, dict[str, Any]]
    not_answered: tuple[str, ...]


def _run_id(path: Path) -> str:
    name = Path(path).name
    if not (name.startswith("predictions_") and name.endswith(".jsonl")):
        raise ReaskError(f"{path}: not a predictions_<run id>.jsonl file, so its run cannot be checked")
    return name[len("predictions_"):-len(".jsonl")]


def _manifest(manifest_dir: Path, run_id: str) -> dict[str, Any]:
    path = Path(manifest_dir) / f"{run_id}.json"
    if not path.is_file():
        raise ReaskError(f"{run_id}: no manifest in {manifest_dir}, so its configuration cannot be checked")
    return json.loads(path.read_text(encoding="utf-8"))


def load_reask(paths: Sequence[Path], *, statuses: Mapping[str, str | None], filled_run_ids: Sequence[str],
               manifest_dir: Path = Path("manifest")) -> list[Reask]:
    """The re-asks in ``paths`` (predictions files), checked against the run they fill. ``statuses`` maps every
    statement of that run to its row's ``parse_status``; ``filled_run_ids`` are its runs, whose manifests give the
    configuration. Raises ``ReaskError`` on anything the module's rules do not allow."""
    from src.final_benchmark import statement_set_of

    if not paths:
        return []
    if not filled_run_ids:
        raise ReaskError("a re-ask needs the run it fills")
    filled = [_manifest(manifest_dir, rid) for rid in filled_run_ids]
    want = {f: {json.dumps(m.get(f)) for m in filled} for f in SAME_FIELDS}
    if any(len(values) != 1 for values in want.values()):
        raise ReaskError(f"the runs {list(filled_run_ids)} are not one configuration "
                         f"({ {f: sorted(v) for f, v in want.items() if len(v) != 1} }): a re-ask fills one run")
    filled_name = "+".join(filled_run_ids)
    seen: dict[str, str] = {}
    out: list[Reask] = []
    for path in paths:
        rid = _run_id(Path(path))
        manifest = _manifest(manifest_dir, rid)
        differ = {f: (json.loads(next(iter(want[f]))), manifest.get(f)) for f in SAME_FIELDS
                  if json.dumps(manifest.get(f)) not in want[f]}
        if differ:
            raise ReaskError(f"re-ask {rid} is not the configuration of {filled_name} (filled vs re-ask: {differ}): "
                             "only the same model, provider, detector, condition, effort and prompt may fill a refusal")
        if statement_set_of(manifest.get("items_path")) not in ("final", "bigpilot"):
            raise ReaskError(f"re-ask {rid} was made on {manifest.get('items_path')}, neither the final matched "
                             "benchmark nor the big pilot")
        replaces: dict[str, dict[str, Any]] = {}
        not_answered: list[str] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item = row["item_id"]
            if item in seen:
                raise ReaskError(f"{item} is re-asked twice ({seen[item]} and {rid})")
            seen[item] = rid
            if item not in statuses:
                raise ReaskError(f"re-ask {rid} holds {item}, for which {filled_name} has no row")
            if statuses[item] != REFUSAL:
                raise ReaskError(f"re-ask {rid} holds {item}, which {filled_name} did not refuse (its row: "
                                 f"{statuses[item]}): only a refused statement may be asked again")
            if row.get("parse_status") == ANSWERED:
                replaces[item] = row
            else:
                not_answered.append(item)
        out.append(Reask(rid, replaces, tuple(not_answered)))
    return out


def reask_note(reasks: Sequence[Reask], filled: str) -> str:
    """The sentence a table prints about the re-asks it applied."""
    parts = []
    for r in reasks:
        text = (f"run `{r.run_id}` asked again {len(r.replaces) + len(r.not_answered)} statement(s) that {filled} "
                f"refused, with the same model, condition, effort and prompt; {len(r.replaces)} were answered, and "
                f"those answers replace the refusals here")
        if r.replaces:
            text += " (" + ", ".join(f"`{i}`" for i in sorted(r.replaces)) + ")"
        if r.not_answered:
            text += (f"; {len(r.not_answered)} were not answered again and stay refusals ("
                     + ", ".join(f"`{i}`" for i in sorted(r.not_answered)) + ")")
        parts.append(text)
    return "**Re-asked refusals.** " + "; ".join(parts) + "."
