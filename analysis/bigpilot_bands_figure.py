"""The big pilot's "band shares and label mix" figure, in the layout and style of the paper's Figure 1.

The page is the paper's Figure 1 file (``--template``: Research Paper/drafts/figures/fig01_bands_and_labels.html)
with three things replaced and nothing else: its data block, its page title and its caption. Every count and
percentage comes from the big pilot's item files (``src.sample_final_bigpilot``), split into the three-class version
(the pilot's statements that are also in the benchmark's three-class version) and the complete version (all of them),
so the figure is rebuilt from the data, never edited by hand.

Important: the caption states measured gaps. It is filled from the data, and the build stops if the data no longer reads the
way the caption says (the one larger gap between the halves must stay the three-class version's 12K-20K split between
contradicted and not mentioned, which differs between the halves in the benchmark too): rewrite the caption then.

    python -m analysis.bigpilot_bands_figure --out <html file>
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis.paper_dir import paper_path
from src import final_benchmark as FB
from src.artifacts import read_items, write_text_retry
from src.paths import final_md
from src.sample_final_bigpilot import BIGPILOT_ITEMS

#: The paper's Figure 1 file, in the paper's folder (PAPER_DIR in .env); None when that setting is not there.
TEMPLATE = paper_path("drafts", "figures", "fig01_bands_and_labels.html")
DEFAULT_OUT = final_md("fig01b_bands_and_labels_big_pilot").with_suffix(".html")
TITLE = "Band shares and label mix in the pilot"
BANDS = (("<1K", "Under 1K"), ("1K-2.5K", "1K–2.5K"), ("2.5K-5K", "2.5K–5K"), ("5K-12K", "5K–12K"),
         ("12K-20K", "12K–20K"), (">=20K", "20K and over"))
HALVES = (("scientific", "sci"), ("general", "gen"))
THREE_LABELS = (("S", "supported"), ("C", "contradicted"), ("NM", "not_mentioned"))


def pct(part: int, whole: int, places: int) -> str:
    """``part / whole`` as a percentage string, rounded half up (exact arithmetic, no float)."""
    return str((Decimal(part * 100) / Decimal(whole)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def version_rows(rows: Sequence[Mapping[str, Any]], version: str, three_ids: set[str]) -> list[Mapping[str, Any]]:
    return [r for r in rows if version == "complete" or r["item_id"] in three_ids]


def label_of(row: Mapping[str, Any], version: str) -> str:
    if version == "three":
        return {g: k for k, g in THREE_LABELS}[row["gold_3class"]]
    return "S" if row["gold_binary"] == 0 else "U"


def tabulate(halves: Mapping[str, Sequence[Mapping[str, Any]]], three_ids: set[str]) -> dict[str, Any]:
    """{version: {totals, bands: [{band, sci: {n, counts}, gen: ...}]}} from the rows themselves."""
    out: dict[str, Any] = {}
    for version in ("three", "complete"):
        rows = {h: version_rows(halves[arm], version, three_ids) for arm, h in HALVES}
        bands = []
        for key, name in BANDS:
            entry: dict[str, Any] = {"band": name, "key": key}
            for h, rs in rows.items():
                inside = [r for r in rs if r["strata"]["arm_band"] == key]
                entry[h] = {"n": len(inside), "counts": Counter(label_of(r, version) for r in inside)}
            bands.append(entry)
        out[version] = {"totals": {h: len(rs) for h, rs in rows.items()}, "bands": bands,
                        "labels": [k for k, _ in THREE_LABELS] if version == "three" else ["S", "U"]}
    return out


def data_block(tab: Mapping[str, Any]) -> str:
    """The template's ``const DATA = {...};`` block, same shape, the pilot's numbers."""
    lines = ["// Counts and percentages computed from the big pilot's item files "
             "(python -m analysis.bigpilot_bands_figure).", "const DATA = {"]
    for version, title in (("three", "Three-class version"), ("complete", "Complete version")):
        v = tab[version]
        labels = ", ".join(f"'{k}'" for k in v["labels"])
        lines += [f"  {version}: {{",
                  f"    title: '{title}', totals: {{ sci: {v['totals']['sci']}, gen: {v['totals']['gen']} }},",
                  f"    labels: [{labels}],", "    bands: ["]
        for b in v["bands"]:
            halves = []
            for h in ("sci", "gen"):
                d = b[h]
                cells = ", ".join(f"{k}: [{d['counts'].get(k, 0)}, '{pct(d['counts'].get(k, 0), d['n'], 1)}']"
                                  for k in v["labels"])
                halves.append(f"{h}: {{ n: {d['n']}, share: '{pct(d['n'], v['totals'][h], 2)}', {cells} }}")
            lines.append(f"      {{ band: '{b['band']}', {', '.join(halves)} }},")
        lines += ["    ],", "  },"]
    lines.append("};")
    return "\n".join(lines) + "\n"


def gaps(tab: Mapping[str, Any], bench: Mapping[str, Any]) -> dict[str, float]:
    """The largest gaps the caption states, in percentage points."""
    share_halves = share_bench = lab_bench = lab_halves = 0.0
    split = 0.0                                          # the three-class 12K-20K contradicted / not mentioned split
    where = (0, 0)                                       # the largest other gap: (statements apart, band size)
    for version in ("three", "complete"):
        v, w = tab[version], bench[version]
        for b, c in zip(v["bands"], w["bands"]):
            share = {h: 100 * b[h]["n"] / v["totals"][h] for h in ("sci", "gen")}
            share_halves = max(share_halves, abs(share["sci"] - share["gen"]))
            for h in ("sci", "gen"):
                share_bench = max(share_bench, abs(share[h] - 100 * c[h]["n"] / w["totals"][h]))
            for k in v["labels"]:
                mix = {h: 100 * b[h]["counts"].get(k, 0) / b[h]["n"] for h in ("sci", "gen")}
                for h in ("sci", "gen"):
                    lab_bench = max(lab_bench, abs(mix[h] - 100 * c[h]["counts"].get(k, 0) / c[h]["n"]))
                gap = abs(mix["sci"] - mix["gen"])
                if version == "three" and b["key"] == "12K-20K" and k in ("C", "NM"):
                    split = max(split, gap)
                elif gap > lab_halves:
                    small = min(b["sci"]["n"], b["gen"]["n"])
                    lab_halves, where = gap, (round(gap * small / 100), small)
    return {"share_halves": share_halves, "share_bench": share_bench, "lab_bench": lab_bench,
            "lab_halves": lab_halves, "split": split, "apart": where[0], "band_n": where[1]}


def caption(tab: Mapping[str, Any], g: Mapping[str, float]) -> str:
    n = {h: tab["complete"]["totals"][h] for h in ("sci", "gen")}
    if not g["split"] > g["lab_halves"]:
        raise SystemExit("⛔ the caption says the three-class 12K-20K split is the one larger gap between the halves; "
                         "the data no longer reads that way: rewrite the caption")
    share = max(g["share_halves"], g["share_bench"])
    return (f"<strong>{TITLE}.</strong> How the pilot's two halves spread over the document-length bands (left) and "
            f"the label mix inside each band (right), in the three-class version (top) and the complete version "
            f"(bottom). The pilot is {n['sci'] + n['gen']:,} statements drawn from the final matched benchmark "
            f"({n['sci']:,} scientific and {n['gen']:,} general), keeping each half's band shares and the label mix "
            f"inside every band. Each band holds the same share of both halves, and of the benchmark's halves, to "
            f"within {share:.2f} points. Inside a band the label mix is within {g['lab_bench']:.1f} points of the "
            f"benchmark's. Between the two halves it differs by at most {g['lab_halves']:.1f} points (about "
            f"{g['apart']} statements in a band of {g['band_n']} per half), except for the split between contradicted "
            f"and not mentioned in the three-class version's 12K–20K band, which differs between the halves in the "
            f"benchmark too. The complete version is "
            f"graded on supported against unsupported; its two longest bands include CAP's answers and the general "
            f"statements that the three-class version leaves out. Bands are by source-document length in characters "
            f"(1K = 1,000).")


def render(template: str) -> str:
    three_ids = FB.three_class_ids()
    tab = tabulate({arm: read_items(p) for arm, p in BIGPILOT_ITEMS.items()}, three_ids)
    bench = tabulate(FB.complete_items(), three_ids)
    page, n = re.subn(r"// Counts and percentages[^\n]*\nconst DATA = \{.*?\n\};\n", lambda m: data_block(tab),
                      template, flags=re.S)
    if n != 1:
        raise SystemExit(f"⛔ the template's data block was found {n} times, not once: the template changed")
    page, n = re.subn(r"<title>[^<]*</title>", f"<title>{TITLE}</title>", page)
    if n != 1:
        raise SystemExit("⛔ the template's <title> was not found exactly once")
    page, n = re.subn(r'(<figcaption id="cap">).*?(</figcaption>)',
                      lambda m: m.group(1) + caption(tab, gaps(tab, bench)) + m.group(2), page, flags=re.S)
    if n != 1:
        raise SystemExit("⛔ the template's caption was not found exactly once")
    return page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", type=Path, default=TEMPLATE, help="the paper's Figure 1 HTML file")
    ap.add_argument("--out", type=Path, action="append", help=f"where to write it (repeatable; default {DEFAULT_OUT})")
    ap.add_argument("--dry-run", action="store_true", help="build and print the data block; write nothing")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.template is None or not args.template.is_file():
        where = args.template if args.template is not None else "the PAPER_DIR folder (PAPER_DIR is not set in .env)"
        print(f"⛔ no template at {where}: pass --template <Figure 1's html>", file=sys.stderr)
        return 1
    page = render(args.template.read_text(encoding="utf-8"))
    if args.dry_run:
        print(re.search(r"const DATA = \{.*?\n\};", page, flags=re.S).group(0))
        print(re.search(r'<figcaption id="cap">(.*?)</figcaption>', page, flags=re.S).group(1))
        return 0
    for out in args.out or [DEFAULT_OUT]:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text_retry(out, page)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
