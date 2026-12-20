"""2020.semeval-1.186: the two legend symbols in the captions of Tables 3 and 4, read off the
rendered PDF page (p9, p10): a filled box with a check = part of the official submission; a heavy
check mark = considered in internal experiments. MinerU wrote U+001D and 'Ë' (U+00CB) for them.
Fixed in the raw .md and in the content list (which hands the captions to the describer)."""
import json, pathlib

D = pathlib.Path(r"MinerU/output/2020.semeval-1.186/auto")
FIXES = [("\x1d=part of the official", "\u2611=part of the official", 2),    # ☑
         ("; \u00cb=considered in internal", "; \u2714=considered in internal", 2)]  # ✔

md_path = D / "2020.semeval-1.186.md"
md = md_path.read_text(encoding="utf-8")
for bad, good, n in FIXES:
    assert md.count(bad) == n, ("md", bad, md.count(bad))
    md = md.replace(bad, good)
md_path.write_text(md, encoding="utf-8")

cl_path = D / "2020.semeval-1.186_content_list.json"
raw = cl_path.read_text(encoding="utf-8")
cl = json.loads(raw)
hits = {bad: 0 for bad, _, _ in FIXES}
for el in cl:
    for key in ("image_caption", "table_caption", "text"):
        val = el.get(key)
        vals = val if isinstance(val, list) else [val] if isinstance(val, str) else []
        new = []
        for v in vals:
            for bad, good, _ in FIXES:
                hits[bad] += v.count(bad)
                v = v.replace(bad, good)
            new.append(v)
        if isinstance(val, list):
            el[key] = new
        elif isinstance(val, str):
            el[key] = new[0]
assert all(hits[bad] == n for bad, _, n in FIXES), hits
indent = 4 if raw.startswith("[\n    ") else 2 if raw.startswith("[\n  ") else None
cl_path.write_text(json.dumps(cl, ensure_ascii=False, indent=indent), encoding="utf-8")
print("md and content list fixed:", hits, "indent", indent)
