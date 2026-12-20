"""Write the symbols read off the rendered PDF pages into MinerU's raw output (asserting exact counts)."""
import pathlib

OUT = pathlib.Path(r"MinerU/output")
FIXES = {  # paper: [(control code, real symbol, expected count)]
    "2021.acl-long.566": [("\x07", "\u2666", 1)],                      # ♦  "♦ and ♠ respectively denote ..."
    "2021.naacl-main.119": [("\x0f", "\u03f5", 2)],                    # ϵ  "where ϵ is a positive margin"
    "2021.naacl-main.31": [("\x0c", "\u2299", 1), ("\x0b", "\u2298", 1)],  # ⊙ syntax-aware, ⊘ syntax-agnostic
    "2023.acl-long.41": [("\x05", "\u25c7", 2)],                       # ◇  affiliation mark (University of Utah)
    "P19-1426": [("\x0f", "\u03f5", 1)],                               # ϵ  "ρ=0.95 and ϵ=1e-6"
}
for paper, subs in FIXES.items():
    f = OUT / paper / "auto" / f"{paper}.md"
    md = f.read_text(encoding="utf-8")
    for code, sym, n in subs:
        assert md.count(code) == n, (paper, repr(code), md.count(code))
        md = md.replace(code, sym)
    f.write_text(md, encoding="utf-8")
    print(f"{paper}: " + ", ".join(f"{repr(c)} -> {s} x{n}" for c, s, n in subs))
