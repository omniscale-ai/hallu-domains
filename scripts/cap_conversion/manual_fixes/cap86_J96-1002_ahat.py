"""J96-1002 (OCR'd): the Viterbi alignment is printed Â (A with a hat); MinerU's OCR read "À" in 3 places.
Checked on the rendered PDF page (p18). Re-apply after a MinerU re-run of J96-1002, then re-export."""
import pathlib

f = pathlib.Path(r"MinerU/output/J96-1002/auto/J96-1002.md")
md = f.read_text(encoding="utf-8")
bad, good = "Viterbi alignment \u00c0 between", "Viterbi alignment \u00c2 between"
assert md.count(bad) == 3, md.count(bad)
assert md.count("\u00c0") == 3, md.count("\u00c0")      # no other À anywhere
f.write_text(md.replace(bad, good), encoding="utf-8")
print("J96-1002: 'Viterbi alignment À' -> 'Â' x3")
