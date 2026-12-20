r"""Text fixes for the remaining_10 papers, each checked against the PDF (text layer or rendered page) first.
Applied to MinerU's raw .md ("md") or, for footnotes, to the content list ("cl"). Every old string must occur
exactly the expected number of times, or nothing is written. Re-running MinerU on a paper undoes these.
"""
import json, pathlib, sys

OUT = pathlib.Path(r"MinerU/output")
FIXES = {
    "2021.acl-long.569": [  # p6 "flips" -> LaTeX junk; Eq (1),(2): lost p-hat / Pr_M and the arrows; Eq (4): lost second half
        ("md", r"many $\begin{array} { r } { \displaystyle \# i p s , } \end{array}$ i.e.,", "many flips, i.e.,", 1),
        ("md", r"\sum _ { \hat { \cal M } _ { j } \in", r"\sum _ { ( \hat { p } _ { j } \in", 1),
        ("md", r"= y _ { i } )  1 )\tag{1}", r"= y _ { i } ) \rightarrow 1 )\tag{1}", 1),
        ("md", r"( ( \operatorname* { P r } _ { i } , \hat { H } _ { i } ) _ { \mathrm { c o r } } > x )  1 ) .\tag{2}",
               r"( ( \operatorname* { P r } _ { M } ( \hat { P } _ { i } , \hat { H } _ { i } ) _ { \mathrm { c o r } } > x ) \rightarrow 1 ) .\tag{2}", 1),
        ("md", r"\cap\tag{4}", r"\cap \operatorname { a r g m a x } _ { k } \psi _ { \{ w _ { i } , S _ { i } \} } ^ { r } \mid\tag{4}", 1),
    ],
    "J10-4006": [  # sizes with lost x signs / a wrong 130,693; ±1; link names; "1 to 6"
        ("md", r"TypeDM is $\phantom { - } 1 3 0 , 6 9 3 \times 2 5 , 3 3 6 \times 3 0 ,$ , 693 tensor",
               "TypeDM is a 30,693 × 25,336 × 30,693 tensor", 1),
        ("md", r"has dimensionality $4 0 2 \times 1 0 0 \times 1$ , 000 with", "has dimensionality 402 × 100 × 1,000 with", 1),
        ("md", "results in a 402 1, 000, 000 matrix", "results in a 402 × 1,000,000 matrix", 1),
        ("md", "DepDM is a 30, 693 796 30, 693 tensor", "DepDM is a 30,693 × 796 × 30,693 tensor", 1),
        ("md", r"LexDM is a 30,693 $3 , 3 5 2 , 1 \bar { 4 } 8 \times 3 0 , 6 9 3$ tensor",
               "LexDM is a 30,693 × 3,352,148 × 30,693 tensor", 1),
        ("md", "Win is a 30,693 30,693 matrix", "Win is a 30,693 × 30,693 matrix", 1),
        ("md", "DV is a 30,693 30,693 matrix", "DV is a 30,693 × 30,693 matrix", 1),
        ("md", "The cosine ranges from 1 for vectors", "The cosine ranges from ±1 for vectors", 1),
        ("md", r"there is a sbj $\mathrm { j n t r } ^ { - 1 }$ link", "there is a sbj intr−<sup>1</sup> link", 1),
        ("md", "ranging from 1 to $^ 6$ (cf.", "ranging from 1 to 6 (cf.", 1),
        ("md", "links are n w ith $q$ (Constitutive)", "links are n with $q$ (Constitutive)", 1),
        ("md", r"the string sbj $^ { . t r , }$ and v is the verb", "the string sbj tr, and v is the verb", 1),
        ("md", r"whose links are sbj intr, sbj $^ { t r , }$ and obj", "whose links are sbj intr, sbj tr, and obj", 1),
    ],
    "J95-2003": [  # OCR slips: footnote marks read as text, symbols misread, a fake heading
        ("md", "is given in Section 8.6\n\n", "is given in Section 8.\u2076\n\n", 1),
        ("md", r"\mathbf { e } _ { 2 } , \mathbf { \mu } , \mathbf { \lambda } . \mathbf { \lambda } . \mathbf { e } _ { p }",
               r"\mathbf { e } _ { 2 } , \ldots \mathbf { e } _ { p }", 1),
        ("md", r"\mathrm { C _ { b } } ( \mathrm { U } , \mathrm { D } 9 )", r"\mathrm { C _ { b } } ( \mathrm { U } , \mathrm { D S } )", 1),
        ("md", "Aravind K. Joshit University", "Aravind K. Joshi\u2020 University", 1),
        ("md", 'are ranked in the order in which they are listed." In particular',
               "are ranked in the order in which they are listed.\u2077 In particular", 1),
        ("md", "The precise definition of\n\n## U realizes c\n\ndepends on", "The precise definition of U realizes c depends on", 1),
        ("md", "In Section $^ { 7 , }$ we discuss", "In Section 7, we discuss", 1),
        ("md", "Rule 1, discussed in Section $6 ,$ stipulates", "Rule 1, discussed in Section 6, stipulates", 1),
        ("md", "Rule $^ { 2 , }$ discussed in Section $6 ,$ hypothesizes", "Rule 2, discussed in Section 6, hypothesizes", 1),
        ("md", "as discussed in Section $^ { 8 , }$ to support", "as discussed in Section 8, to support", 1),
        ("md", "In the definitions in Section $^ { 3 , }$ there is", "In the definitions in Section 3, there is", 1),
        ("md", r"then $\mathrm { \ddot { \Omega } } _ { \mathrm { i t ^ { \prime } } }$ is more likely", "then 'it' is more likely", 1),
        ("md", r"the pronoun $\prime \prime _ { \mathrm { i t ^ { \prime \prime } } }$ refers to", 'the pronoun "it" refers to', 1),
        ("md", "following sequence2\u00b2 prefers", "following sequence\u00b2\u00b2 prefers", 1),
        ("md", "We consider the r\u00e9lationship", "We consider the relationship", 1),
        ("cl", "contribute centers to C(U) and", "contribute centers to Cf(U) and", 1),
        ("cl", "\u0160ection 9 provides references to other", "Section 9 provides references to other", 1),
    ],
    "2024.acl-long.851": [
        ("md", "or its negation ( In(apple, fridge))", "or its negation (\u00acIn(apple, fridge))", 1),
        ("md", "defined by the tuple S, A, , G, R, Ω, O, γ .",   # MinerU wrote the ohm sign U+2126
               r"defined by the tuple $\langle S , A , \mathcal { T } , G , R , \Omega , O , \gamma \rangle$ .", 1),
        ("md", "We also evaluate Sim-ToM (Wilf", "We also evaluate SimToM (Wilf", 1),
    ],
    "2024.emnlp-main.649": [
        ("md", "producing the token is 10−<sup>8</sup>.", "producing the token is ≈ 10<sup>−8</sup>.", 1),
        # Khmer: the vowel sign after "which" belongs to the token before it (rendered PDF: ម្បី)
        ("md", "including \u1798\u17d2\u1794, which\u17b8 appears", "including \u1798\u17d2\u1794\u17b8, which appears", 1),
    ],
    "2024.emnlp-main.914": [
        ("md", r"where $\mathcal { E }$ is the set of entities and is the set of relations",
               r"where $\mathcal { E }$ is the set of entities and $\mathcal { R }$ is the set of relations", 1),
        ("md", "and GPT-$^ { 4 , }$ obtain", "and GPT-4, obtain", 1),
        ("md", "“The Catcher in the $R y e ^ { , , , }$ is “Il Giovane Holden”", "“The Catcher in the Rye” is “Il Giovane Holden”", 1),
    ],
    "2024.emnlp-main.978": [
        ("md", "(random guessing being <sup>1</sup> = 0.14)", "(random guessing being 1/7 = 0.14)", 1),
        ("md", r"GPT-$4 , \phantom { + } ^ { 2 }$ Gemini", "GPT-4,<sup>2</sup> Gemini", 1),
        ("md", "humans and GPT-\n\n4-0613, one of", "humans and GPT-4-0613, one of", 1),
    ],
    "2020.semeval-1.186": [
        ("md", r"team $\mathbf { D U T H } _ { \mathrm { ( T C : 1 0 ) } }$ (Bairaktaris", "team DUTH(TC:10) (Bairaktaris", 1),
        # Table 6's caption is printed only inside the rotated page (cut off in the crop): add it from the PDF text layer
        ("md", "![](images/716d016f571010ed15c96979e75a0b16a8f74f58539c16e2fbcd80736bf6381c.jpg)\n\n",
               "![](images/716d016f571010ed15c96979e75a0b16a8f74f58539c16e2fbcd80736bf6381c.jpg)  \n"
               "Table 6: Technique classification F1 performance on the test set. The systems are ordered on the basis of the "
               "final ranking. Columns 1 to 14 show the performance for each of the propaganda techniques (cf. Section 2). The best "
               "score for each technique appears highlighted. (Note: We found a bug in the evaluation script after the end of the "
               "competition. The correct ranking, shown in Appendix B, does not differ substantially from above.)\n\n", 1),
    ],
}
# 2020.semeval-1.186 Table 7: its caption came out as <sub>/<sup> word fragments; replace that run with the PDF's caption
T7_START, T7_END = "<sub>fication</sub> <sub>F1performance</sub>", "<sup>s</sup>\n\n## 6 Related Work"
T7_CAPTION = ("Table 7: Technique classification F1 performance on the development set. The systems are ordered based on the "
              "final ranking on the test set (cf. Table 6), whereas the ranking is the one on the development set. Columns 1 to 14 "
              "show the performance on each class (cf. Section 2). The best score for each class is bold.")

dry = "--dry" in sys.argv
pending = {}
for paper, fixes in FIXES.items():
    d = OUT / paper / "auto"
    files = {"md": d / f"{paper}.md", "cl": d / f"{paper}_content_list.json"}
    text = {k: p.read_text(encoding="utf-8") for k, p in files.items()}
    cl = json.loads(text["cl"])
    for kind, old, new, n in fixes:
        if kind == "md":
            assert text["md"].count(old) == n, (paper, old, text["md"].count(old))
            text["md"] = text["md"].replace(old, new)
        else:                                   # content list: only inside string values
            hits = 0
            for el in cl:
                for key, val in el.items():
                    if isinstance(val, str) and old in val:
                        hits += val.count(old); el[key] = val.replace(old, new)
                    elif isinstance(val, list):
                        for i, v in enumerate(val):
                            if isinstance(v, str) and old in v:
                                hits += v.count(old); val[i] = v.replace(old, new)
            assert hits == n, (paper, old, hits)
    if paper == "2020.semeval-1.186":
        md = text["md"]
        a = md.find(T7_START); b = md.find(T7_END)
        assert md.count(T7_START) == 1 and md.count(T7_END) == 1 and 0 < a < b and b - a < 2000, (a, b)
        assert md[a - 3:a] == "  \n" and "\n\n" not in md[a:b], "garbled caption is not one paragraph under its picture"
        text["md"] = md[:a] + T7_CAPTION + md[b + len("<sup>s</sup>"):]
    pending[paper] = (files, text, cl if any(k == "cl" for k, *_ in fixes) else None)
    print(f"{paper:22} {len(fixes) + (paper == '2020.semeval-1.186'):2d} fixes ok")

if dry:
    sys.exit("dry run: nothing written")
for paper, (files, text, cl) in pending.items():
    files["md"].write_text(text["md"], encoding="utf-8")
    if cl is not None:
        files["cl"].write_text(json.dumps(cl, ensure_ascii=False, indent=4), encoding="utf-8")
print(f"written: {len(pending)} papers")
