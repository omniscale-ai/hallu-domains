# CAP paper conversion

The Markdown versions of the CAP papers were made from the papers' PDFs (from the ACL Anthology) in four steps, and
this folder holds the scripts for them. The conversion covered 96 papers: one `.md` per paper, named like its PDF, and
a shared `images/` folder of 845 pictures. `CAP/markdown/` in this repository holds the 82 that the evaluation set
uses, with the pictures they link, byte for byte as the experiments read them (`items/cap_markdown_sha256.jsonl`).
Their licences, copyright notices and the list of changes are in `CAP/LICENSES.md`.

| file | step |
|---|---|
| `label-tables.js` | 2. table descriptions by Claude (a Claude Code workflow script) |
| `table_labels.py` | 2. hands each paper's table pictures to the describer and stores the descriptions |
| `manual_fixes/*.py` | 3. per-paper corrections of MinerU's output |
| `export_papers.py` | 4. repairs each paper and collects the finished files in one folder |
| `md_repair.py` | 4. the repair itself, run by `export_papers.py` |

## 1. MinerU

[MinerU](https://github.com/opendatalab/MinerU) 3.4.5, used unmodified, with its pipeline models
(`opendatalab/PDF-Extract-Kit-1.0`, downloaded from Hugging Face):

```bash
mineru -p <folder of PDFs> -o MinerU/output -b pipeline -m auto -f true -t false
```

- `-b pipeline`: the pipeline backend. MinerU 3.x defaults to a backend that needs a separate VLM server.
- `-m auto`: MinerU decides per document whether to read the PDF's text layer or to OCR the pages. It
  used OCR for 9 of the 96 papers.
- `-f true`: formula recognition on, so equations come out as LaTeX.
- `-t false`: table recognition off. Each table becomes its caption, a picture of the table cropped from
  the page, and its footnote. MinerU's recognised tables misread some cells (a check mark read as `V`,
  two numbers fused into one) in a way that looks like valid data, so table values are kept only in the
  pictures.

For each paper MinerU writes `<paper>.md`, `<paper>_content_list.json`, the pictures in `images/` and a
copy of the PDF, `<paper>_origin.pdf`, under `MinerU/output/<paper>/auto/`.

## 2. Table descriptions by Claude

Text search cannot see inside a table picture, so Claude Opus looked at each table picture once and wrote
a short description of it. `label-tables.js` runs one Opus agent per paper (effort medium). It runs
inside Claude Code's workflow runtime and is not a standalone program. Each agent gets its paper's
tables from `table_labels.py list`, opens every picture, and stores its descriptions with
`table_labels.py save`, which checks them and writes `<paper>_table_labels.json` beside the content list.

A description is one plain-text paragraph of about 40 to 120 words that gives:

- what the table shows or compares;
- every column header and every row label or row group, copied as printed;
- the metrics or units reported.

It never states a value from the table body, a ranking or a conclusion: the values are read from the
picture. The agent also works out each picture's real table number from all the pictures and captions,
because MinerU sometimes attaches a caption to the wrong picture, and says so when the caption above a
picture belongs to another table. A picture MinerU classed as a figure whose caption names a table is
described too. A picture that is really a figure is named "Figure N".

In the Markdown each description sits directly under its picture and is marked as Claude's:

```markdown
![Table 4](images/<sha256>.jpg)

> **Table 4 (picture only) — contents described by Claude:** ... [Open the table image](images/<sha256>.jpg) for the values.
```

373 table pictures in the 96 papers carry such a description. A separate Claude Opus pass then checked
every description against its picture, its caption and the paper's text, and the descriptions found
wrong were corrected.

## 3. Manual fixes

The scripts in `manual_fixes/` correct MinerU's raw output (the `.md`, and the content list where it
holds the same text) for a few papers, before the export. Each fix was checked against the PDF's text
layer or the rendered page. Each script asserts that the broken text occurs exactly the expected number
of times before it changes anything.

- `cap86_symbols.py`: symbols set in fonts without a Unicode mapping, which MinerU wrote as control
  codes, in five papers (♦, ϵ, ⊙, ⊘, ◇).
- `cap86_J96-1002_ahat.py`: in J96-1002 (OCR), "Â" read as "À" in three places.
- `remaining_10_text.py`: 49 text fixes in eight papers of the second batch (lost "×", "¬" and "≈" signs,
  a misread number, half an equation, footnote marks read as text, two table captions taken from the
  PDF). They were found by reading every page of those ten papers against the PDF.
- `remaining_10_semeval_symbols.py`: two legend symbols (☑, ✔) in two table captions of
  2020.semeval-1.186.

Two corrections were made by hand and have no script. In P04-1036, 35 symbols its fonts could not name
were taken from an OCR re-read (`-m ocr`) of only the affected spans. In P95-1026, its one equation,
garbled by OCR, was rewritten from the PDF page. Re-running MinerU on a paper undoes all of these.

Two late changes are not in the conversion in `CAP/markdown/`, which was taken before them: the J96-1002 fix
above (that file still reads "À"), and a description of the right-hand panel of Table 2 in
2023.acl-long.41 (MinerU had classed that picture as a figure).

## 4. Repair and export

```bash
python tools/export_papers.py MinerU/output/<paper> ... --out converted --source <folder of the PDFs> --drop-references
```

`export_papers.py` runs `md_repair.py` on each paper's raw `.md` with its content list, MinerU's copy of
the PDF and the table descriptions. It then copies the result into one folder, named exactly like the
source PDF, with every picture it links to in a shared `images/` folder. It skips a paper whose tables
are not all described, or whose PDF in `--source` has different pages or text from the one MinerU
converted. A table printed sideways on its page is turned upright in the exported picture, judged from
the PDF's text layer (two pictures, both in 2020.semeval-1.186).

`md_repair.py` changes only what it can check mechanically:

- control codes from unmapped fonts become U+FFFD;
- a table MinerU recognised as HTML is swapped for its picture;
- heading levels are set from the section numbering;
- words split or glued by lost spaces are repaired using the paper's own vocabulary, and over-escaped
  underscores are undone;
- characters dropped from ligatures (`ff`, `ffi`) are restored only where the PDF's text layer has the
  full word;
- `--drop-references` removes the reference list that the last page still shows (each PDF is cut at the
  page where the references begin). Only the last References heading and the entries under it go, and
  only if every paragraph there looks like a reference entry. This removed the list in 85 papers; the
  other 11 have no References heading;
- footnote bodies MinerU leaves out of the `.md` are recovered from the content list and added at the
  end, under "Footnotes", with their page numbers;
- last, each table description is put under its picture.

## Running the scripts

They were run from one working folder laid out as `tools/` (`md_repair.py`, `table_labels.py`,
`export_papers.py`), `MinerU/manual-fixes/` (the fix scripts) and `.claude/workflows/label-tables.js`,
with MinerU writing to `MinerU/output/`. The usage lines in the scripts and the paths in the fix scripts
are relative to that folder: run the fix scripts from it, or place the files in the same layout.

Python 3.10 or later. `table_labels.py` needs only the standard library. `md_repair.py` needs pypdfium2
for the ligature repair and skips that repair, with a warning, without it. `export_papers.py` needs
pypdfium2 and Pillow. Both come with MinerU's installation.

## Reproducibility

Re-running these steps will not reproduce the files in `CAP/markdown/` byte for byte. MinerU's output
depends on its version and model weights, and the descriptions are written by Claude, whose wording
differs between runs and model versions. The experiments therefore use the published conversion in
`CAP/markdown/` as it is.

## Known limits

The text keeps MinerU's usual losses in inline mathematics (dropped subscripts, arrows and operators),
lost hyphens and list bullets. The nine papers read by OCR can carry OCR slips. Only the ten papers of
the second batch were read page by page against their PDFs; the other 86 had a spot check of five
papers. Table values exist only in the pictures.

## Credits and licence

MinerU (https://github.com/opendatalab/MinerU), version 3.4.5, was used unmodified. It is distributed
under its own licence: https://github.com/opendatalab/MinerU/blob/master/LICENSE.md. The table
descriptions were written by Claude Opus (Anthropic). The scripts in this folder are released under the
repository's MIT licence.
