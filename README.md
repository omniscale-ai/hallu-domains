# Hallucination Detection Across Domains: Evaluating LLM Detectors on General-Knowledge and Scientific Text

Code for the paper of the same title by Ylli Rada, Ekaterina Trofimova and Andrey Ustyuzhanin (Constructor Knowledge
Labs and Constructor University, Bremen). The evaluation sets, the runs and the converted CAP papers are in a separate
data archive on Zenodo (https://doi.org/10.5281/zenodo.25460667); see [Getting the data](#getting-the-data).
The commands for each of the paper's tables and figures are under [Checking the paper's numbers](#checking-the-papers-numbers).

The pipeline runs a large language model as a zero-shot hallucination detector. Given a source document and one
statement, the detector answers *supported*, *contradicted* or *not mentioned*. The evaluation set has a scientific
half and a general half, built from four public benchmarks (TRIVIA+ with its CovidQA part, ClimateCheck, MSumBench and
CAP) and matched on document length and label mix, so that a difference between the halves can be read as a domain
difference. Besides the plain detector, the repository holds several constructions around it (a rationale, a critic
pass, the RefChecker wrapper, reading briefs, a summary graph) and the analyses behind every number in the paper.

## What is here

| folder | contents |
|---|---|
| `src/` | the pipeline: dataset loaders, the samplers that built the evaluation sets, prompts, API clients, the run loop, scoring and reports |
| `analysis/` | the scripts that compute the paper's results from the saved runs |
| `scripts/` | the drivers that ran the paper's configurations |
| `tests/` | the test suite |

The data archive adds four folders to the repository's top folder:

| folder | contents |
|---|---|
| `items/` | the evaluation sets: statement identifiers, gold labels, strata and character counts, no text |
| `CAP/` | the 82 CAP papers the evaluation set uses, converted to Markdown (`CAP/markdown/`), with their licences, copyright notices and the changes the conversion made (`CAP/LICENSES.md`) |
| `manifest/`, `results/` | every run the paper's numbers come from: its configuration, its answer for each statement, and its tables. For the CovidQA check (Section 5.5), plain Claude Sonnet 5.5's answers also cover the 2,145 TRIVIA+ statements it compares (listed in `results/subsets/covidqa_vs_triviaplus_2145.jsonl`), with the two T2 tables it checks against |

## Names in the code

The code, the file names and the result folders use the project's working names, which differ from the paper's.

| in the code and file names | in the paper |
|---|---|
| final matched benchmark, `bandmatched_four`, `final_four`, `results/full_benchmarks_run/` | the matched evaluation set: 3,965 statements, 1,956 scientific and 2,009 general |
| big pilot, `final_bigpilot`, `BIGPILOT=1`, `results/full_final_bigpilot_runs/` | the evaluation subset: 970 statements, 479 scientific and 491 general |
| `threeclass`, `three_class_version/` | the three-class version |
| `complete_version/` | the complete version |
| arm (the `strata.arm` field of an item) | half: the scientific arm is the scientific half |
| final pilot, `final_pilot`, `PILOT=1`, `results/full_final_pilot_runs/` | the 600-statement pilot, 300 statements per half |
| mirrored pilot, `mirror_pilot`, `results/full_mirror_pilot_runs/` | an earlier 600-statement pilot, drawn from an earlier version of the matched set (`items/items_arm_*`) |
| `items/items_pilot.jsonl` | the original balanced pilot; Section 3.3's earlier check compares its ClimateCheck statements with the two 2025 draws |
| `contamination_cc2025`, `contamination_cc2025_draw2` | Section 3.3's two draws from ClimateCheck's 2025 training portion |
| `items/items_bandmatched_*`, `items/items_bandmatched_equalbands_*` | intermediate sets on the way to the matched evaluation set, which its sampler rebuilds first |

A run's identifier holds its configuration's code (`20261014T040709Z_condAN_effort_high` is a plain-detector run),
and its tables sit in a folder named after the configuration:

| code (`COND=` in the drivers) | tables folder | in the paper |
|---|---|---|
| `AN` | `raw_llm/` | plain detector |
| `ARN` | `llm_with_rationale/` | + Rationale |
| `ACN` | `llm_with_critic/` | + Rationale + Critic |
| `RC`, with `refchecker_joint5` in the folder name | `llm_with_wrapper/` | + RefChecker |
| `RC`, with `refchecker_joint5ctx` in the folder name | `llm_with_wrapper/` | + RefChecker + Statement Context |
| `BRN` | `llm_with_briefs/` | + Briefs |
| `SGD`, `summary_graph_doc` | `llm_with_summary_graph/` | + Summary Graph + Document |
| `MGN` | — | a knowledge-graph configuration (MVKG) not reported in the paper; its runs are not in the data archive |

A code without the final `N` (`A`, `AR`, `AC`, `BR`) is the same configuration with an earlier version of the prompt.
`lenient2` in a folder name marks the prompt version the paper reports; the RefChecker and summary-graph folders
leave it out. The models appear as `sonnet55` (Claude Sonnet 5.5
through the Claude Code CLI), `sonnet55api` or `sonnet55_api` (Claude Sonnet 5.5 through the Anthropic API), `opus55`
(Claude Opus 5.5) and `luna` or `gpt6_luna` (GPT-6 Luna). `effort_high`, `effort_xhigh` and `effort_medium` are the
reasoning-effort settings, and `run1` to `run3` number repeated runs of one configuration.

## Benchmark text

Neither the repository nor its data archive contains a document, claim, question, answer or summary from the
benchmarks, with one exception: the papers that CAP's answers are about, which are in the data archive. Item files carry identifiers and labels only. When a run starts, it reads the
texts from each benchmark's own release (`src/hydrate.py`) and checks every text against the committed checksums
(`items/items_bandmatched_four_text_sha256.jsonl`) before it makes a call.

A CAP answer is judged against its paper converted to Markdown, and those conversions are in the data archive. `CAP/markdown/`
holds the 82 papers the evaluation set uses, each under its own licence from the ACL Anthology: CC BY 4.0 for 70 of
them, and CC BY-NC-SA 3.0, for non-commercial use only, for 12. `CAP/LICENSES.md` lists each paper's licence, its
copyright notice and the changes the conversion made. The scripts that made the conversions are in
`scripts/cap_conversion/`.

Two short passages are also included. One is a phrase from a ClimateCheck abstract, quoted as a worked example in the
brief-writing prompt (`src/prompts/brief_evidence_user.txt`); the prompts are kept exactly as they were sent to the
models. The other is one CAP paper's appendix heading, which `src/loaders/cap_markdown.py` uses to cut that paper at
its appendix. Rows about a benchmark's statements stay under that benchmark's licence (see
`THIRD_PARTY_LICENSES.md`).

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in the keys you need
```

## Getting the data

Download the four archives (`items.zip`, `manifest.zip`, `results.zip`, `CAP.zip`) from
https://doi.org/10.5281/zenodo.25460667 and unpack them in the repository's top folder:

```bash
for f in items manifest results CAP; do unzip "$f.zip"; done     # creates items/, manifest/, results/ and CAP/
```

The analyses and most tests need these folders. `.gitignore` keeps them out of commits.

## Getting the benchmarks

A run reads each benchmark's own release and stops before any call if a text differs from the one the paper's runs
read (the committed checksums above). ClimateCheck's loader downloads it from Hugging Face. The other benchmarks go in
`data/`; run these lines from the repository's top folder:

```bash
mkdir -p data
git clone https://github.com/DISL-Lab/MSumBench.git data/msumbench/repo
git -C data/msumbench/repo checkout 6655fb57fedc182110d84304af42bc10ec6a588a
git clone https://github.com/Helsinki-NLP/shroom_cap.git data/cap/repo
git -C data/cap/repo checkout e03e1bb7f9ce7c6661baeef4d9b92daaaecb3300
```

TRIVIA+ is the file `triviaplus_dataset.parquet` from
<https://github.com/amazon-science/hallucination-benchmark-trivialplus>, placed at `data/triviaplus_dataset.parquet`.
CAP's papers need nothing more: they are in `CAP/markdown/`, from the data archive.

## Checking the paper's numbers

Each command reads only the files in this repository and the data archive and makes no API call. Run it from the repository's top folder.

| in the workshop paper | command |
|---|---|
| Section 3.3, the 2025 training portion | `python -m analysis.paired_contamination_delta --contrast sonnet55-cc2025` (the S3 rows) |
| Section 5.1 and Table 2 | `python -m analysis.domain_gap_section --tables` |
| Table 3 | `python -m analysis.source_level_gap` |
| Table 4 | `python -m analysis.document_length_section --tables` |
| Section 5.2 and Table 6 | `python -m analysis.per_label_section --tables` |
| Section 5.3, Figure 4, and the scores in Figure 5 | `python -m analysis.effect_of_constructions --tables` (Figure 4: the `h5_ba` table; `--figure` draws it) |
| Section 5.3, RefChecker's aggregation rule (post hoc) | `python -m analysis.refchecker_rule_ablation` |
| Section 5.4 | `python -m analysis.overall_model_comparison --tables` |
| Section 5.5, CovidQA's three-class accuracy | `python -m analysis.covidqa_t2_intervals --post-stratified --predictions results/predictions/predictions_20261014T040709Z_condAN_effort_high.jsonl --predictions results/predictions/predictions_20261014T042818Z_condAN_effort_high.jsonl --tables-dir results/full_benchmarks_run/raw_llm/tables_effort_high_lenient2_final_four_sonnet55_run1` |
| Section 5.5, CovidQA's two-label comparison | `python -m analysis.source_level_gap` (its last lines) |
| Table 7 | `python -m analysis.contamination_check` |
| Section 4.3, the run-to-run SDs of Claude Sonnet 5.5's constructions (600-statement pilot) | `python -m analysis.run_to_run_sd_appendix --tables` |
| Three runs: Sections 4.3, 5.1, 5.3, 5.4; the last column of Table 2; Figure 4's GPT-6 Luna bands; the SDs in Figure 5's caption | `python -m analysis.three_runs` |

Table 3 is a post hoc analysis: the domain gap for parts of the scientific half, each against TRIVIA+ reweighted to
the part's mix of gold label and length band. The costs in Figure 5 (Section 5.4) cannot be recomputed here, because
they come from the runs' API caches and logs, which are not published. Table 5 quotes statements and source documents, which this
repository does not contain; its rows are identified by the predictions files and the item files. Figures 1 to 3
describe the benchmarks, the evaluation subset and the configurations.

## Re-running a configuration

A new run's answers will be close to the paper's but not identical, because the models do not answer the same way
every time.

Before a run:

1. Do the setup above and get the benchmarks.
2. Put the API key in `.env`: `ANTHROPIC_API_KEY` for Claude Sonnet 5.5 and Claude Opus 5.5, `OPENAI_API_KEY` for
   GPT-6 Luna. Check it with `python -m src.api_check keys --model gpt-6-luna` (no cost; name the model you will run),
   then `python -m src.api_check probe --model gpt-6-luna --allow-paid --max-usd 1`, which sends six statements
   through every configuration and stops at $1.
3. Put `DRY_RUN=1` in front of a line below to see the run's names and commands without making a call.

Each line runs one configuration once. `CAP_USD` is the most the run may spend, in US dollars. When a run reaches its
cap it stops and keeps every answer so far; the same line with a higher cap continues where it stopped. The caps below
are about 1.5 times what each model's most expensive configuration cost on the evaluation subset (Section 5.4), and
four times that on the whole matched evaluation set. Use a run number that no published run uses (the lines use
`RUN=4`), because a run's report never writes over tables that already exist. A run writes its answers to
`results/predictions/` and its tables to `results/full_final_bigpilot_runs/` (whole set: `results/full_benchmarks_run/`).
The critic configuration, + Rationale + Critic, reviews the + Rationale run with the same `RUN`, so run + Rationale
first. A line without `STEPS` runs all of the model's configurations, one after another.

On the evaluation subset (970 statements):

| configuration | model | command |
|---|---|---|
| plain detector | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| plain detector | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| plain detector | Claude Opus 5.5 | `RUN=4 MODEL=claude-opus-5-5-api MODEL_SLUG=opus55api CAP_USD=30 BIGPILOT=1 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| + Rationale | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=rationale bash scripts/run_final_four_api_grid.sh` |
| + Rationale | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=rationale bash scripts/run_final_four_api_grid.sh` |
| + Rationale + Critic | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=critic bash scripts/run_final_four_api_grid.sh` |
| + Rationale + Critic | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=critic bash scripts/run_final_four_api_grid.sh` |
| + RefChecker | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=wrapper bash scripts/run_final_four_api_grid.sh` |
| + RefChecker | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=wrapper bash scripts/run_final_four_api_grid.sh` |
| + RefChecker + Statement Context | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=wrapper_claimfix bash scripts/run_final_four_api_grid.sh` |
| + RefChecker + Statement Context | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=wrapper_claimfix bash scripts/run_final_four_api_grid.sh` |
| + Briefs | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=briefs bash scripts/run_final_four_api_grid.sh` |
| + Briefs | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=briefs bash scripts/run_final_four_api_grid.sh` |
| + Summary Graph + Document | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=50 BIGPILOT=1 STEPS=summary_graph bash scripts/run_final_four_api_grid.sh` |
| + Summary Graph + Document | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=5 BIGPILOT=1 STEPS=summary_graph bash scripts/run_final_four_api_grid.sh` |

On the whole matched evaluation set (3,965 statements):

| configuration | model | command |
|---|---|---|
| plain detector | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| plain detector | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| plain detector | Claude Opus 5.5 | `RUN=4 MODEL=claude-opus-5-5-api MODEL_SLUG=opus55api CAP_USD=120 STEPS=plain bash scripts/run_final_four_api_grid.sh` |
| + Rationale | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=rationale bash scripts/run_final_four_api_grid.sh` |
| + Rationale | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=rationale bash scripts/run_final_four_api_grid.sh` |
| + Rationale + Critic | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=critic bash scripts/run_final_four_api_grid.sh` |
| + Rationale + Critic | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=critic bash scripts/run_final_four_api_grid.sh` |
| + RefChecker | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=wrapper bash scripts/run_final_four_api_grid.sh` |
| + RefChecker | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=wrapper bash scripts/run_final_four_api_grid.sh` |
| + RefChecker + Statement Context | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=wrapper_claimfix bash scripts/run_final_four_api_grid.sh` |
| + RefChecker + Statement Context | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=wrapper_claimfix bash scripts/run_final_four_api_grid.sh` |
| + Briefs | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=briefs bash scripts/run_final_four_api_grid.sh` |
| + Briefs | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=briefs bash scripts/run_final_four_api_grid.sh` |
| + Summary Graph + Document | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=200 STEPS=summary_graph bash scripts/run_final_four_api_grid.sh` |
| + Summary Graph + Document | GPT-6 Luna | `RUN=4 MODEL=gpt-6-luna MODEL_SLUG=luna CAP_USD=20 STEPS=summary_graph bash scripts/run_final_four_api_grid.sh` |

Claude Sonnet 5.5 and Claude Opus 5.5 can also run through the Claude Code CLI on a Claude subscription, with no API
key and no cost per call. Log the CLI in first. If the subscription's usage window runs out, the driver waits for it
to reset and then continues.

| configuration | model | evaluation subset | whole matched evaluation set |
|---|---|---|---|
| plain detector | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 bash scripts/run_final_benchmark.sh` |
| plain detector | Claude Opus 5.5 | `RUN=4 MODEL=claude-opus-5-5-cc SUB=effort_high MODEL_SLUG=opus55 BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-opus-5-5-cc SUB=effort_high MODEL_SLUG=opus55 bash scripts/run_final_benchmark.sh` |
| + Rationale | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_xhigh MODEL_SLUG=sonnet55 COND=ARN LABEL=effort_xhigh_rationale BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_xhigh MODEL_SLUG=sonnet55 COND=ARN LABEL=effort_xhigh_rationale bash scripts/run_final_benchmark.sh` |
| + Rationale + Critic | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_xhigh MODEL_SLUG=sonnet55 COND=ACN LABEL=effort_xhigh_critic ITEM_IDS_FROM_scientific=<scientific predictions file> ITEM_IDS_FROM_general=<general predictions file> BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_xhigh MODEL_SLUG=sonnet55 COND=ACN LABEL=effort_xhigh_critic ITEM_IDS_FROM_scientific=<scientific predictions file> ITEM_IDS_FROM_general=<general predictions file> bash scripts/run_final_benchmark.sh` |
| + RefChecker | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 COND=RC LABEL=refchecker_joint5_effort_high EXTRA="--pilot --detector refchecker --claim-format triplet --joint" BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 COND=RC LABEL=refchecker_joint5_effort_high EXTRA="--pilot --detector refchecker --claim-format triplet --joint" bash scripts/run_final_benchmark.sh` |
| + RefChecker + Statement Context | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 COND=RC LABEL=refchecker_joint5ctx_effort_high EXTRA="--pilot --detector refchecker --claim-format triplet --joint --claim-context" BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 COND=RC LABEL=refchecker_joint5ctx_effort_high EXTRA="--pilot --detector refchecker --claim-format triplet --joint --claim-context" bash scripts/run_final_benchmark.sh` |
| + Briefs | Claude Sonnet 5.5 | `RUN=4 bash scripts/run_final_bigpilot_briefs.sh` | `RUN=4 bash scripts/run_final_four_briefs.sh` |
| + Summary Graph + Document | Claude Sonnet 5.5 | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 SUMMARY_GRAPH=1 JUDGES=SGD BIGPILOT=1 bash scripts/run_final_benchmark.sh` | `RUN=4 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 SUMMARY_GRAPH=1 JUDGES=SGD bash scripts/run_final_benchmark.sh` |

On this route the critic configuration needs the two predictions files of the + Rationale run:
`results/predictions/predictions_<run id>.jsonl` for the two run ids in that run's `T9.md`. If the + Rationale run left
a statement without a verdict, name it in `SKIP_ITEMS`; the run refuses a missing verdict it was not told about. On
macOS and Linux, put `PY=.venv/bin/python` in front of the whole-set + Briefs line.


## Rebuilding the evaluation sets

The samplers in `src/` drew the item files in `items/`, each with a fixed seed, and each sampler refuses to write over
its files. `--dry-run` builds a set and runs the sampler's own checks without writing anything; it does not compare the
result with the committed file. The three-class version, the 600-statement pilot and the evaluation subset are drawn
from the committed files alone:

```bash
python -m src.sample_final_threeclass --dry-run
python -m src.sample_final_pilot --dry-run
python -m src.sample_final_bigpilot --dry-run
```

The earlier sets need the benchmark downloads above (on Windows, set `PYTHONIOENCODING=utf-8` first):
`src.sample_pilot`, `src.sample_contamination`, `src.sample_contamination_draw2 --topup-neighbour-bins`,
`src.sample_matched_arms`, `src.sample_mirror_pilot`, `src.sample_contamination_cc2026`, `src.sample_bandmatched_arms`
and `src.sample_bandmatched_equal_bands`, each with `--dry-run`. The whole matched evaluation set
(`src.sample_bandmatched_arms_four`) cannot be rebuilt from this repository, because it reads all 96 CAP papers its
candidate answers come from (82 are in the data archive) and a text extraction of them that is not published.

## Tests

```bash
python -m pytest -q -m "not slow and not dataset"
```

Most tests read the data archive's folders, so unpack it first.

## Licence

The code is released under the MIT licence (`LICENSE`). The data archive keeps the licences of the
benchmarks it comes from (`THIRD_PARTY_LICENSES.md`).
