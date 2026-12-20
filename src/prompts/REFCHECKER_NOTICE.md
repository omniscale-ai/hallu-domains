# RefChecker — attribution for the vendored prompts in this directory

The six `refchecker_*.txt` files in this directory are **byte-verbatim copies** of prompt
strings from RefChecker. They are reproduced here under the Apache License, Version 2.0.

> RefChecker — https://github.com/amazon-science/RefChecker
> Copyright Amazon.com, Inc. or its affiliates.
> Licensed under the Apache License, Version 2.0 (the "License"); you may not use these
> files except in compliance with the License. You may obtain a copy of the License at
> http://www.apache.org/licenses/LICENSE-2.0
>
> Published as Hu et al., *"Knowledge-Centric Hallucination Detection"*, EMNLP 2024 main
> conference, pp. 6953–6975. Cite the **EMNLP** version, not the arXiv one: they carry
> different titles and different headline numbers.

**Attribution cannot live inside the prompt files themselves.** Their bytes are sent to
the model verbatim and are hashed into `prompt_sha256`, so a licence header there would
both pollute the prompt and change the hash. That is why this file exists.

## Provenance

Read from `refchecker-0.2.17-py3-none-any.whl` (PyPI, released 2025-05-16) on 2026-08-13:
the shipped wheel, **not** the main branch, which differs from it in several places.

| File in this directory | Upstream symbol | Upstream module | chars | sha256 (first 16) |
|---|---|---|---:|---|
| `refchecker_extract_triplet.txt` | `LLM_TRIPLET_EXTRACTION_PROMPT` | `extractor/extractor_prompts.py` | 2283 | `68e39a821b10828f` |
| `refchecker_extract_triplet_q.txt` | `LLM_TRIPLET_EXTRACTION_PROMPT_Q` | `extractor/extractor_prompts.py` | 2165 | `cdf78b10178b6b3d` |
| `refchecker_extract_subsentence_q.txt` | `LLM_Triplet_To_Claim_PROMPT_Q` | `extractor/extractor_prompts.py` | 6905 | `4f5ae19e1f9bc189` |
| `refchecker_check_triplet.txt` | `LLM_CHECKING_PROMPT` | `checker/checker_prompts.py` | 937 | `61d22bec3b2617f8` |
| `refchecker_check_triplet_q.txt` | `LLM_CHECKING_PROMPT_Q` | `checker/checker_prompts.py` | 1010 | `5255f3561e696928` |
| `refchecker_check_subsentence.txt` | `SUBSENTENCE_CLAIM_CHECKING_PROMPT` | `checker/checker_prompts.py` | 873 | `9639b49b283a3823` |

The `{placeholder}` names are upstream's and are deliberately not renamed
(`{input_text}`, `{q}`, `{a}`, `{reference}`, `{claim}`, `{question}`). Renaming them
would change the bytes and make "byte-verbatim" unverifiable; the renderer maps our field
names onto theirs instead.

`JOINT_CHECKING_PROMPT_Q` is **not** vendored. Joint mode is triplet-only *and*
question-only upstream (`llm_checker.py:87` uses the `_Q` template unconditionally), so
their batched prompt cannot run on ClimateCheck at all.

## Seven files here are ours, not upstream's

The table above lists exactly the files that are byte-verbatim from the wheel. The seven
below are not, and no claim of verbatim reproduction is made about them. They are
derivative works of the Apache-2.0 prompts above and are distributed under the same
licence; each is its parent plus a small, stated edit.

| File | Parent | What differs | sha256 (first 16) |
|---|---|---|---|
| `refchecker_check_triplet_joint.txt` | `JOINT_CHECKING_PROMPT_Q` (not vendored) | The authors' **own** question-removing edit, read off their `LLM_CHECKING_PROMPT_Q` -> `LLM_CHECKING_PROMPT` pair, and nothing else. Batching then runs on ClimateCheck, where every `query` is `None` | `2264e4096491aeb7` |
| `refchecker_check_triplet_context.txt` | `refchecker_check_triplet.txt` | The claim-context edit, below | `e1715b6163c9b199` |
| `refchecker_check_triplet_context_q.txt` | `refchecker_check_triplet_q.txt` | The claim-context edit, below | `9310e8f89bc30f63` |
| `refchecker_check_triplet_joint_context.txt` | `refchecker_check_triplet_joint.txt` | The claim-context edit, below | `89b749f677a611cd` |
| `refchecker_check_triplet_joint_context_q.txt` | `refchecker_check_triplet_joint.txt` | The claim-context edit, **plus** the authors' question edit re-applied (the question removal above, run backwards) | `ef29e7bd30195e89` |
| `refchecker_check_triplet_joint_context_aids.txt` | `refchecker_check_triplet_joint_context.txt` | The reading-aids edit, below | `9ee8af9127699856` |
| `refchecker_check_triplet_joint_context_aids_q.txt` | `refchecker_check_triplet_joint_context_q.txt` | The reading-aids edit, below | `5817339399a5ccde` |

**The claim-context edit, in full.** Identical in all four files, and nothing outside it
differs from the parent:

**1. The thing being checked is renamed.** Upstream calls the triplet *"the claim"*. That
works only while the triplet is the sole claim in the prompt, and this variant puts the
real claim in the same request, so the vendored wording would be asking the model to check
a claim against a claim. Throughout these four files the **fact triplet** is what gets
judged and the **claim** is the candidate text supplied as context; neither word is ever
used for the other. That touches six lines: the two opening lines, the three answer rules,
and the own-knowledge line.

**2. One sentence** appended to the opening paragraph: the fact triplet was extracted from
the claim; use the claim only to interpret it (a pronoun, an abbreviation, an implicit
subject); judge the fact triplet alone, not the rest of the claim.

In the two `_Q` files that sentence reads *"Use the claim **and the question** ONLY to
interpret…"*: on TRIVIA+ the question is context for the triplet in exactly the same way
the claim is, and neither is the thing being judged. The question-free files must not say
it. ClimateCheck has no `### Question:` block, so a sentence referring to one would point
at nothing; the pipeline leaves out an empty question block entirely for the same reason.
This is the same file-per-variant discipline upstream uses for `_Q`.

**3. Two blocks instead of one.** `### Claim:` carries the candidate and sits between
`### Reference:` and the renamed `### Fact triplet:` / `### Fact triplets:` block,
next to the triplets it explains, because a TRIVIA+ reference runs to 47,613
characters. Placeholders are renamed to match: `{triplet}` and `{claim}`, or
`[FACT_TRIPLETS]` and `[CLAIM]`.

The vendored six and the batched prompt keep upstream's vocabulary untouched, because
the batched prompt is what the plain wrapper sends, and every cached check response
depends on its hash.

The derivation is re-run byte for byte by
`tests/test_refchecker_context.py::TestThePromptFiles`, so "the diff is minimal" is a
checked property rather than a claim in a document. That test is also why no generator
script is kept.

`refchecker_check_triplet_joint_context_q.txt`'s question wording is reconstructed, not
copied. Upstream's `JOINT_CHECKING_PROMPT_Q` was never vendored here, so the question
clause and block are the question removal applied in reverse. It should match upstream's,
but that has not been checked against the wheel.

**The reading-aids edit.** Each `_aids` file is its batched claim-context parent plus
three declared edits, applied mechanically by `src/refchecker_aids.py` (`--write-prompts`)
and re-derived byte for byte by `tests/test_refchecker_aids.py`:

1. four lines after the claim-context sentence: what the two reading aids are (the
   reference brief and the summary graph) and who wrote them; that the reference is the
   authority and wins any disagreement, including an aid's statement that the reference
   is silent on something, and that an aid seeming to argue for a label is ignored; how
   to read the brief's `[BG]` / `[DOC]` lines; and how to
   read the graph (`gist`, `aliases`, `text`, undirected `members` with the direction in
   the `label`, `polarity`, `attribution`, `basis`). The `_q` file's version names the
   question; the question-free file's does not (the claim-context edit's rule);
2. a `### Reference brief:` block before `### Reference:` (where the briefs condition
   places it);
3. a `### Summary graph:` block after the reference and before `### Claim:` (where the
   summary-graph judge places it), so the claim stays next to the fact triplets.

## What is deliberately *not* used

- **RefChecker's label parser.** A forced tool call supplies the verdict, so both
  silent-`Neutral` coercion paths (the joint pad/truncate at `llm_checker.py:144-150` and
  the substring fallthrough at `:219-230`) are unreachable, not patched.
- **Their transport.** Every call goes through `src/client.py`, so the disk cache, provider
  pinning, quota pacing, the retry rules and the run manifest all still apply. Routing
  through LiteLLM would bypass every one of them.
- **The closing instruction's effect on reasoning.** All three checking prompts end
  *"DO NOT add explanations or you own reasoning to the output"*, and they run with the
  model's reasoning on. They are kept verbatim; a probe measured 334 reasoning tokens
  under a forced tool call on the first model they ran on, so the clause is not expected
  to silence its reasoning.
