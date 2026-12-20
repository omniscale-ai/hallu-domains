"""Summary graph version 2 probe: no segments, provenance written inline in each summary.

Same three OG-pilot items, same pipeline client, cache, judges' arm and pricing rule as the
version 1 probe, whose shared helpers (probe_summary_graph.py in this package) are imported.

    python -m src.summary_graph_runners.probe_summary_graph_v2 --gen-sub effort_high --dry-run
    python -m src.summary_graph_runners.probe_summary_graph_v2 --gen-sub effort_high     # 9 calls
    python -m src.summary_graph_runners.probe_summary_graph_v2 --gen-sub effort_medium   # 9 calls

Judges: condition A's system prompt with the receive block swapped and a reading block
appended (as in v1), the reading block rewritten for v2's shape. Both at effort_high.

Full-run projection (the rule used for v1 in this probe series): every generation call is
priced with the shared prompt prefix read from cache, plus one graph + document judge call,
times the 3,730 statements of the matched arms.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from typing import Any

from src.summary_graph_runners.probe_summary_graph import (
    A_RECEIVE, CACHE, ITEMS, MODEL, PROMPTS, RATES, CACHE_READ_FACTOR, ROOT, SGD_RECEIVE,
    SGO_RECEIVE, VERDICT_WORDS, _count, entry_for, load_items, price_entry, raw_sonnet_verdicts,
    render_extraction, sha256, use_system_prompt_file,
)
from src.client import ClientError, DailyQuotaExhausted
from src.summary_graph import kit as _kit
from src.graph.prompts import GraphDocJudgePromptSet, GraphJudgePromptSet
from src.models import get_model
from src.parse import tool_input_of, was_truncated
from src.run import _account_label, _call_with_truncation_retry, _client_for, _response_tool_name

SCHEMA = _kit.SCHEMA   # src/prompts/summary_graph_v2_schema.json
RESULT_KEY = "summary_graph"
MAX_EMPTY_RETRIES = 2
N_TARGET = 3730     # statements in the two matched arms

#: Rule 7 of the v2 prompt. Measured here, never used to reject a graph.
RULE7 = {"summaries": 8, "links": 12, "gist": 80, "text": 400, "label": 60}
RULE7_TEXT = ("AT MOST 8 summaries and 12 links",
              "a `gist` about 80 characters, a summary `text` about 400, a `label` about 60")

def sentences(text: str) -> int:
    """Approximate: a boundary is . ! or ? followed by space and a capital letter."""
    return len([x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", (text or "").strip()) if x])


def copied_share(texts: list[str], document: str, n: int = 8) -> float:
    """Share of summary words inside a run of >= n consecutive words also in the document."""
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731
    d = tok(document)
    grams = {tuple(d[i:i + n]) for i in range(len(d) - n + 1)}
    covered = total = 0
    for t in texts:
        w = tok(t)
        hit = [False] * len(w)
        for i in range(len(w) - n + 1):
            if tuple(w[i:i + n]) in grams:
                hit[i:i + n] = [True] * n
        covered += sum(hit)
        total += len(w)
    return covered / total if total else 0.0


def envelope_schema(graph: dict[str, Any]) -> dict[str, Any]:
    """The schema sent: `graph` accepted however the model wraps it.

    At medium effort the model often sends a complete graph in the wrong wrapper -- wrapped
    twice, under the CLI's `$PARAMETER_NAME` placeholder, or as the literal template fill
    {"$PARAMETER_NAME": "summary_graph", "$PARAMETER_VALUE": graph} -- and a strict schema
    makes the CLI send it back for a full rewrite. So: one entry carries the graph, itself or
    inside one extra `summary_graph` layer; at most one other entry, and only text. A mistake
    inside the graph (a wrong value, an unlisted field) is still rejected.
    Built in code from the doc's single graph block, so the graph is written down once."""
    wrapped = {"type": "object", "properties": {RESULT_KEY: graph}, "required": [RESULT_KEY],
               "additionalProperties": False}
    return {"type": "object", "properties": {RESULT_KEY: {"anyOf": [graph, wrapped]}},
            "additionalProperties": {"anyOf": [graph, wrapped, {"type": "string"}]},
            "minProperties": 1, "maxProperties": 2}


def graph_part(schema: dict[str, Any]) -> dict[str, Any]:
    """The graph object's own schema, from a sent schema of either form."""
    top = schema["properties"][RESULT_KEY]
    return top["anyOf"][0] if "anyOf" in top else top


def unwrap_envelope(payload: Any) -> tuple[Any, str]:
    """The graph out of however the model wrapped it, and the name of that wrapping.
    Exactly one entry may carry the graph (itself, or inside one extra `summary_graph`
    layer); any other entry may only be text. Anything else is unusable."""
    if not isinstance(payload, dict) or not 1 <= len(payload) <= 2:
        return None, "unusable"
    graphs, texts = [], []
    for key, value in payload.items():
        twice = isinstance(value, dict) and set(value) == {RESULT_KEY}
        inner = value[RESULT_KEY] if twice else value
        if isinstance(inner, dict):
            graphs.append((key, inner, twice))
        elif isinstance(value, str):
            texts.append(key)
        else:
            return None, "unusable"
    if len(graphs) != 1:
        return None, "unusable"
    key, graph, twice = graphs[0]
    shape = ("plain" if key == RESULT_KEY else f"key {key!r}") + (" + wrapped twice" if twice else "")
    return graph, shape + (f" + text {texts}" if texts else "")


def extraction_prompts() -> tuple[str, str, str, str]:
    """(system, user template, query block template, prompt_sha256): the v2 extraction prompt, read from its files
    in src/prompts/ by src/summary_graph/kit.py (the same reader the API-route runner uses)."""
    try:
        return _kit.extraction_prompts()
    except _kit.KitError as exc:
        raise SystemExit(str(exc)) from exc


READING_COMMON = """
Reading the SOURCE_GRAPH:
  - It was built by an assistant that was shown the source document together
    with the CANDIDATE and the QUERY, and told to record only what the document
    says that bears on the CANDIDATE, in any direction: what would support it,
    what would contradict it, and what qualifies it. It was forbidden to decide
    the verdict and records none.
  - `summaries` are those parts of the document, each gathered into one node
    with a short `gist`, any `aliases` the document uses for it, and a `text`
    summarizing what the document says about it. The text says, in its own
    wording, who is speaking for each point -- the document itself, a work it
    cites, a person or body it quotes, or a view it reports without saying
    whose -- and what kind of statement each point is: a result, prior work
    cited as background, an untested expectation, an interpretation or caveat,
    or a description of what was done. A CANDIDATE that states as fact what the
    document only reports someone else saying, or reports an expectation as an
    established result, is not saying what the document said.
  - `links` join two summaries. They are undirected, so a link's `label`
    carries the direction in words. `polarity` decides what a link means.
    `asserted` = the document states the relationship holds. `negated` = the
    document states it does NOT hold; that is a stated finding and it is
    grounds for contradicted, never for not_mentioned. `ambiguous` = the
    document raises the relationship and declines to settle it, which is the
    document's position rather than the graph author's confidence.
    `attribution` says what kind of statement the link is: `finding`,
    `background`, `expectation`, `speculation` or `procedure`, as above.
"""

READING_SGD = """  - `basis: stated` means a link can be read directly off the document;
    `basis: inferred` means the graph author combined separate statements. An
    inferred link is the graph author's step, not the document's words, so check
    it against the SOURCE before relying on it.
  - The graph may be incomplete, and its incompleteness means nothing. Silence
    is a property of the SOURCE and of nothing else: before answering
    not_mentioned, satisfy yourself that the SOURCE itself does not carry the
    content, and never infer an absence from the graph.
  - Where the graph and the SOURCE appear to disagree, the SOURCE wins.
"""

READING_SGO = """  - `basis: stated` means a link can be read directly off the document;
    `basis: inferred` means the graph author combined separate statements. An
    inferred link is still about the document, but the step is the graph
    author's, so weigh it as such.
  - The graph was built to hold every part of the document that bears on the
    CANDIDATE, and you will not see the document, so an absence in the graph is
    the SOURCE's silence. If nothing in the graph carries the specific content
    the CANDIDATE asserts, and nothing is incompatible with it, the verdict is
    not_mentioned.
"""


#: The judges on the lenient + list prompt. The base is condition AN's system prompt in place of condition A's,
#: with the same receive blocks and graph-reading guidance, and these three declared edits where the guidance
#: restated the original prompt's strict reading. The original judges are kept
#: unchanged (`judge_prompts()`); the runners pick the lenient ones on the final benchmark and its pilot.
LENIENT_READING_EDITS: dict[str, tuple[str, str]] = {
    # The rule this sentence stood for now lives in the lenient prompt's own guidance
    # ("Match the CANDIDATE to whose point it is", condition_an_system.txt), which these judges carry word for word;
    # here it becomes a pointer, so the rule is stated once
    "common": ("    or a description of what was done. A CANDIDATE that states as fact what the\n"
               "    document only reports someone else saying, or reports an expectation as an\n"
               "    established result, is not saying what the document said.\n",
               "    or a description of what was done. Use who is speaking for each point to\n"
               "    apply the rule above: match the CANDIDATE to whose point it is.\n"),
    "SGD": ("    not_mentioned, satisfy yourself that the SOURCE itself does not carry the\n"
            "    content, and never infer an absence from the graph.\n",
            "    not_mentioned, satisfy yourself that the SOURCE itself gives no evidence\n"
            "    either way on the central claim, and never infer an absence from the graph.\n"),
    "SGO": ("    the SOURCE's silence. If nothing in the graph carries the specific content\n"
            "    the CANDIDATE asserts, and nothing is incompatible with it, the verdict is\n"
            "    not_mentioned.\n",
            "    the SOURCE's silence. If nothing in the graph gives evidence either way on\n"
            "    the central claim, the verdict is not_mentioned.\n"),
}


def _edited(text: str, key: str) -> str:
    old, new = LENIENT_READING_EDITS[key]
    if text.count(old) != 1:
        raise SystemExit(f"the {key} graph-reading text no longer holds the sentence its lenient edit replaces")
    return text.replace(old, new)


def judge_prompts(lenient: bool = False) -> tuple[GraphDocJudgePromptSet, GraphJudgePromptSet]:
    """The two judges' prompt sets. ``lenient`` builds them on the lenient + list prompt (AN)."""
    base = (PROMPTS / ("condition_an_system.txt" if lenient else "condition_a_system.txt")).read_text(encoding="utf-8")
    if base.count(A_RECEIVE) != 1:
        raise SystemExit("the base prompt's receive block not found verbatim")
    tail = base.split(A_RECEIVE, 1)[1]
    common, sgd, sgo = READING_COMMON, READING_SGD, READING_SGO
    if lenient:
        common, sgd, sgo = _edited(common, "common"), _edited(sgd, "SGD"), _edited(sgo, "SGO")

    def derive(receive: str, reading: str) -> str:
        text = base.replace(A_RECEIVE, receive) + common + reading
        assert tail in text, "the base prompt's verdicts and guidance must survive verbatim"
        return text

    return (GraphDocJudgePromptSet(derive(SGD_RECEIVE, sgd),
                                   (PROMPTS / "condition_gf_user.txt").read_text(encoding="utf-8")),
            GraphJudgePromptSet(derive(SGO_RECEIVE, sgo),
                                (PROMPTS / "condition_gr_user.txt").read_text(encoding="utf-8")))


def check_graph(graph: dict[str, Any], schema: dict[str, Any], document: str) -> dict[str, Any]:
    """A reporter, never a repair. Rule 7 overruns are measurements, not problems."""
    P = graph_part(schema)["properties"]
    SP, LP = P["summaries"]["items"]["properties"], P["links"]["items"]["properties"]
    sums, links = graph.get("summaries") or [], graph.get("links") or []
    problems, overruns = [], []

    def over(where: str, value: Any, limit: int) -> None:
        if isinstance(value, str) and len(value) > limit:
            overruns.append(f"{where}: {len(value)} chars > {limit}")

    for what in ("summaries", "links"):
        n = len(sums if what == "summaries" else links)
        if n > RULE7[what]:
            overruns.append(f"{n} {what} > {RULE7[what]}")
    ids = set()
    for s in sums:
        sid = s.get("id", "?")
        ids.add(sid)
        over(f"{sid}.gist", s.get("gist"), RULE7["gist"])
        if "text" in RULE7:
            over(f"{sid}.text", s.get("text"), RULE7["text"])
        if set(s) - set(SP):
            problems.append(f"{sid}: unexpected keys {sorted(set(s) - set(SP))}")
    for ln in links:
        lid, m = ln.get("id", "?"), ln.get("members") or []
        over(f"{lid}.label", ln.get("label"), RULE7["label"])
        if set(ln) - set(LP):
            problems.append(f"{lid}: unexpected keys {sorted(set(ln) - set(LP))}")
        if len(m) != 2 or m[0] == m[1]:
            problems.append(f"{lid}: members {m}")
        problems += [f"{lid}: dangling member {x}" for x in m if x not in ids]
    texts = [(s.get("id"), s.get("gist", "")) for s in sums] + \
            [(s.get("id"), s.get("text", "")) for s in sums] + \
            [(ln.get("id"), ln.get("label", "")) for ln in links]
    words = sum(len((s.get("text") or "").split()) for s in sums)
    return {
        "n_summaries": len(sums), "n_links": len(links), "text_words": words,
        "text_chars": [len(s.get("text") or "") for s in sums],
        "text_sentences": [sentences(s.get("text")) for s in sums],
        "copied_share": round(copied_share([s.get("text") or "" for s in sums], document), 3),
        "polarity": dict(sorted(_count(ln.get("polarity") for ln in links).items())),
        "link_attribution": dict(sorted(_count(ln.get("attribution") for ln in links).items())),
        "link_basis": dict(sorted(_count((ln.get("rationale") or {}).get("basis") for ln in links).items())),
        "verdict_word_hits": [f"{w}: {m.group(0)!r}" for w, t in texts
                              for m in [VERDICT_WORDS.search(t or "")] if m],
        "problems": problems, "rule7_overruns": overruns,
    }


def generate(client, sub, tool, prompts, item) -> tuple[dict[str, Any], Any]:
    system, user, qb, psha = prompts
    messages = render_extraction(system, user, qb, document=item["evidence"],
                                 claim=item["candidate"], query=item.get("query"))
    shared = dict(item_id=f"{item['item_id']}#sg2:extract", prompt_condition="SG2",
                  sub_condition=sub.name, prompt_sha256=psha,
                  system_prefix=sub.system_prefix, tool_choice=sub.tool_choice)
    kwargs = {**shared, "messages": messages, "max_tokens": sub.max_tokens,
              "reasoning": sub.reasoning, "omit_reasoning": sub.reasoning is None,
              "extra_body": sub.extra_body or None, "tool": tool, **sub.call_kwargs()}
    for attempt in range(MAX_EMPTY_RETRIES + 1):
        result = client.call(**kwargs)
        payload, _ = tool_input_of(result.body, _response_tool_name(client.spec, tool))
        graph, _shape = unwrap_envelope(payload)
        if not was_truncated(result.body) and isinstance(graph, dict) and graph.get("summaries"):
            return graph, result
        print(f"    no usable graph (attempt {attempt + 1}) -- evicting and re-calling")
        client.evict(**shared, tool=tool)
    raise ClientError(f"{item['item_id']}: no usable summary graph after "
                      f"{MAX_EMPTY_RETRIES} retries -- a failure, never an empty graph")


def warm_price(entry: dict[str, Any], prefix: int) -> float:
    """An extraction call priced as if its shared prompt prefix were read from cache."""
    rate_in, rate_out = RATES[entry["model"]]
    p = price_entry(entry)
    cached = min(prefix, p["in"])
    return (p["in"] - cached) * rate_in + cached * rate_in * CACHE_READ_FACTOR + p["out"] * rate_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen-sub", required=True, choices=["effort_high", "effort_medium"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    spec = get_model(MODEL)
    gen_sub, judge_sub = spec.sub(args.gen_sub), spec.sub("effort_high")
    store = ROOT / f"results/graphs/graphs_summaryprobe_v2_pilot3_sonnet5_{args.gen_sub}.jsonl"
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    tool = {"type": "function", "function": {
        "name": "submit_summary_graph_v2",
        "description": ("Record the parts of the supplied document that bear on the supplied "
                        "statement as a summary graph. Do not decide whether the statement is true."),
        "parameters": schema}}
    prompts = extraction_prompts()
    sgd, sgo = judge_prompts()
    items = load_items()
    baseline = raw_sonnet_verdicts()
    print(f"SUMMARY GRAPH v2 · model {MODEL} · extraction {args.gen_sub} · both judges effort_high")
    print(f"extraction prompt sha {prompts[3][:12]}  system {len(prompts[0]):,} ch  "
          f"schema {len(json.dumps(schema, separators=(',', ':'))):,} ch compact")
    print(f"judge SGD sha {sgd.prompt_sha256[:12]}  |  judge SGO sha {sgo.prompt_sha256[:12]}")
    if args.dry_run:
        print("dry run -- no call made")
        return 0

    from src.client_claude_cli import (assert_usable_subscription, claude_auth_status,
                                       resolve_claude_binary)
    auth = claude_auth_status(resolve_claude_binary())
    for w in assert_usable_subscription(auth):
        print(f"  ⚠️ {w}")
    cli_auth = {k: auth.get(k) for k in ("email", "subscriptionType", "orgName") if auth and auth.get(k)}
    print(f"account {cli_auth.get('email')} · plan {cli_auth.get('subscriptionType')}")
    client = _client_for(spec, cache_dir=CACHE, daily_budget=None,
                         account_label=_account_label(cli_auth))
    use_system_prompt_file(client)

    records, calls = [], []
    try:
        for it in items:
            iid = it["item_id"]
            print(f"\n{iid}  gold {it['gold_3class']}")
            graph, gres = generate(client, gen_sub, tool, prompts, it)
            calls.append((iid, "extract", entry_for(CACHE, gres.cache_key), gres.from_cache))
            gjson = json.dumps(graph, indent=2, ensure_ascii=False)
            fp = sha256(gjson)[:12]
            report = check_graph(graph, schema, it["evidence"])
            print(f"  graph {fp}: {report['n_summaries']} summaries, {report['n_links']} links, "
                  f"{report['text_words']} words of summary text, {len(gjson):,} ch")
            verdicts = {}
            for name, pset in (("SGD", sgd), ("SGO", sgo)):
                kw = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
                if name == "SGD":
                    kw["evidence"] = it["evidence"]
                res, parsed, _ = _call_with_truncation_retry(
                    client, item_id=f"{iid}#sg2:{fp}", messages=pset.render(**kw),
                    condition=f"{name}2", sub_condition=judge_sub.name,
                    prompt_sha256=pset.prompt_sha256, sub=judge_sub)
                verdicts[name] = parsed.verdict or f"FAILED:{parsed.failure_kind or parsed.status}"
                calls.append((iid, name, entry_for(CACHE, res.cache_key), res.from_cache))
                print(f"  {name}: {verdicts[name]}")
            records.append({"item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                            "raw_sonnet": baseline[iid], "verdicts": verdicts, "graph_fp": fp,
                            "graph_chars": len(gjson), "check": report, "graph": graph,
                            "version": 2, "variant": "base", "extract_prompt_sha": prompts[3], "model": MODEL,
                            "sub": args.gen_sub, "judge_sub": judge_sub.name})
    except DailyQuotaExhausted as exc:
        print(f"\n⛔ stopped cleanly on a spent usage window: {exc}\n   re-run the same "
              f"command after the reset; finished calls are served from {CACHE.name}/")

    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== VERDICTS  (raw Sonnet got every one of these wrong, three times) ===")
    for r in records:
        mark = lambda v: v + (" ✓" if v == r["gold"] else "")  # noqa: E731
        print(f"{r['item_id']:42s} gold {r['gold']:14s} graph+doc {mark(r['verdicts']['SGD']):16s} "
              f"graph only {mark(r['verdicts']['SGO'])}")

    print("\n=== GRAPHS ===")
    for r in records:
        c = r["check"]
        print(f"{r['item_id']}: {c['n_summaries']} summaries · {c['n_links']} links · "
              f"{c['text_words']} words · text chars {c['text_chars']} · sentences {c['text_sentences']} · "
              f"copied {c['copied_share']:.0%} · {r['graph_chars']:,} ch")
        print(f"  polarity {c['polarity']}  attribution {c['link_attribution']}  basis {c['link_basis']}")
        print(f"  verdict-word hits {c['verdict_word_hits'] or 'none'}")
        print(f"  structural problems {c['problems'] or 'none'}")
        print(f"  over rule 7 (measured, not enforced) {c['rule7_overruns'] or 'none'}")

    print("\n=== COST (cache reads 0.1x, no 2x write) ===")
    print(f"{'item':42s} {'call':8s} {'turns':>5s} {'in tok':>8s} {'read':>8s} {'out tok':>8s} {'$':>8s}")
    by_call: dict[str, list] = defaultdict(list)
    for iid, name, entry, cached in calls:
        p = price_entry(entry)
        by_call[name].append((entry, p))
        flag = "  ⚠️ looped" if (p["turns"] or 0) > 2 else ""
        print(f"{iid:42s} {name:8s} {p['turns'] or 0:5d} {p['in']:8,d} {p['read']:8,d} "
              f"{p['out']:8,d} {p['usd']:8.4f}{flag}{'  (cache)' if cached else ''}")
    ext = by_call["extract"]
    if ext and by_call["SGD"]:
        prefix = max(p["read"] for _, p in ext)
        gen = sum(warm_price(e, prefix) for e, _ in ext) / len(ext)
        judge = sum(p["usd"] for _, p in by_call["SGD"]) / len(by_call["SGD"])
        out = sum(p["out"] for _, p in ext) / len(ext)
        print(f"\n  generation, mean output {out:,.0f} tok · per graph with the {prefix:,}-token "
              f"prefix cached ${gen:.4f}")
        print(f"  judge graph + document, mean ${judge:.4f}")
        print(f"  FULL RUN ({N_TARGET:,} statements): generation ${gen * N_TARGET:,.0f} + judge "
              f"${judge * N_TARGET:,.0f} = ${(gen + judge) * N_TARGET:,.0f}")
    print(f"\ngraphs written to {store.relative_to(ROOT)} (gitignored)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
