"""The summary graph configuration ("+ Summary graph + document"), tracked, for the direct API routes.

The summary graph (v2 = "v2final") is built for one statement: an extraction call reads the
document, the statement and its question and records what bears on the statement as summaries joined by
links; a judge then decides the verdict from the graph beside the document (SGD) or from the graph alone
(SGO). It first ran from the original runners in ``src/summary_graph_runners/``, on the Claude Code CLI and
OpenRouter. This package is that runner, ported to the direct API routes:

* :mod:`src.summary_graph.kit`: what the model is shown (the v2final extraction prompt read from
  its files in ``src/prompts/``, the tool, the SGD/SGO judge prompt sets incl. the lenient + list ones)
  and the checks on what comes back (the tolerant unwrapping, ``check_graph``). Byte-identical to
  ``src/summary_graph_runners/run_summary_graph_50.version_kit("v2final", lenient=...)``.
* :mod:`src.summary_graph.run`: ``python -m src.summary_graph.run``, one half of a run on the
  Anthropic API (both answer channels), OpenAI's Responses API, or OpenRouter, with up to 50 workers,
  one shared spend cap (``--max-usd``), the document cache and the final benchmark's checks.
* :mod:`src.summary_graph.report`: ``python -m src.summary_graph.report``, the committed record, the
  one-to-one cache check and both judges' tables (the final benchmark's two table sets).

The Claude Code CLI route keeps its own runner (``src/summary_graph_runners/run_summary_graph_claude_mirror.py``: the
subscription gate, the system prompt passed as a file, the seat of every leg); this package refuses it.
"""
