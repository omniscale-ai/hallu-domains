"""Condition ``GR`` — the reference document is replaced by a structured graph.

The design (the extraction schema and prompt) is frozen. This package is the pipeline
code for it, and nothing here redesigns any of it:

    :mod:`src.graph.schema`     the tool definition, ported from the schema doc
    :mod:`src.graph.prompts`    the extraction and judgement prompt sets
    :mod:`src.graph.store`      the content-addressed graph store
    :mod:`src.graph.validate`   the structural core, and the output validator over it

The CLI that fills a store is :mod:`src.generate_graphs`, beside
:mod:`src.generate_briefs`, which is the shape this whole arm follows.
"""
