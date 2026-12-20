"""Fixtures for the condition-GR tests: a minimal valid graph, its source sentence, and a hydrated item.

``tiny_graph`` is the base every deliberately broken graph is derived from; ``item`` builds the item shape
``src/hydrate.py`` produces.
"""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def tiny_graph() -> dict[str, Any]:
    """A minimal, wholly valid graph: the base every broken fixture is derived from."""
    return {
        "concepts": [
            {"id": "c1", "name": "sea ice extent", "kind": "measure"},
            {"id": "c2", "name": "Arctic warming", "kind": "process"},
        ],
        "links": [
            {
                "id": "l1",
                "members": ["c1", "c2"],
                "label": "reduces sea ice extent",
                "polarity": "asserted",
                "attribution": "finding",
                "rationale": {
                    "basis": "stated",
                    "passage": "Arctic warming reduces sea ice extent.",
                },
            },
        ],
    }


@pytest.fixture
def tiny_source() -> str:
    return "Arctic warming reduces sea ice extent across the study period."


def item(item_id: str = "climatecheck:test:claim0001:abs0000001", *,
         evidence: str = "some source document text",
         candidate: str = "some candidate claim",
         query: str | None = None,
         benchmark: str = "climatecheck") -> dict[str, Any]:
    """A hydrated item, the shape ``src/hydrate.py`` produces."""
    return {
        "item_id": item_id, "benchmark": benchmark, "evidence": evidence,
        "candidate": candidate, "query": query, "cluster_id": "c", "strata": {},
        "gold_3class": "supported", "gold_binary": 0,
    }
