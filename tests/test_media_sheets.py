"""Picture sheets, for a host that takes only a few pictures per request (MiMo: 4).

What is pinned:
* a request with no more pictures than the limit, and every request planned without a limit (the
  Claude routes), is planned exactly as before: same parts, same digest;
* over the limit exactly ``limit`` sheets are sent, as PNG, and every picture is pasted onto its
  sheet pixel for pixel, in reading order; the text says ``[Picture N, shown on sheet S]`` where each
  picture stood, and each sheet follows the marker of its first picture;
* the cut into sheets is consecutive and makes the largest sheet as small as any cut can;
* the digest names the sheets, so another layout is another request;
* pictures over the limit in two messages, and a sheet the host would shrink, are refused;
* the OpenRouter client sends MiMo sheets and records them; a model without a limit gets every
  picture in place;
* every CAP paper of the final benchmark fits MiMo's pixel limit on its sheets.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src import media
from src.client import OpenRouterClient
from src.models import MODELS, get_model

REPO = Path(__file__).resolve().parents[1]
SIZES = [(120, 60), (90, 140), (200, 50), (60, 60), (150, 100), (80, 120), (110, 70)]


@pytest.fixture
def pictures(tmp_path: Path):
    """Seven real JPEGs (the sheets decode them), each with its own colours and marks."""
    (tmp_path / "images").mkdir()
    names = []
    for i, (w, h) in enumerate(SIZES, 1):
        img = Image.new("RGB", (w, h), ((i * 37) % 256, 255 - i * 21, (i * 53) % 256))
        for x in range(0, w, 7):
            img.putpixel((x, (x * i) % h), (0, 0, 0))
        name = f"{i:064x}"
        img.save(tmp_path / "images" / f"{name}.jpg", quality=90)
        names.append(name)
    media.set_image_root(tmp_path)
    yield names
    media.set_image_root(None)


def _doc(names: list[str]) -> str:
    return "Intro.\n\n" + "\n\nText between.\n\n".join(f"![](images/{n}.jpg)" for n in names) + "\n\nEnd."


def _messages(doc: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": f"SOURCE:\n{doc}\n\nCANDIDATE:\nan answer\n"}]


def _sheets(plan: media.MediaPlan) -> list[media.Picture]:
    return [p for ps in plan.parts if ps for p in ps if isinstance(p, media.Picture)]


# ── planning ──────────────────────────────────────────────────────────────────────────


def test_at_or_under_the_limit_the_plan_is_exactly_as_before(pictures):
    messages = _messages(_doc(pictures[:4]))
    before = media.plan(messages)
    for limit in (4, 5, None):
        after = media.plan(messages, max_images=limit, max_pixels=10)   # pixels: sheets only
        assert after.digest == before.digest and after.parts == before.parts
        assert after.n_images == after.n_pictures == 4 and after.n_sheets == 0


def test_over_the_limit_exactly_the_limit_of_sheets_is_sent(pictures):
    plan = media.plan(_messages(_doc(pictures)), max_images=4)
    sheets = _sheets(plan)
    assert (plan.n_pictures, plan.n_sheets, plan.n_images, len(sheets)) == (7, 4, 4, 4)
    assert all(s.media_type == "image/png" for s in sheets)
    assert plan.image_bytes == sum(s.n_bytes for s in sheets)
    assert plan.parts[0] is None                       # the system message is sent unchanged


def test_the_text_marks_every_picture_and_each_sheet_follows_its_first(pictures):
    plan = media.plan(_messages(_doc(pictures)), max_images=4)
    text = "".join(p if isinstance(p, str) else "<SHEET>" for p in plan.parts[1])
    marks = [(int(n), int(s)) for n, s in re.findall(r"\[Picture (\d+), shown on sheet (\d+)\]", text)]
    groups = media.sheet_groups(SIZES, 4)
    assert [n for n, _ in marks] == list(range(1, 8))
    assert all(n - 1 in groups[s - 1] for n, s in marks)
    for s, group in enumerate(groups, 1):
        span = (f"Picture {group[0] + 1}" if len(group) == 1
                else f"Pictures {group[0] + 1} to {group[-1] + 1}")
        assert f"[Picture {group[0] + 1}, shown on sheet {s}]\n[Sheet {s} of 4: {span}]\n<SHEET>" in text
    assert text.count("<SHEET>") == 4 and "images/" not in text


def test_every_picture_is_pasted_unchanged_inside_its_frame(pictures, tmp_path):
    plan = media.plan(_messages(_doc(pictures)), max_images=4)
    groups = media.sheet_groups(SIZES, 4)
    label_w = media._label_width(len(SIZES))
    for sheet, group in zip(_sheets(plan), groups):
        img = Image.open(io.BytesIO(base64.b64decode(sheet.b64)))
        assert img.format == "PNG" and img.mode == "RGB"
        assert img.size == media._sheet_size([SIZES[i] for i in group], label_w)
        y = media._SHEET_MARGIN
        for i in group:
            source = Image.open(tmp_path / "images" / f"{pictures[i]}.jpg").convert("RGB")
            x0, y0 = media._picture_origin(media._SHEET_MARGIN, y)
            assert img.crop((x0, y0, x0 + source.width, y0 + source.height)).tobytes() == source.tobytes()
            y += media._block_size(*SIZES[i], label_w)[1] + media._SHEET_GAP


def test_the_cut_is_consecutive_and_makes_the_largest_sheet_smallest():
    sizes = [(300, 900), (1200, 200), (50, 50), (800, 800), (640, 480), (1000, 100), (90, 2000), (400, 400)]
    groups = media.sheet_groups(sizes, 4)
    assert [i for g in groups for i in g] == list(range(len(sizes))) and all(len(g) for g in groups)
    label_w = media._label_width(len(sizes))

    def area(a: int, b: int) -> int:
        return math.prod(media._sheet_size(sizes[a:b], label_w))

    best = min(max(area(a, b) for a, b in zip((0, *cuts), (*cuts, len(sizes))))
               for cuts in itertools.combinations(range(1, len(sizes)), 3))
    assert max(area(g.start, g.stop) for g in groups) == best
    with pytest.raises(media.MediaError):
        media.sheet_groups(sizes[:3], 4)


def test_the_digest_names_the_sheets_and_is_stable(pictures):
    messages = _messages(_doc(pictures))
    first, again = media.plan(messages, max_images=4), media.plan(messages, max_images=4)
    assert first.digest == again.digest and first.parts == again.parts
    assert first.digest != media.plan(messages).digest                    # in place: another request
    assert first.digest != media.plan(messages, max_images=5).digest      # five sheets: another one
    assert first.cache_item_id("cap:x").startswith("cap:x#media:")


def test_pictures_over_the_limit_in_two_messages_are_refused(pictures):
    messages = [{"role": "user", "content": _doc(pictures[:3])}, {"role": "assistant", "content": "ok"},
                {"role": "user", "content": _doc(pictures[3:6])}]
    with pytest.raises(media.MediaError, match="2 messages"):
        media.plan(messages, max_images=4)
    assert media.plan(messages, max_images=6).n_sheets == 0


def test_a_sheet_the_host_would_shrink_is_refused(pictures):
    with pytest.raises(media.MediaError, match="shrunk"):
        media.plan(_messages(_doc(pictures)), max_images=4, max_pixels=1_000)


# ── the registry ──────────────────────────────────────────────────────────────────────


def test_only_mimo_has_a_picture_limit():
    limited = {key: (spec.max_images_per_request, spec.max_image_pixels) for key, spec in MODELS.items()
               if spec.max_images_per_request is not None or spec.max_image_pixels is not None}
    assert limited == {"mimo-v2-6-pro": (4, 8_000_000)}


def test_a_picture_limit_needs_a_picture_reading_model():
    with pytest.raises(ValueError):
        dataclasses.replace(get_model("mimo-v2-6-pro"), max_images_per_request=0)
    with pytest.raises(ValueError):
        dataclasses.replace(get_model("mimo-v2-6-pro"), max_image_pixels=0)
    with pytest.raises(ValueError):
        dataclasses.replace(get_model("nemotron"), max_images_per_request=4)


# ── the OpenRouter route ──────────────────────────────────────────────────────────────

_BODY = {"id": "gen-1", "provider": "DeepInfra", "model": "xiaomi/mimo-v2.6-pro",
         "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "",
                      "tool_calls": [{"type": "function", "function": {
                          "name": "submit_verdict", "arguments": '{"verdict": "supported"}'}}]}}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
_CALL = dict(prompt_condition="A", sub_condition="thinking_on", prompt_sha256="p" * 64)


class _Resp:
    status_code, ok, text = 200, True, "ok"

    def json(self) -> Any:
        return _BODY


def _post(monkeypatch) -> list[dict[str, Any]]:
    import requests

    seen: list[dict[str, Any]] = []

    def fake_post(url, headers=None, json=None, timeout=None, **kw):  # noqa: A002, ANN001
        seen.append(json)
        return _Resp()

    monkeypatch.setattr(requests, "post", fake_post)
    return seen


def _client(tmp_path: Path, spec: Any) -> OpenRouterClient:
    return OpenRouterClient(cache_dir=tmp_path / "cache", spec=spec, api_key="sk-or-test", min_interval_s=0.0)


def test_the_openrouter_client_sends_mimo_sheets_and_records_them(pictures, tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    client = _client(tmp_path, get_model("mimo-v2-6-pro"))
    result = client.call(item_id="cap:en-tst-1", messages=_messages(_doc(pictures)), **_CALL)
    urls = [p["image_url"]["url"] for p in seen[0]["messages"][1]["content"] if p["type"] == "image_url"]
    assert len(urls) == 4 and all(u.startswith("data:image/png;base64,") for u in urls)
    entry = json.loads(client._cache_path(result.cache_key).read_text(encoding="utf-8"))
    assert entry["media"] | {"image_bytes": 0, "digest": ""} == {
        "images": 4, "image_bytes": 0, "digest": "", "pictures": 7, "sheets": 4, "layout": media.SHEET_LAYOUT}
    assert "base64" not in json.dumps(entry)
    again = client.call(item_id="cap:en-tst-1", messages=_messages(_doc(pictures)), **_CALL)
    assert again.from_cache and len(seen) == 1


def test_a_model_without_a_limit_gets_every_picture_in_place(pictures, tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    spec = dataclasses.replace(get_model("mimo-v2-6-pro"), max_images_per_request=None, max_image_pixels=None)
    result = _client(tmp_path, spec).call(item_id="cap:en-tst-1", messages=_messages(_doc(pictures)), **_CALL)
    urls = [p["image_url"]["url"] for p in seen[0]["messages"][1]["content"] if p["type"] == "image_url"]
    assert len(urls) == 7 and all(u.startswith("data:image/jpeg;base64,") for u in urls)
    assert "sheets" not in json.loads(_client(tmp_path, spec)._cache_path(result.cache_key)
                                      .read_text(encoding="utf-8"))["media"]
    claude = media.claude_content(_doc(pictures))                      # the Claude route: in place
    assert sum(block["type"] == "image" for block in claude) == 7


# ── against the data ──────────────────────────────────────────────────────────────────


@pytest.mark.dataset
@pytest.mark.skipif(not (REPO / "CAP" / "markdown").is_dir(), reason="CAP's markdown is not on disk here")
def test_every_final_benchmark_cap_paper_fits_mimo_on_its_sheets():
    from src.loaders.cap_markdown import DEFAULT_MARKDOWN_DIR, load_paper

    spec = get_model("mimo-v2-6-pro")
    root = REPO / DEFAULT_MARKDOWN_DIR
    rows = [json.loads(line) for line in (REPO / "items" / "items_bandmatched_four_scientific.jsonl")
            .open(encoding="utf-8")]
    cap = [r for r in rows if r["benchmark"] == "cap"]
    counts, largest = {}, 0
    for paper in sorted({r["strata"]["paper"] for r in cap}):
        sizes = [Image.open(root / im.path).size for im in load_paper(paper, root).images]
        counts[paper] = len(sizes)
        if len(sizes) <= spec.max_images_per_request:
            continue
        label_w = media._label_width(len(sizes))
        for group in media.sheet_groups(sizes, spec.max_images_per_request):
            largest = max(largest, math.prod(media._sheet_size([sizes[i] for i in group], label_w)))
    assert sum(counts[r["strata"]["paper"]] > spec.max_images_per_request for r in cap) == 100
    assert 0 < largest <= spec.max_image_pixels
