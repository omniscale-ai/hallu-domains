"""Pictures inside a document: a CAP paper's tables and figures, sent as images in place.

A CAP paper's markdown links its tables and figures as ``![alt](images/<64 hex>.jpg)``
(``src.loaders.cap_markdown``). To a model a link is only a path it cannot open, so before a
request leaves, every such link in a message is replaced by the picture itself, as an image block at
its place in the text. A live probe settled the request shapes: Sonnet 5.5 and Opus 5.5 on the
Claude CLI route (one user message on
stdin with ``--input-format stream-json`` and base64 ``image`` blocks) and MiMo on OpenRouter ->
DeepInfra (``image_url`` parts with a base64 data URL) each read a table that existed only as a
picture.

Three rules, each enforced here or by the clients that call it:

* **Only messages that carry a link change.** ``plan`` returns ``None`` for a request with no
  link, and every text-only request is sent byte for byte as before (pinned by test).
* **The content joins the cache key.** The cache key holds the prompt template's hash, never the
  document, so without this a re-converted paper or a changed picture would be served the answer
  written about the old one. The digest of what is sent (every message's text and every picture's
  sha256, in order) is composed into the item id as ``<id>#media:<12 hex>``, the way the critic's
  first pass (``#ac:``) and the briefs (``#br:``) are, so ``cache_key`` itself is untouched.
* **A model that cannot read pictures is refused** (``ModelSpec.accepts_images``), never sent the
  text alone: a table would vanish from the document with no error.

**Picture sheets, for a host that takes only a few pictures per request.** DeepInfra
refuses a fifth picture in one MiMo request, and 100 of the final benchmark's 124 CAP answers have
more (median 8, at most 27). Such a document is not sent short: its pictures, in reading order, are
cut into ``ModelSpec.max_images_per_request`` consecutive runs and each run is pasted, unchanged
(no resizing, lossless PNG), onto one sheet, one under another, every picture inside a dark frame
whose title bar reads "Picture N" (a plain grey label was probed first: MiMo then read a
neighbouring picture's reference list for the one asked about).
Where each picture stood the text says ``[Picture N, shown on sheet S]``, and each sheet is sent at
the place of its first picture, after a line ``[Sheet S of K: Pictures A to B]``, so a marker never
points ahead to a sheet not yet shown. The cut makes the largest sheet as small as it can be, and a
sheet larger than ``ModelSpec.max_image_pixels`` is refused: the host would shrink it. A document
with no more pictures than the limit, and every request to a model without one (the Claude
routes), is planned and sent exactly as before. The layout name and every sheet's sha256 join the
digest. Note: the sheets' bytes depend on Pillow's version (its bundled label font): an upgrade that
changes them re-addresses those answers, never serves a stale one.

The pictures are read from the image root, the folder whose ``images/`` the links point into:
``CAP/markdown`` (the pinned conversion) unless ``set_image_root`` names another, e.g. the
self-contained benchmark file's folder (``src.final_benchmark``). A link that resolves to no file
stops: no document, no call.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Sequence

from src.loaders.cap_markdown import DEFAULT_MARKDOWN_DIR, IMAGE_LINK

__all__ = [
    "DOCUMENT_CACHE_CONTROL",
    "IMAGE_ROOT_ENV",
    "MediaError",
    "MediaPlan",
    "Picture",
    "SHEET_LAYOUT",
    "claude_stream_message",
    "document_cut",
    "image_root",
    "plan",
    "require_support",
    "set_image_root",
    "sheet_groups",
    "split_text",
]

#: An environment variable that names the image root, for a process started by a driver.
IMAGE_ROOT_ENV: Final[str] = "FINAL_BENCHMARK_IMAGE_ROOT"
#: The suffix a composed cache item id carries: ``<item id>#media:<12 hex>``.
MEDIA_TAG: Final[str] = "#media:"
_MEDIA_TYPES: Final[dict[str, str]] = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
#: The sheets' layout, by name. It joins the digest of a request sent on sheets, so a
#: changed layout re-addresses every answer written about the old one.
SHEET_LAYOUT: Final[str] = "sheets-v1"
_SHEET_MARGIN: Final[int] = 12           # white border around a sheet, in pixels
_SHEET_GAP: Final[int] = 32              # white space between one framed picture and the next
_SHEET_FRAME: Final[int] = 3             # the dark frame around each picture and its title bar
_SHEET_PAD: Final[int] = 6               # white space between the frame and the picture
_SHEET_LABEL_H: Final[int] = 40          # the dark title bar reading "Picture N"
_SHEET_LABEL_PX: Final[int] = 26         # the title's type size
_SHEET_DARK: Final[tuple[int, int, int]] = (34, 34, 34)

_root_lock = threading.Lock()
_root_override: Path | None = None


class MediaError(RuntimeError):
    """A picture a message links to cannot be sent: missing file, unknown type, a model that cannot
    read pictures, or a link where no document belongs. Never a verdict."""


def set_image_root(path: Path | str | None) -> None:
    """Point every later request at another image root (``None`` restores the default)."""
    global _root_override
    with _root_lock:
        _root_override = None if path is None else Path(path)


def image_root() -> Path:
    """The folder whose ``images/`` a document's links point into."""
    if _root_override is not None:
        return _root_override
    env = os.environ.get(IMAGE_ROOT_ENV)
    return Path(env) if env else DEFAULT_MARKDOWN_DIR


@dataclass(frozen=True)
class Picture:
    """One picture as it will be sent."""

    rel: str           # as linked, e.g. "images/<64 hex>.jpg"
    sha256: str
    media_type: str
    n_bytes: int
    b64: str           # the file's bytes, base64


@lru_cache(maxsize=2048)
def _read_picture(path: str, mtime_ns: int, size: int) -> tuple[str, int, str]:
    """Read once per (file, version): the modification time and size are part of the cache key, so
    a changed picture is never served from memory."""
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data), base64.b64encode(data).decode("ascii")


def _picture(rel: str, root: Path) -> Picture:
    path = root / rel
    if not path.is_file():
        raise MediaError(f"picture {rel} is not in {root} — a document whose picture cannot be "
                         f"sent is not sent at all (no document, no call)")
    media_type = _MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise MediaError(f"picture {rel}: unsupported type {path.suffix!r}")
    stat = path.stat()
    sha, n_bytes, b64 = _read_picture(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    return Picture(rel=rel, sha256=sha, media_type=media_type, n_bytes=n_bytes, b64=b64)


def split_text(text: str, root: Path | None = None) -> list[str | Picture]:
    """``text`` as ordered parts: plain text and pictures, each picture where its link stood. Adjacent
    text is merged and a whitespace-only text part is dropped (the Messages API rejects an empty text
    block); the link's own characters are not sent."""
    root = image_root() if root is None else root
    parts: list[str | Picture] = []
    pos = 0
    for match in IMAGE_LINK.finditer(text):
        parts.append(text[pos:match.start()])
        parts.append(_picture(match.group(2), root))
        pos = match.end()
    parts.append(text[pos:])
    return _merge(parts)


def _merge(parts: Sequence[str | Picture]) -> list[str | Picture]:
    """Adjacent text joined, whitespace-only text dropped (the APIs reject an empty text block)."""
    merged: list[str | Picture] = []
    for part in parts:
        if isinstance(part, str) and merged and isinstance(merged[-1], str):
            merged[-1] += part
        else:
            merged.append(part)
    return [p for p in merged if not isinstance(p, str) or p.strip()]


# ── picture sheets ─────────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _label_font() -> Any:
    from PIL import ImageFont

    font = ImageFont.load_default(size=_SHEET_LABEL_PX)
    if not isinstance(font, ImageFont.FreeTypeFont):
        raise MediaError("this Pillow has no FreeType, so a sheet's labels cannot be drawn at their "
                         "size — no sheet, no call")
    return font


def _label_width(n_pictures: int) -> int:
    """The widest label among "Picture 1" .. "Picture n", with its padding."""
    font = _label_font()
    return int(max(font.getlength(f"Picture {i}") for i in range(1, n_pictures + 1))) + 16


def _block_size(width: int, height: int, label_w: int) -> tuple[int, int]:
    """One picture's block: the picture, its padding, its title bar and its frame."""
    inner = _SHEET_FRAME + _SHEET_PAD
    return (max(width + 2 * inner, label_w + 2 * _SHEET_FRAME),
            _SHEET_FRAME + _SHEET_LABEL_H + _SHEET_PAD + height + _SHEET_PAD + _SHEET_FRAME)


def _sheet_size(sizes: Sequence[tuple[int, int]], label_w: int) -> tuple[int, int]:
    """A sheet's width and height in pixels: the framed pictures one under another."""
    blocks = [_block_size(w, h, label_w) for w, h in sizes]
    width = max(w for w, _ in blocks) + 2 * _SHEET_MARGIN
    height = sum(h for _, h in blocks) + _SHEET_GAP * (len(blocks) - 1) + 2 * _SHEET_MARGIN
    return width, height


def sheet_groups(sizes: Sequence[tuple[int, int]], n_sheets: int) -> list[range]:
    """The pictures (their ``(width, height)``, in reading order) cut into ``n_sheets`` consecutive
    runs, one per sheet, so that the largest sheet has as few pixels as it can (an exact search;
    a tie goes to the earlier cut)."""
    n = len(sizes)
    if not 1 <= n_sheets <= n:
        raise MediaError(f"{n} picture(s) cannot fill {n_sheets} sheet(s)")
    sizes = tuple(sizes)
    label_w = _label_width(n)

    def area(start: int, stop: int) -> int:
        width, height = _sheet_size(sizes[start:stop], label_w)
        return width * height

    @lru_cache(maxsize=None)
    def best(start: int, k: int) -> tuple[int, tuple[int, ...]]:
        if k == 1:
            return area(start, n), (n,)
        found: tuple[int, tuple[int, ...]] | None = None
        for cut in range(start + 1, n - k + 2):
            rest, cuts = best(cut, k - 1)
            candidate = (max(area(start, cut), rest), (cut, *cuts))
            if found is None or candidate[0] < found[0]:
                found = candidate
        assert found is not None
        return found

    _, cuts = best(0, n_sheets)
    starts = (0, *cuts[:-1])
    return [range(a, b) for a, b in zip(starts, cuts)]


def _decode(picture: Picture) -> Any:
    from PIL import Image

    img = Image.open(io.BytesIO(base64.b64decode(picture.b64)))
    img.load()
    if img.mode not in ("RGB", "L"):
        raise MediaError(f"picture {picture.rel} is {img.mode}: a sheet pastes RGB or grey pictures "
                         "only, so that every one arrives unchanged")
    return img.convert("RGB") if img.mode == "L" else img


def _picture_origin(x: int, y: int) -> tuple[int, int]:
    """Where a picture's top-left pixel lands inside a block whose corner is ``(x, y)``."""
    return x + _SHEET_FRAME + _SHEET_PAD, y + _SHEET_FRAME + _SHEET_LABEL_H + _SHEET_PAD


def _render_sheet(images: Sequence[Any], numbers: Sequence[int], label_w: int) -> bytes:
    """One sheet as PNG bytes: each picture pasted unchanged inside a dark frame whose title bar
    reads "Picture N", the framed pictures one under another."""
    from PIL import Image, ImageDraw

    width, height = _sheet_size([img.size for img in images], label_w)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    font = _label_font()
    x, y = _SHEET_MARGIN, _SHEET_MARGIN
    for number, img in zip(numbers, images):
        bw, bh = _block_size(*img.size, label_w)
        draw.rectangle([x, y, x + bw - 1, y + bh - 1], outline=_SHEET_DARK, width=_SHEET_FRAME)
        draw.rectangle([x, y, x + bw - 1, y + _SHEET_FRAME + _SHEET_LABEL_H - 1], fill=_SHEET_DARK)
        draw.text((x + _SHEET_FRAME + 8, y + _SHEET_FRAME + 6), f"Picture {number}", fill="white",
                  font=font)
        sheet.paste(img, _picture_origin(x, y))
        y += bh + _SHEET_GAP
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


def _on_sheets(parts: Sequence[str | Picture], n_sheets: int,
               max_pixels: int | None) -> tuple[tuple[str | Picture, ...], list[Picture]]:
    """One message's parts with its pictures moved onto ``n_sheets`` sheets, and the sheets."""
    pictures = [p for p in parts if isinstance(p, Picture)]
    images = [_decode(p) for p in pictures]
    sizes = [img.size for img in images]
    groups = sheet_groups(sizes, n_sheets)
    label_w = _label_width(len(pictures))
    for s, group in enumerate(groups, 1):
        width, height = _sheet_size([sizes[i] for i in group], label_w)
        if max_pixels is not None and width * height > max_pixels:
            raise MediaError(f"sheet {s} of {len(groups)} would be {width} x {height} pixels, over this "
                             f"host's {max_pixels:,}: it would be shrunk before the model reads it — "
                             "refused, never sent smaller")
    sheets = []
    for s, group in enumerate(groups, 1):
        data = _render_sheet([images[i] for i in group], [i + 1 for i in group], label_w)
        sheets.append(Picture(rel=f"sheet {s} of {len(groups)}", sha256=hashlib.sha256(data).hexdigest(),
                              media_type="image/png", n_bytes=len(data),
                              b64=base64.b64encode(data).decode("ascii")))
    sheet_of = {i: s for s, group in enumerate(groups, 1) for i in group}
    out: list[str | Picture] = []
    index = 0
    for part in parts:
        if isinstance(part, str):
            out.append(part)
            continue
        s = sheet_of[index]
        group = groups[s - 1]
        out.append(f"[Picture {index + 1}, shown on sheet {s}]")
        if index == group[0]:
            span = (f"Picture {group[0] + 1}" if len(group) == 1
                    else f"Pictures {group[0] + 1} to {group[-1] + 1}")
            out.append(f"\n[Sheet {s} of {len(groups)}: {span}]\n")
            out.append(sheets[s - 1])
        index += 1
    return tuple(_merge(out)), sheets


@dataclass(frozen=True)
class MediaPlan:
    """What a request carries once its links are pictures, and the digest that addresses it."""

    digest: str
    #: the images sent: the pictures in place, or the sheets
    n_images: int
    image_bytes: int
    #: per message: its parts, or None for a message without a link (sent unchanged)
    parts: tuple[tuple[str | Picture, ...] | None, ...]
    #: the document's pictures, and the sheets they were pasted onto (0 = in place)
    n_pictures: int = 0
    n_sheets: int = 0

    def cache_item_id(self, item_id: str) -> str:
        """The item id the cache addresses this request under. Idempotent."""
        base = item_id.split(MEDIA_TAG)[0]
        return f"{base}{MEDIA_TAG}{self.digest[:12]}"

    def openai_messages(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """``messages`` with each linked message's content as OpenAI-style parts
        (``text`` and ``image_url`` with a base64 data URL). Other messages are returned as given,
        so a system prefix already applied to them survives."""
        if len(messages) != len(self.parts):
            raise MediaError("the messages changed shape between planning and sending")
        out: list[dict[str, Any]] = []
        for message, parts in zip(messages, self.parts):
            if parts is None:
                out.append(message)
                continue
            content = [{"type": "text", "text": p} if isinstance(p, str) else
                       {"type": "image_url", "image_url": {"url": f"data:{p.media_type};base64,{p.b64}"}}
                       for p in parts]
            out.append({**message, "content": content})
        return out


def plan(messages: Sequence[dict[str, Any]], root: Path | None = None, *,
         max_images: int | None = None, max_pixels: int | None = None) -> MediaPlan | None:
    """The plan for a request, or ``None`` when no message carries a picture link.

    ``max_images`` / ``max_pixels`` are the host's limits (``ModelSpec.max_images_per_request`` /
    ``max_image_pixels``). With more pictures than ``max_images`` the pictures go on that many
    sheets; otherwise, and whenever ``max_images`` is None, the plan is the in-place one,
    digest included, exactly as before.

    Raises:
        MediaError: a link outside a user message (a system prompt never carries a document), a
            picture that cannot be read, pictures over the limit in more than one message, or a
            sheet the host would shrink.
    """
    if not any(isinstance(m.get("content"), str) and IMAGE_LINK.search(m["content"]) for m in messages):
        return None
    root = image_root() if root is None else root
    parts: list[tuple[str | Picture, ...] | None] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str) or not IMAGE_LINK.search(content):
            parts.append(None)
            continue
        if message.get("role") != "user":
            raise MediaError(f"a picture link in a {message.get('role')!r} message: only a user turn "
                             "carries a document")
        parts.append(tuple(split_text(content, root)))
    pictures = [p for ps in parts if ps for p in ps if isinstance(p, Picture)]
    material = json.dumps([[m.get("role"), m.get("content")] for m in messages], ensure_ascii=False)
    material += "\x1e" + "\n".join(p.sha256 for p in pictures)
    if max_images is None or len(pictures) <= max_images:
        return MediaPlan(digest=hashlib.sha256(material.encode("utf-8")).hexdigest(),
                         n_images=len(pictures), image_bytes=sum(p.n_bytes for p in pictures),
                         parts=tuple(parts), n_pictures=len(pictures))
    linked = [i for i, ps in enumerate(parts) if ps and any(isinstance(p, Picture) for p in ps)]
    if len(linked) != 1:
        raise MediaError(f"{len(pictures)} pictures in {len(linked)} messages, and this host takes at "
                         f"most {max_images} per request: sheets are made for one document in one "
                         "message — refused rather than sent short")
    sheet_parts, sheets = _on_sheets(parts[linked[0]], max_images, max_pixels)
    parts[linked[0]] = sheet_parts
    material += f"\x1e{SHEET_LAYOUT}\n" + "\n".join(s.sha256 for s in sheets)
    return MediaPlan(digest=hashlib.sha256(material.encode("utf-8")).hexdigest(),
                     n_images=len(sheets), image_bytes=sum(s.n_bytes for s in sheets),
                     parts=tuple(parts), n_pictures=len(pictures), n_sheets=len(sheets))


def claude_content(text: str, root: Path | None = None) -> list[dict[str, Any]]:
    """One user turn as Anthropic content blocks: ``text`` and base64 ``image`` blocks in order."""
    return [{"type": "text", "text": p} if isinstance(p, str) else
            {"type": "image", "source": {"type": "base64", "media_type": p.media_type, "data": p.b64}}
            for p in split_text(text, root)]


#: The prompt-cache mark on a document's last block. One hour, because the Claude CLI marks its own
#: parts with a one-hour lifetime and the API refuses a five-minute mark placed before a one-hour one ("a
#: ttl='1h' cache_control block must not come after a ttl='5m' cache_control block", seen in a live probe).
DOCUMENT_CACHE_CONTROL: Final[dict[str, str]] = {"type": "ephemeral", "ttl": "1h"}


def document_cut(text: str, cache_prefix: str | None) -> int:
    """Where ``text`` is split for the document's cache mark: after ``cache_prefix``, or 0 for no split.

    Moved back to the end of the prefix's last picture when only whitespace follows it, because
    :func:`split_text` drops a whitespace-only text block and the split must not change what is sent."""
    if not cache_prefix or not text.startswith(cache_prefix) or len(cache_prefix) >= len(text):
        return 0
    tail = max((m.end() for m in IMAGE_LINK.finditer(cache_prefix)), default=0)
    return len(cache_prefix) if cache_prefix[tail:].strip() else tail


def claude_stream_message(text: str, root: Path | None = None, cache_prefix: str | None = None) -> str:
    """The single stdin line ``claude -p --input-format stream-json`` reads: one user message.

    With ``cache_prefix`` (the start of ``text`` through its document), the turn is built from two
    halves split there and the document's last block carries :data:`DOCUMENT_CACHE_CONTROL`, so the next
    statement about the same document reads the document back from the prompt cache. The blocks still
    join to exactly what one turn would send."""
    cut = document_cut(text, cache_prefix)
    if cut:
        head = claude_content(text[:cut], root)
        content = head + claude_content(text[cut:], root)
        head[-1]["cache_control"] = dict(DOCUMENT_CACHE_CONTROL)
    else:
        content = claude_content(text, root)
    message = {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}
    return json.dumps(message, ensure_ascii=False) + "\n"


def require_support(spec: Any) -> None:
    """Refuse a model that cannot read pictures, rather than send it the text without them."""
    if not getattr(spec, "accepts_images", False):
        raise MediaError(
            f"{spec.key} is not registered as reading pictures (ModelSpec.accepts_images), and this "
            f"request carries a document whose tables and figures are pictures. Sending the text "
            f"alone would drop them with no error — refused. Probe the model with a picture first "
            f"and register it.")
