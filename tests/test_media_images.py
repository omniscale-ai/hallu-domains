"""A CAP paper's pictures, sent in place on both routes (``src/media.py`` and the clients).

What is pinned:
* a request with no picture link is planned as ``None`` and sent byte for byte as before;
* a linked picture becomes an ``image_url`` part (OpenRouter) or a base64 ``image`` block on a
  stream-json stdin line (Claude CLI), at the place its link stood, and the link text is not sent;
* what is sent joins the cache key through the item id (``#media:``), so changed text or a changed
  picture is never served the old answer, and ``evict`` deletes exactly what ``call`` wrote;
* a model not registered as reading pictures, a link in a system prompt, and a missing picture are
  refused before any request leaves — on the billed Anthropic route too, where the models
  registered for pictures (Sonnet 5.5 / Opus 5.5 by API key) get them in place.
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src import media
from src.client import ClientError, OpenRouterClient
from src.client_claude_cli import CLAUDE_CLI_BASE_FLAGS, ClaudeCLIClient
from src.models import get_model

H1, H2 = "1" * 64, "2" * 64


@pytest.fixture
def root(tmp_path: Path):
    (tmp_path / "images").mkdir()
    for name in (H1, H2):
        (tmp_path / "images" / f"{name}.jpg").write_bytes(b"\xff\xd8\xff" + name.encode())
    media.set_image_root(tmp_path)
    yield tmp_path
    media.set_image_root(None)


def _messages(source: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": f"SOURCE:\n{source}\n\nCANDIDATE:\nan answer\n"}]


DOC = f"Intro.\n\n![Table 1](images/{H1}.jpg)  \nTable 1: caption\n\nMore.\n![](images/{H2}.jpg)\nEnd."


# ── planning ──────────────────────────────────────────────────────────────────────────

def test_a_text_only_request_has_no_plan():
    assert media.plan(_messages("plain text, no picture")) is None


def test_the_parts_keep_the_pictures_in_place_and_drop_the_link_text(root):
    parts = media.split_text(DOC)
    kinds = ["image" if isinstance(p, media.Picture) else "text" for p in parts]
    assert kinds == ["text", "image", "text", "image", "text"]
    assert parts[0] == "Intro.\n\n" and parts[-1] == "\nEnd."
    assert not any(isinstance(p, str) and "images/" in p for p in parts)
    assert parts[1].rel == f"images/{H1}.jpg" and parts[1].media_type == "image/jpeg"
    assert base64.b64decode(parts[1].b64) == b"\xff\xd8\xff" + H1.encode()


def test_the_digest_follows_the_text_and_every_pictures_bytes(root):
    first = media.plan(_messages(DOC))
    assert first is not None and first.n_images == 2
    assert media.plan(_messages(DOC)).digest == first.digest
    assert media.plan(_messages(DOC + " more")).digest != first.digest
    (root / "images" / f"{H2}.jpg").write_bytes(b"\xff\xd8\xffchanged")
    assert media.plan(_messages(DOC)).digest != first.digest


def test_the_composed_id_is_stable_and_idempotent(root):
    plan = media.plan(_messages(DOC))
    composed = plan.cache_item_id("cap:en-tst-1")
    assert composed == f"cap:en-tst-1#media:{plan.digest[:12]}"
    assert plan.cache_item_id(composed) == composed


def test_refusals_before_any_request(root):
    with pytest.raises(media.MediaError, match="only a user turn"):
        media.plan([{"role": "system", "content": DOC}])
    with pytest.raises(media.MediaError, match="no document, no call"):
        media.plan(_messages(f"x ![](images/{'3' * 64}.jpg)"))
    with pytest.raises(media.MediaError, match="not registered as reading pictures"):
        media.require_support(get_model("nemotron"))
    for key in ("claude-sonnet-5-5-cc", "claude-opus-5-5-cc", "mimo-v2-6-pro"):
        media.require_support(get_model(key))


# ── the OpenRouter route ──────────────────────────────────────────────────────────────

_BODY = {"id": "gen-1", "provider": "DeepInfra", "model": "xiaomi/mimo-v2.6-pro",
         "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "",
                      "tool_calls": [{"type": "function", "function": {
                          "name": "submit_verdict", "arguments": '{"verdict": "supported"}'}}]}}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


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


def _or_client(tmp_path: Path, key: str = "mimo-v2-6-pro") -> OpenRouterClient:
    return OpenRouterClient(cache_dir=tmp_path / "cache", spec=get_model(key), api_key="sk-or-test",
                            min_interval_s=0.0)


_CALL = dict(prompt_condition="A", sub_condition="thinking_on", prompt_sha256="p" * 64)


def test_openrouter_sends_image_url_parts_in_place(root, tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    client = _or_client(tmp_path)
    result = client.call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CALL)
    sent = seen[0]["messages"]
    assert sent[0] == {"role": "system", "content": "SYSTEM"}
    kinds = [part["type"] for part in sent[1]["content"]]
    assert kinds == ["text", "image_url", "text", "image_url", "text"]
    url = sent[1]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\xff\xd8\xff" + H1.encode()
    assert "#media:" in result.item_id
    entry = json.loads(client._cache_path(result.cache_key).read_text(encoding="utf-8"))
    assert entry["item_id"] == result.item_id and entry["media"]["images"] == 2
    assert "base64" not in json.dumps(entry)


def test_openrouter_text_only_body_is_unchanged(tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    client = _or_client(tmp_path)
    messages = _messages("plain")
    result = client.call(item_id="x:1", messages=messages, **_CALL)
    assert seen[0]["messages"] == messages and result.item_id == "x:1"
    entry = json.loads(client._cache_path(result.cache_key).read_text(encoding="utf-8"))
    assert "media" not in entry


def test_openrouter_serves_and_evicts_the_composed_entry(root, tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    client = _or_client(tmp_path)
    first = client.call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CALL)
    again = client.call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CALL)
    assert again.from_cache and again.cache_key == first.cache_key and len(seen) == 1
    other = client.call(item_id="cap:en-tst-1", messages=_messages(DOC + " edited"), **_CALL)
    assert not other.from_cache and other.cache_key != first.cache_key and len(seen) == 2
    assert client.evict(item_id="cap:en-tst-1", **_CALL) is True
    assert not client._cache_path(other.cache_key).exists()


def test_openrouter_refuses_a_model_that_cannot_read_pictures(root, tmp_path, monkeypatch):
    seen = _post(monkeypatch)
    with pytest.raises(media.MediaError):
        _or_client(tmp_path, "nemotron").call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CALL)
    assert seen == []


# ── the Claude CLI route ──────────────────────────────────────────────────────────────

def _stdout(model: str = "claude-sonnet-5-5") -> str:
    blocks = [{"type": "tool_use", "id": "t1", "name": "StructuredOutput", "input": {"verdict": "supported"}}]
    return "\n".join([
        json.dumps({"type": "assistant", "message": {"content": blocks}}),
        json.dumps({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use",
                    "structured_output": {"verdict": "supported"}, "usage": {"input_tokens": 9, "output_tokens": 3},
                    "modelUsage": {model: {"inputTokens": 9, "outputTokens": 3, "cacheReadInputTokens": 0,
                                           "cacheCreationInputTokens": 0}}}),
    ]) + "\n"


class _Done:
    def __init__(self, stdout: str) -> None:
        self.stdout, self.stderr, self.returncode = stdout, "", 0


@pytest.fixture
def cli_calls(monkeypatch):
    monkeypatch.setattr("src.client_claude_cli.shutil.which", lambda name: rf"C:\fake\{name}.EXE")
    calls: list[dict[str, Any]] = []

    def run(argv, **kwargs):
        calls.append({"argv": argv, **kwargs})
        return _Done(_stdout())

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _cli(tmp_path: Path) -> ClaudeCLIClient:
    return ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=get_model("claude-sonnet-5-5-cc"),
                           min_interval_s=0.0)


_CLI_CALL = dict(prompt_condition="A", sub_condition="effort_high", prompt_sha256="p" * 64,
                 output_config={"effort": "high"})


def test_cli_sends_one_stream_json_user_message_with_image_blocks(root, tmp_path, cli_calls):
    result = _cli(tmp_path).call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CLI_CALL)
    argv, stdin = cli_calls[0]["argv"], cli_calls[0]["input"]
    n = len(CLAUDE_CLI_BASE_FLAGS)
    assert argv[1:1 + n] == list(CLAUDE_CLI_BASE_FLAGS)
    assert argv[1 + n:3 + n] == ["--input-format", "stream-json"]
    assert stdin.endswith("\n") and stdin.count("\n") == 1
    line = json.loads(stdin)
    assert line["type"] == "user" and line["message"]["role"] == "user"
    blocks = line["message"]["content"]
    assert [b["type"] for b in blocks] == ["text", "image", "text", "image", "text"]
    assert blocks[1]["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(blocks[3]["source"]["data"]) == b"\xff\xd8\xff" + H2.encode()
    assert "SYSTEM" not in stdin and "#media:" in result.item_id


def test_cli_text_only_call_keeps_its_argv_and_plain_stdin(tmp_path, cli_calls):
    _cli(tmp_path).call(item_id="x:1", messages=_messages("plain"), **_CLI_CALL)
    assert "--input-format" not in cli_calls[0]["argv"]
    assert cli_calls[0]["input"] == "SOURCE:\nplain\n\nCANDIDATE:\nan answer\n"


def test_cli_evicts_the_composed_entry(root, tmp_path, cli_calls):
    client = _cli(tmp_path)
    result = client.call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CLI_CALL)
    assert client._cache_path(result.cache_key).exists()
    assert client.evict(item_id="cap:en-tst-1", prompt_condition="A", sub_condition="effort_high",
                        prompt_sha256="p" * 64) is True
    assert not client._cache_path(result.cache_key).exists()


def test_cli_refuses_a_model_not_registered_for_pictures(root, tmp_path, cli_calls):
    client = ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=get_model("claude-sonnet-5-cc"),
                             min_interval_s=0.0)
    with pytest.raises(media.MediaError):
        client.call(item_id="cap:en-tst-1", messages=_messages(DOC), **_CLI_CALL)
    assert cli_calls == []


def test_the_billed_anthropic_route_refuses_pictures_to_a_model_that_cannot_read_them(root, tmp_path):
    """The Anthropic API route sends pictures in place to a model registered for
    them (Sonnet 5.5 / Opus 5.5 by API key). ``claude-sonnet-5`` is not, so it is still refused
    before any request — by the same ``accepts_images`` gate every route uses, not by a
    route-wide "text only" refusal."""
    from src.client_anthropic import AnthropicClient

    client = AnthropicClient(cache_dir=tmp_path / "cache", spec=get_model("claude-sonnet-5"),
                             api_key="sk-ant-test", min_interval_s=0.0)
    with pytest.raises(media.MediaError, match="accepts_images"):
        client.call(item_id="cap:en-tst-1", messages=_messages(DOC), prompt_condition="A",
                    sub_condition="direct", prompt_sha256="p" * 64)


def test_a_media_error_is_not_a_client_error():
    """It must stop a run (a per-item ClientError would become a failure row and move on)."""
    assert not issubclass(media.MediaError, ClientError)


# ── the document cache on the Claude CLI ───────────────────────────────────────────────

_MARK = {"type": "ephemeral", "ttl": "1h"}


def test_cli_marks_the_document_for_the_prompt_cache(tmp_path, cli_calls):
    prefix = "SOURCE:\nplain document\n\n"
    _cli(tmp_path).call(item_id="x:1", messages=_messages("plain document"), cache_prefix=prefix, **_CLI_CALL)
    argv, stdin = cli_calls[0]["argv"], cli_calls[0]["input"]
    n = len(CLAUDE_CLI_BASE_FLAGS)
    assert argv[1 + n:3 + n] == ["--input-format", "stream-json"]
    blocks = json.loads(stdin)["message"]["content"]
    assert blocks == [{"type": "text", "text": prefix, "cache_control": _MARK},
                      {"type": "text", "text": "CANDIDATE:\nan answer\n"}]
    # the text sent is exactly the one turn it always was
    assert "".join(b["text"] for b in blocks) == _messages("plain document")[1]["content"]


def test_cli_the_document_mark_keeps_the_cache_key(tmp_path, cli_calls):
    client = _cli(tmp_path)
    plain = client.call(item_id="x:1", messages=_messages("plain document"), **_CLI_CALL)
    marked = client.call(item_id="x:1", messages=_messages("plain document"),
                         cache_prefix="SOURCE:\nplain document\n\n", **_CLI_CALL)
    assert marked.cache_key == plain.cache_key and marked.from_cache and len(cli_calls) == 1


def test_cli_a_prefix_that_is_not_the_turns_start_changes_nothing(tmp_path, cli_calls):
    _cli(tmp_path).call(item_id="x:1", messages=_messages("plain"), cache_prefix="another text", **_CLI_CALL)
    assert "--input-format" not in cli_calls[0]["argv"]
    assert cli_calls[0]["input"] == "SOURCE:\nplain\n\nCANDIDATE:\nan answer\n"


def test_cli_marks_the_last_block_of_a_document_with_pictures(root, tmp_path, cli_calls):
    _cli(tmp_path).call(item_id="cap:en-tst-1", messages=_messages(DOC), cache_prefix=f"SOURCE:\n{DOC}\n\n",
                        **_CLI_CALL)
    marked = json.loads(cli_calls[0]["input"])["message"]["content"]
    assert [b["type"] for b in marked] == ["text", "image", "text", "image", "text", "text"]
    assert [i for i, b in enumerate(marked) if "cache_control" in b] == [4]
    assert marked[4]["text"] == "\nEnd.\n\n" and marked[5]["text"] == "CANDIDATE:\nan answer\n"
    # the same pictures and the same text as the unmarked turn
    whole = json.loads(media.claude_stream_message(_messages(DOC)[1]["content"]))["message"]["content"]
    assert [b.get("source") for b in marked if b["type"] == "image"] == \
           [b.get("source") for b in whole if b["type"] == "image"]
    assert "".join(b.get("text", "") for b in marked) == "".join(b.get("text", "") for b in whole)


def test_a_document_ending_in_a_picture_is_marked_on_the_picture(root):
    """split_text drops a whitespace-only text block, so the split moves back to the picture and the turn
    sent is block for block the unmarked one."""
    doc = f"Intro.\n![](images/{H1}.jpg)"
    text, prefix = f"SOURCE:\n{doc}\n\nCANDIDATE:\nx\n", f"SOURCE:\n{doc}\n\n"
    assert media.document_cut(text, prefix) == len(f"SOURCE:\n{doc}")
    marked = json.loads(media.claude_stream_message(text, cache_prefix=prefix))["message"]["content"]
    whole = json.loads(media.claude_stream_message(text))["message"]["content"]
    assert [b["type"] for b in marked] == ["text", "image", "text"] and marked[1]["cache_control"] == _MARK
    assert [{k: v for k, v in b.items() if k != "cache_control"} for b in marked] == whole
