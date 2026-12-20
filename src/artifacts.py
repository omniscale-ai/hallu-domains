"""Reading and writing the frozen artifacts — item files and their hashes.

Writes go through :func:`write_text_retry`, which retries on ``PermissionError`` and
``OSError``. That is cheap insurance against antivirus scanners and sync clients on
Windows (a repository under the Desktop, for example, can be picked up by OneDrive folder
backup).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Final, Iterable

logger = logging.getLogger(__name__)

__all__ = [
    "configure_console",
    "keep_mac_awake",
    "read_items",
    "sha256_bytes",
    "sha256_file",
    "sidecar_path",
    "verify_sha256",
    "write_items",
    "write_sha256",
    "write_text_retry",
]

_RETRY_ATTEMPTS: Final[int] = 5
_RETRY_BASE_DELAY: Final[float] = 0.15


def configure_console() -> None:
    """Make stdout/stderr UTF-8 so a printed non-ASCII character cannot kill a run.

    Windows consoles default to cp1252, which has no `⚠`, `→` or `≥`. Printing one
    raises `UnicodeEncodeError` — and because the CLIs print their closing summary
    *after* the work is done, that surfaces as a **traceback on a run that fully
    succeeded**, with a non-zero exit code. This has happened: all 40 calls of a run
    landed, the manifest, predictions and 40 reasoning traces were all written, and the
    process still exited 1 on the last line of output. A second instance is latent in
    `run._pilot_report`'s sub-condition-rename warning, which has never fired.

    ``errors="replace"`` is belt-and-braces: if reconfiguration is impossible the worst
    outcome is a `?` in the console, never a lost run.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):  # detached or already-wrapped stream
            pass


#: the caffeinate process started for this one, kept referenced so it is not reaped while this process runs
_KEEP_AWAKE: list[subprocess.Popen[bytes]] = []


def keep_mac_awake() -> subprocess.Popen[bytes] | None:
    """Keep an idle Mac from sleeping until this process ends; anywhere else, do nothing and return None.

    The run scripts start ``caffeinate -is -w $$`` for the same reason. The paid checks that are typed as plain
    Python commands (``src.api_check probe``, ``src.probe_thinking``) call this instead:
    an idle Mac, on battery especially, falls asleep within minutes, and the calls under way then break.
    ``caffeinate`` exists on macOS only, so on Linux and Windows nothing is started. ``-i`` holds off idle sleep,
    ``-s`` system sleep while on the charger, and ``-w`` ends it when this process ends. Closing the lid still
    puts a Mac to sleep.
    """
    exe = shutil.which("caffeinate")
    if exe is None:
        return None
    try:
        proc = subprocess.Popen([exe, "-is", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    _KEEP_AWAKE.append(proc)
    return proc


def write_text_retry(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` atomically, retrying transient lock failures.

    Writes to a sibling temp file and then replaces, so an interrupted write can never
    leave a half-written item file behind — which would silently invalidate its hash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    last: Exception | None = None
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            with open(tmp, "w", encoding=encoding, newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            return
        except (PermissionError, OSError) as exc:
            last = exc
            delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.warning(
                "write to %s failed (attempt %d/%d): %s — retrying in %.2fs",
                path, attempt, _RETRY_ATTEMPTS, exc, delay,
            )
            time.sleep(delay)

    tmp.unlink(missing_ok=True)
    raise OSError(f"could not write {path} after {_RETRY_ATTEMPTS} attempts") from last


def write_items(path: Path, items: Iterable[dict[str, Any]]) -> str:
    """Write items as JSONL and return the SHA-256 of the bytes written.

    Keys are sorted so the file is byte-stable across runs and Python versions; the
    hash is only meaningful if the serialisation is deterministic.
    """
    lines = [
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for item in items
    ]
    text = "\n".join(lines) + "\n" if lines else ""
    write_text_retry(path, text)
    digest = sha256_bytes(text.encode("utf-8"))
    logger.info("wrote %d items to %s (sha256=%s)", len(lines), path, digest)
    return digest


def read_items(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL item file."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(target: Path) -> Path:
    """``items/items_pilot.jsonl`` -> ``items/items_pilot.sha256``.

    The extension is *replaced*, not appended, so the names match the expected ones
    (``items.sha256``, ``items_pilot.sha256``).
    """
    return target.with_suffix(".sha256")


def write_sha256(target: Path, sidecar: Path | None = None) -> str:
    """Write the hash sidecar in the usual ``<hex>  <filename>`` form."""
    sidecar = sidecar or sidecar_path(target)
    digest = sha256_file(target)
    write_text_retry(sidecar, f"{digest}  {target.name}\n")
    return digest


def verify_sha256(target: Path, sidecar: Path | None = None) -> bool:
    """Check ``target`` against its recorded hash.

    ``items.sha256`` must match ``items.jsonl`` before any run starts.
    """
    sidecar = sidecar or sidecar_path(target)
    if not sidecar.exists():
        raise FileNotFoundError(f"no hash sidecar at {sidecar}")
    recorded = sidecar.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(target)
    if recorded != actual:
        logger.error("hash mismatch for %s: recorded=%s actual=%s",
                     target, recorded, actual)
    return recorded == actual
