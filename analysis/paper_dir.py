"""Where the research paper's working folder is: the ``PAPER_DIR`` setting.

The section scripts write their figures into ``<PAPER_DIR>/drafts/figures`` and check that the copy of each context
file in ``<PAPER_DIR>/Context`` is byte-identical to the one in the repository. The setting is read from the
environment, else from the repository's ``.env`` file (one line, ``PAPER_DIR=<folder>``). There is no default:
without it, ``--figure`` needs an explicit output folder and the copy check is skipped.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

__all__ = ["PAPER_DIR_ENV", "paper_dir", "paper_path"]

PAPER_DIR_ENV: Final[str] = "PAPER_DIR"
#: The repository's ``.env`` file (this file is ``analysis/paper_dir.py``).
ENV_FILE: Final[Path] = Path(__file__).resolve().parents[1] / ".env"


def paper_dir(env_file: Path | str = ENV_FILE) -> Path | None:
    """The paper's folder, or None when ``PAPER_DIR`` is set neither in the environment nor in ``env_file``."""
    value = os.environ.get(PAPER_DIR_ENV, "").strip()
    path = Path(env_file)
    if not value and path.is_file():
        from dotenv import dotenv_values

        value = (dotenv_values(path).get(PAPER_DIR_ENV) or "").strip()
    return Path(value) if value else None


def paper_path(*parts: str, env_file: Path | str = ENV_FILE) -> Path | None:
    """A path inside the paper's folder, or None when ``PAPER_DIR`` is not set."""
    base = paper_dir(env_file)
    return base.joinpath(*parts) if base is not None else None
