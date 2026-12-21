"""Publish complete text files with a same-filesystem replacement."""

import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, TextIO


@contextmanager
def atomic_text_writer(path: Path, *, staging_prefix: str) -> Iterator[TextIO]:
    """Stage a UTF-8 file privately and publish only after a successful close."""
    # Direct writes followed symlinks; replace the resolved target, not the link.
    path = path.resolve()
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and not stat.S_ISREG(mode):
        raise ValueError(f"Output must be a regular file: {path}")

    with TemporaryDirectory(prefix=staging_prefix, dir=path.parent) as staging:
        staged = Path(staging) / "output"
        with staged.open("x", encoding="utf-8") as stream:
            yield stream
        if mode is not None:
            staged.chmod(mode & 0o777)
        staged.replace(path)
