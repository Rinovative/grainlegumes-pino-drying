"""Protect atomic publication when a writer fails mid-write.

Responsibilities:
  - Check that a failed write keeps the published bytes, or no file at all, and leaves no temporary behind

Design principles:
  - An injected writer failure isolates the filesystem transaction

This module does NOT:
  - Validate checkpoint schema or the pair of best and last; the checkpoint-resume tests do
"""

from pathlib import Path

import pytest

from src import common


@pytest.mark.parametrize("published", [None, "previous"], ids=("first-publication", "replacement"))
def test_a_failed_atomic_write_leaves_the_destination_as_it_was(tmp_path: Path, published: str | None) -> None:
    """A writer that fails after partial output changes neither an absent nor a published destination."""
    destination = tmp_path / "summary.json"
    if published is not None:
        destination.write_text(published, encoding="utf-8")

    def fail_after_partial(temporary: Path) -> None:
        temporary.write_text("partial", encoding="utf-8")
        message = "stop"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="stop"):
        common.serialization.atomic_path_write(destination, fail_after_partial)

    assert {path.name: path.read_text(encoding="utf-8") for path in tmp_path.iterdir()} == ({} if published is None else {"summary.json": published})
