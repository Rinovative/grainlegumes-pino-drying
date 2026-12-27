"""Protect figure display, notebooks-folder export, and shared controls.

Responsibilities:
  - Check the PNG display of a figure, export destination and naming
  - Check the panel's export, the export writer, and the refusals that leave the notebooks folder untouched

Design principles:
  - Exports reach only the repository's notebooks folder, resolved at export time

This module does NOT:
  - Validate scientific field values or manage persisted artifacts
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image as PilImage

from src.analysis.ui import analysis_ui_controls as controls
from src.analysis.ui import analysis_ui_notebook as notebook_ui
from src.analysis.ui import analysis_ui_panel as panel_ui

if TYPE_CHECKING:
    from pathlib import Path

FIXED_TIMESTAMP = "20261015_123000"


class _FixedTimestamp:
    def strftime(self, _format: str) -> str:
        return FIXED_TIMESTAMP


class _FixedDateTime:
    @staticmethod
    def now(_tz: object) -> _FixedTimestamp:
        return _FixedTimestamp()


@pytest.fixture
def project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide a temporary project root with a real ``notebooks`` folder and no source-tree mode."""
    (tmp_path / "notebooks").mkdir()
    monkeypatch.setattr(notebook_ui.common.paths, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(notebook_ui.common.paths, "source_tree_id", lambda *_args, **_kwargs: None)
    return tmp_path


def _open_panel(state: dict[str, Any]) -> notebook_ui.LazyPanel:
    """Build a lazy panel exporting ``state`` over one empty view, open it, and return it."""
    section = notebook_ui.view_section([("View", lambda: None, "view")], export_state=None)
    lazy = notebook_ui.LazyPanel([section], ["1. View"], open_label="Open", export_state=state)
    lazy.open()
    return lazy


def test_rendered_figure_becomes_a_png_image_of_its_own_pixel_size() -> None:
    """A figure is shown as one PNG at its own dpi, not at the savefig dpi."""
    figure = Figure(figsize=(4.0, 3.0), dpi=50)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_axis_off()
    axes.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=axes.transAxes))
    slot = panel_ui.PlotSlot()
    with plt.rc_context({"savefig.dpi": 300, "savefig.pad_inches": 0.0}):  # no padding: the tight box is the figure itself
        slot.show((figure,))
    (image,) = slot.widget.children
    assert isinstance(image, widgets.Image)
    assert image.format == "png"
    with PilImage.open(io.BytesIO(bytes(image.value))) as decoded:
        assert decoded.format == "PNG"
        decoded.load()  # the pixels decode, not only the header
        size = decoded.size
    assert size == tuple(round(inches * figure.dpi) for inches in figure.get_size_inches())  # 200 x 150 at 50 dpi, not 1200 x 900 at 300


def test_export_lands_in_notebooks_folder_with_sanitized_stem_and_never_overwrites(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use viewer context for the stem; a second export in the same second keeps the first file and shows that the name exists."""
    monkeypatch.setattr(notebook_ui, "datetime", _FixedDateTime)
    figure = plt.figure()
    state = {
        "fig": figure,
        "figures": (),
        "plot_name": "Generic Plot",
        "title": "plot",
        "filename_stem": "Drying / ID: Case #7",
        "filename_prefix": "ignored-prefix",
    }
    rendered = _open_panel(state)
    rendered.export_button.click()
    (exported,) = (project_root / "notebooks").iterdir()
    assert exported.name == f"drying_id_case_7_{FIXED_TIMESTAMP}.pdf"
    first = exported.read_bytes()
    rendered.export_button.click()
    assert rendered.status.level == "error"
    assert "FileExistsError" in rendered.status.text
    assert exported.read_bytes() == first
    assert sorted(path.name for path in project_root.iterdir()) == ["notebooks"]
    plt.close(figure)


def test_export_from_a_frozen_source_tree_is_refused_visibly_and_writes_nothing(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen source tree takes no export; the status says so."""
    monkeypatch.setattr(notebook_ui.common.paths, "source_tree_id", lambda *_args, **_kwargs: "abc123def456-0123456789ab")
    rendered = _open_panel({"fig": Figure()})
    rendered.export_button.click()
    assert "frozen source tree" in rendered.status.text
    assert not any(project_root.rglob("*.pdf"))


def test_write_export_uses_suffix_and_removes_file_of_failed_writer(project_root: Path) -> None:
    """The shared writer sanitizes the stem and serves other suffixes; no figure warns, a failing writer leaves no file and shows the failure."""
    status = controls.StatusLine()
    folder = project_root / "notebooks"
    notebook_ui.export_pdf(status=status, export_state={})
    assert status.level == "warning"

    def writing(output: Any) -> None:
        output.write(b"GIF89a")

    notebook_ui.write_export(status, stem="Sample / A", suffix=".gif", write=writing)
    (written,) = folder.iterdir()
    assert written.name.startswith("sample_a_")
    assert written.suffix == ".gif"
    assert written.read_bytes() == b"GIF89a"

    def failing(_output: object) -> None:
        message = "encoder failed"
        raise OSError(message)

    notebook_ui.write_export(status, stem="bad", suffix=".gif", write=failing)
    assert status.level == "error"
    assert status.text.endswith("OSError: encoder failed")  # the failure's type and message, whatever precedes them
    assert [path.name for path in folder.iterdir()] == [written.name]


def test_export_stem_uses_prefix_then_generic_fallback() -> None:
    """Keep legacy prefix and generic plot names backward-compatible."""
    assert notebook_ui._export_stem({"filename_prefix": "Transient – OOD", "plot_name": "generic"}) == "transient_ood_generic"  # noqa: RUF001
    assert notebook_ui._export_stem({"plot_name": "Generic / Plot"}) == "generic_plot"
