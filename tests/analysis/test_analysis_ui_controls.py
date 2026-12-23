"""Protect the primitive controls of the notebook control standard.

Responsibilities:
  - Check that a checkbox label is never cut and that the choice vocabularies keep their values and defaults
  - Check channel rebinding, status levels, the failure display, and the busy guard

Design principles:
  - One case per contract branch, without a browser

This module does NOT:
  - Check grid arithmetic, pixel sizes or stylesheet text, which are layout choices rather than contracts
"""

from __future__ import annotations

from html.parser import HTMLParser

import ipywidgets as widgets
import matplotlib.pyplot as plt
import pytest

from src.analysis.ui import analysis_ui_controls as controls
from src.analysis.ui import analysis_ui_style as style


class _ProgressElements(HTMLParser):
    """Collect the attributes of every ``<progress>`` element of the markup fed to it."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "progress":
            self.found.append(dict(attrs))


def _progress(markup: str) -> list[dict[str, str | None]]:
    """Return the attributes of the progress elements ``markup`` renders."""
    parser = _ProgressElements()
    parser.feed(markup)
    return parser.found


def test_checkbox_label_is_never_cut() -> None:
    text = "Normalise each field to its own reference"
    box = controls.checkbox(text)
    assert controls.element_width(box) >= style.text_px(text)


def test_vocabularies_keep_their_values_and_defaults() -> None:
    assert controls.error_mode_group("transient").options == ("Signed error", "Absolute error", "Normalized absolute error")
    assert controls.error_mode_group("steady").options == ("Signed error", "MAE", "Relative [%]", "Normalized absolute error")
    assert [controls.error_mode_group(task).value for task in ("steady", "transient")] == ["Signed error"] * 2  # the signed error is the default
    assert controls.scale_mode_group().options == ("Independent", "Shared (GT)")
    assert controls.kappa_scale_group().value == "log10(kappa)"
    assert controls.scope_group("single").value == "single"
    assert controls.channel_dropdown(("p", "|u|")).value == "|u|"
    with pytest.raises(ValueError, match="steady"):
        controls.error_mode_group("other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not one of the options"):
        controls.dropdown(["a"], value="b")


def test_channel_checks_rebind_keeps_valid_choices_and_names_removed_ones() -> None:
    checks = controls.ChannelChecks(("T", "phi", "w_gr"))
    calls: list[tuple[str, ...]] = []
    checks.observe(lambda: calls.append(checks.selected))
    checks.boxes["phi"].value = False
    assert calls == [("T", "w_gr")]
    removed = checks.rebind(("T", "phi", "w_int"))
    assert removed == ("w_gr",)
    assert checks.selected == ("T", "w_int")
    assert len(calls) == 1
    assert tuple(checks.boxes) == ("T", "phi", "w_int")
    assert checks.widget.children[1:] == tuple(checks.boxes.values())
    with pytest.raises(ValueError, match="no repeated"):
        checks.rebind(("T", "T"))


def test_channel_checks_rebind_can_name_the_checked_channels_and_int_field_keeps_its_bounds() -> None:
    checks = controls.ChannelChecks(("T", "phi", "w_gr", "w_int"))
    assert checks.rebind(("T", "phi", "w_gr", "p"), checked=("w_gr",)) == ("w_int",)
    assert checks.selected == ("w_gr",)
    with pytest.raises(ValueError, match="subset"):
        checks.rebind(("T",), checked=("phi",))
    field = controls.int_field("fps", value=4, minimum=1, maximum=10)
    assert (field.value, field.min, field.max) == (4, 1, 10)


def test_channel_checks_rebind_detaches_the_removed_checkboxes() -> None:
    checks = controls.ChannelChecks(("T", "phi"))
    calls: list[tuple[str, ...]] = []
    checks.observe(lambda: calls.append(checks.selected))
    old = checks.boxes["T"]
    checks.rebind(("T", "w_gr"))
    old.value = False
    assert calls == []
    assert checks.selected == ("T", "w_gr")


def test_status_line_levels_escape_and_progress() -> None:
    status = controls.StatusLine()
    status.set("<b>x</b>", "warning")
    assert status.text == "<b>x</b>"
    assert status.level == "warning"
    assert "&lt;b&gt;" in status.widget.value
    assert "glp-status-warning" in status.widget._dom_classes
    status.progress("[GIF] Frame", 3, 10)
    assert status.text == "[GIF] Frame 3/10"
    assert status.level == "normal"
    (bar,) = _progress(status.widget.value)  # the shown widget renders the bar, not the earlier warning
    assert (bar["value"], bar["max"]) == ("3", "10")
    assert "glp-status-warning" not in status.widget._dom_classes
    with pytest.raises(ValueError, match="level"):
        status.set("x", "loud")  # type: ignore[arg-type]


def test_failure_display_shows_traceback_and_releases_the_export_figure() -> None:
    display = controls.FailureDisplay()
    assert not display.shown
    figure = plt.figure()
    state = {"fig": figure, "figures": (figure,), "plot_name": "kept"}
    display.show(ValueError("bad value"), state)
    assert display.shown
    assert "ValueError: bad value" in display.widget.value
    assert "<details>" in display.widget.value
    assert state["fig"] is None
    assert state["figures"] == ()
    assert state["plot_name"] == "kept"
    assert not plt.fignum_exists(figure.number)
    display.clear()
    assert not display.shown


def test_busy_guard_disables_during_the_action_and_restores_after_a_failure() -> None:
    button = widgets.Button()
    other = widgets.Button(disabled=True)
    status = controls.StatusLine()
    guard = controls.BusyGuard([button, other], status)
    seen: list[bool] = []
    errors: list[BaseException] = []

    def failing() -> str:
        seen.append(button.disabled)
        assert guard.run(lambda: "nested") is False
        message = "boom"
        raise RuntimeError(message)

    assert guard.run(failing, on_error=errors.append) is True
    assert seen == [True]
    assert button.disabled is False
    assert other.disabled is True
    assert status.level == "error"
    assert status.text.endswith("RuntimeError: boom")  # the failure's type and message, whatever precedes them
    assert isinstance(errors[0], RuntimeError)
    guard.run(lambda: "done")
    assert status.text == "done"


def test_set_visible_hides_and_restores_an_element() -> None:
    box = widgets.HBox((widgets.Button(), widgets.Checkbox()))
    controls.set_visible(box, False)
    assert box.layout.display == "none"
    controls.set_visible(box, True)
    assert box.layout.display is None
