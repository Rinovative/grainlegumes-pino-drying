"""Protect that Dataset plans admit Sobol Sources only.

Responsibilities:
  - Check that ordered selection, exact selection and exact admission refuse a Source of another design recipe before they
    list or read one of its cases, and that a Source of the current or the former Sobol recipe passes on
  - Check that an ordered request with exact references is refused by its declared Source before any case file is read
  - Check that a persisted Source plan without a recipe stops every Dataset path with the frozen-plan reader's ValueError
    naming the Source

Design principles:
  - A test-owned Source listing stands in for Generation storage where another recipe is needed; that recipe string is test-owned
  - A missing recipe goes through a real frozen plan and its reader, never through a test-owned listing
  - Listing or reading a case after the refusal fails the test

This module does NOT:
  - Publish Datasets or check the Source evidence Generation owns
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import pytest

from src import common, generation
from src.datasets.packages import dataset_packages_planning as planning
from src.datasets.packages import dataset_packages_selection as selection
from src.generation.cases.generation_cases_sampling import DESIGN_RECIPE, FORMER_DESIGN_RECIPE

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_OTHER_RECIPE = "authored_point_list"
_DIGEST = "a" * 64
_REFERENCE = {
    "campaign_name": "source_a",
    "campaign_digest": _DIGEST,
    "material_family": "lentil",
    "case_id": "case_0001",
    "case_input_id": "input_1",
    "simulation_case_id": "simulation_1",
    "case_hdf5_sha256": "b" * 64,
}
_PICK = {"source_name": "source_a", "material_family": "lentil", "case_id": "case_0001"}
_REFUSAL = rf"admit only Sobol Sources.*'source_a'.*'{_OTHER_RECIPE}'"


def _campaign(recipe: str, **changes: str) -> dict[str, Any]:
    """Return one listed Source of ``recipe``, by default the Source ``_REFERENCE`` and ``_PICK`` name."""
    return {"source_name": "source_a", "campaign_name": "source_a", "campaign_digest": _DIGEST, "design_recipe": recipe, **changes}


def _forbidden(*_args: object, **_kwargs: object) -> None:
    """Fail when the refused Source is read further."""
    pytest.fail("a refused Source was read")


def _list(monkeypatch: pytest.MonkeyPatch, *campaigns: dict[str, Any]) -> None:
    """List ``campaigns`` as the task's Sources and fail on any case listing or raw-case admission."""
    monkeypatch.setattr(selection.catalog, "list_campaigns", lambda *_args, **_kwargs: campaigns)
    monkeypatch.setattr(selection.catalog, "list_campaign_cases", _forbidden)
    monkeypatch.setattr(selection.catalog, "resolve_raw_case_references", _forbidden)


def _request(**method: Any) -> dict[str, Any]:
    """Return one Dataset request with the exact references of ``_REFERENCE``; ``method`` replaces the exact selection method."""
    return {
        "schema_kind": selection.SELECTION_SCHEMA_KIND,
        "source_task": "steady_flow",
        "dataset_name": "recipe_probe",
        "dataset_view": "steady_flow",
        "selection": method or {"kind": "exact"},
        "source_cases": [dict(_REFERENCE)],
    }


def test_ordered_selection_refuses_a_source_of_another_recipe_before_listing_its_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """The refusal names the Source and its recipe."""
    _list(monkeypatch, _campaign(_OTHER_RECIPE))

    with pytest.raises(ValueError, match=_REFUSAL):
        selection.select_ordered_cases("steady_flow", ["source_a"], {"lentil": {"train": 1}})


def test_exact_selection_and_admission_refuse_a_source_of_another_recipe_before_any_case_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Picks are refused before their Source's cases are listed, references before raw-case admission opens a case file; both Sobol recipes pass."""
    _list(monkeypatch, _campaign(_OTHER_RECIPE))
    with pytest.raises(ValueError, match=_REFUSAL):
        selection.select_exact_cases("steady_flow", [_PICK])
    with pytest.raises(ValueError, match=_REFUSAL):
        planning.prepare_dataset_selection(_request())

    for recipe in (DESIGN_RECIPE, FORMER_DESIGN_RECIPE):
        _list(monkeypatch, _campaign(recipe))
        with pytest.raises(pytest.fail.Exception, match="a refused Source was read"):
            selection.select_exact_cases("steady_flow", [_PICK])
        with pytest.raises(pytest.fail.Exception, match="a refused Source was read"):
            planning.prepare_dataset_selection(_request())


def test_an_ordered_request_with_exact_references_is_refused_by_its_declared_source_before_any_case_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A declared point-list revision whose references name the Sobol Source of its design never reaches raw-case admission."""
    revision = "source_a__rev-points"
    _list(monkeypatch, _campaign(DESIGN_RECIPE), _campaign(_OTHER_RECIPE, source_name=revision, campaign_digest="c" * 64))
    request = _request(kind="design_order", source_names=[revision], target_counts={"lentil": {"test": 1}})

    with pytest.raises(ValueError, match=rf"admit only Sobol Sources.*'{revision}'.*'{_OTHER_RECIPE}'"):
        planning.prepare_dataset_selection(request)


def test_a_persisted_plan_without_a_recipe_stops_every_dataset_path_with_the_readers_refusal(
    generation_config_factory: Callable[..., tuple[Path, Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generation's frozen-plan reader refuses the plan before its seed key: a ValueError naming the Source, never a KeyError."""
    path, _template = generation_config_factory(simulation_profile="steady_flow", natural_count=1)
    campaign = generation.cases.config.load_campaign_config(path)
    storage = tmp_path / "storage"
    plan_path = common.paths.resolve_generation_campaign_plan_path(generation.lifecycle.create_campaign(campaign, storage_root=storage))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_path.write_text(json.dumps({key: value for key, value in plan.items() if key != "design_recipe"}), encoding="utf-8")
    monkeypatch.setattr(selection.catalog, "list_campaign_cases", _forbidden)
    monkeypatch.setattr(selection.catalog, "resolve_raw_case_references", _forbidden)
    refusal = re.escape(f"Source {campaign.source_name!r} records no supported design recipe: None")
    reference = {**_REFERENCE, "campaign_name": campaign.campaign_name, "campaign_digest": campaign.campaign_digest}

    with pytest.raises(ValueError, match=refusal):
        selection.select_ordered_cases("steady_flow", [campaign.source_name], {"lentil": {"test": 1}}, storage_root=storage)
    with pytest.raises(ValueError, match=refusal):
        selection.select_exact_cases("steady_flow", [{**_PICK, "source_name": campaign.source_name}], storage_root=storage)
    with pytest.raises(ValueError, match=refusal):
        planning.prepare_dataset_selection({**_request(), "source_cases": [reference]}, storage_root=storage)
