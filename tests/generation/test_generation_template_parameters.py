"""Bind the COMSOL parameter vector and the package-fixed values to the checked-in transient template.

Responsibilities:
  - Check that every name Generation passes with -pname is a global parameter of the configured transient template
  - Check that the configured package-fixed values the command passes reproduce the template's own defaults in SI units
  - Check that the configured humidity clip is the one the template writes out

Design principles:
  - Read dmodel.xml from the .mph zip with the standard library; no COMSOL and no unit library
  - Convert only the few non-SI spellings the template uses, each explicitly

This module does NOT:
  - Run COMSOL or check derived template expressions such as U_wall
"""

from __future__ import annotations

import html
import math
import re
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from src import generation
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.runtime import generation_runtime_comsol as comsol_service

if TYPE_CHECKING:
    from collections.abc import Callable

_REPOSITORY = Path(__file__).resolve().parents[2]
_PROFILE = _REPOSITORY / "configs/01_generation/physical_model/profiles/transient_drying.yaml"
# Template spellings outside the configured SI units: template unit -> (configured SI unit, conversion).
_TO_SI: dict[str, tuple[str, Callable[[float], float]]] = {
    "atm": ("Pa", lambda value: value * 101325.0),
    "°C": ("K", lambda value: value + 273.15),
    "mm": ("m", lambda value: value * 1.0e-3),
}
_EXPRESSION = re.compile(r'<expressions T="31" name="([^"]+)" expr="([^"]*)"')
_QUANTITY = re.compile(r"([-+0-9.eE]+)(?:\[([^\]]+)\])?")


def _template_parameters() -> dict[str, str]:
    """Return the unescaped expression of every global parameter of the configured transient template."""
    template = yaml.safe_load(_PROFILE.read_text(encoding="utf-8"))["template"]
    with zipfile.ZipFile(_REPOSITORY / template) as archive:
        dmodel = archive.read("dmodel.xml").decode("utf-8")
    # The global parameter table is the expression list of <ModelParam tag="param"> before its parameter-group list.
    start = dmodel.index('<ModelParam tag="param"')
    block = dmodel[start : dmodel.index("<ModelParamGroupList", start)]
    return {name: html.unescape(expression) for name, expression in _EXPRESSION.findall(block)}


def test_every_passed_parameter_is_a_global_parameter_of_the_template() -> None:
    passed = (
        *profiles.TRANSIENT_SCALAR_INPUT_FIELDS,
        *comsol_service.TRANSIENT_GRID_TIME_PARAMETERS,
        *comsol_service.TRANSIENT_FIXED_VALUE_PARAMETERS,
    )
    parameters = _template_parameters()
    assert len(set(passed)) == len(passed)
    assert [name for name in passed if name not in parameters] == []


def test_the_configured_humidity_clip_is_the_one_written_out_in_the_template(generation_config_factory: Any) -> None:
    """The bounds are no parameters: the template holds them as numbers, and Python computes its equilibrium with the configured ones."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")
    science = generation.cases.config.load_campaign_config(config_path).batches[0].scientific_values
    with zipfile.ZipFile(_REPOSITORY / yaml.safe_load(_PROFILE.read_text(encoding="utf-8"))["template"]) as archive:
        clip = re.search(r'"min\(max\(mt\.phi,([^)]+)\),([^)]+)\)"', archive.read("dmodel.xml").decode("utf-8"))
    assert clip is not None
    fixed = science["scientific_fixed_values"]
    assert (fixed["phi_clip_min"], fixed["phi_clip_max"]) == tuple(float(bound) for bound in clip.groups())


def test_configured_fixed_values_reproduce_the_template_defaults(generation_config_factory: Any) -> None:
    """The current config passes exactly the values the accepted template run used, so overriding them changes nothing today."""
    config_path, _template = generation_config_factory(simulation_profile="transient_drying")
    config = generation.cases.config.load_campaign_config(config_path).batches[0]
    fixed = config.scientific_values["scientific_fixed_values"]
    records = config.scientific_values["scientific_fixed_records"]
    parameters = _template_parameters()
    for name in comsol_service.TRANSIENT_FIXED_VALUE_PARAMETERS:
        quantity = _QUANTITY.fullmatch(parameters[name])
        assert quantity is not None, f"{name} = {parameters[name]!r} is not one plain quantity"
        number, unit = float(quantity[1]), quantity[2] or "1"
        if unit in _TO_SI:
            unit, convert = _TO_SI[unit]
            number = convert(number)
        assert unit == records[name]["unit"], name
        assert math.isclose(number, float(fixed[name]), rel_tol=1e-12, abs_tol=0.0), name
