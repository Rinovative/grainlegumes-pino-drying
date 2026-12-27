"""Config-owned COMSOL template locator, byte-identity and transient formula contracts.

Responsibilities:
  - Check configured template locators, exact byte digests, and unsafe/missing path rejection
  - Check that a transient campaign loads only when its template computes the recorded formula table

Design principles:
  - Template bytes bind simulation identity while locator paths remain provenance
  - Formula refusals are exercised through the public campaign loader on small synthetic .mph zips
  - Each refusal asserts the reason of its own branch, so absent, duplicate, different and malformed stay distinct

This module does NOT:
  - Modify the checked-in template binaries or solve a model
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from support.generation_fixtures import synthetic_transient_dmodel, write_synthetic_template

from src import common, generation
from src.generation.contracts import generation_contracts_templates as templates

if TYPE_CHECKING:
    from pathlib import Path


def _write_template(path: Path, content: bytes, *, sidecar: str | None = None) -> None:
    """Write template bytes and their adjacent digest sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.with_suffix(".sha256").write_text(sidecar or f"{common.serialization.file_sha256(path)}\n", encoding="utf-8")


def test_template_identity_refuses_missing_and_unverified_bytes_and_unsafe_paths(tmp_path: Path) -> None:
    """Refuse a missing template or sidecar, a malformed or stale digest, and an absolute, traversing or non-MPH configured path."""
    _write_template(tmp_path / "no_sidecar.mph", b"template")
    (tmp_path / "no_sidecar.sha256").unlink()
    _write_template(tmp_path / "malformed.mph", b"template", sidecar="not-a-digest\n")
    _write_template(tmp_path / "mismatch.mph", b"template", sidecar="0" * 64 + "\n")
    for configured, error, message in (
        ("missing.mph", FileNotFoundError, "is missing"),
        ("no_sidecar.mph", FileNotFoundError, "is missing"),
        ("malformed.mph", ValueError, "one lowercase SHA-256 digest"),
        ("mismatch.mph", ValueError, "SHA-256 mismatch"),
        ("/absolute/template.mph", ValueError, "repository-relative|normalized"),
        ("../escape.mph", ValueError, "repository-relative|normalized"),
        ("not_a_template.txt", ValueError, "repository-relative|normalized"),
    ):
        with pytest.raises(error, match=message):
            templates.resolve_template_identity(configured, repository_root=tmp_path)


def test_template_locator_is_provenance_while_bytes_bind_simulation_identity(generation_config_factory: Any, tmp_path: Path) -> None:
    """A relocated template changes no identity; other template bytes change the campaign and the simulated case, not its inputs."""
    config_path, original_template = generation_config_factory(simulation_profile="steady_flow")
    project_root = original_template.parents[1]
    relocated_template = project_root / "relocated/reference_template.mph"
    profile_path = config_path.parent / "profile.yaml"

    def identities(name: str) -> tuple[str, dict[str, str], dict[str, str]]:
        """Return the locator, the identities of the inputs and those of the simulation."""
        campaign = generation.cases.config.load_campaign_config(config_path)
        batch = campaign.batches[0]
        case = generation.cases.case.generate_case_input_bundle(batch, 1, tmp_path / name)
        return (
            str(batch.template_relative_path),
            {"config": batch.case_input_config_digest, "case": case.case_input_id},
            {
                "template": batch.template_sha256,
                "config": batch.scientific_config_digest,
                "batch": batch.batch_id,
                "campaign": campaign.campaign_digest,
                "case": case.simulation_case_id,
            },
        )

    original = identities("original")
    _write_template(relocated_template, original_template.read_bytes())
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    profile["template"] = relocated_template.relative_to(project_root).as_posix()
    profile_path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    relocated = identities("relocated")
    assert relocated[0] != original[0]
    assert relocated[1:] == original[1:]

    _write_template(relocated_template, b"changed synthetic COMSOL template bytes\n")
    changed = identities("changed")
    assert changed[1] == relocated[1]
    assert all(changed[2][name] != identity for name, identity in relocated[2].items())


_PASSING_DMODEL = synthetic_transient_dmodel()
_INITIAL_VALUE_U = "param=\"initialValueU\" value=\"2|1,'0'|1,'0'\""
_INITIAL_VALUE_UT = "param=\"initialValueUt\" value=\"2|1,'0'|1,'0'\""
# Every Global Equations list cut to its M_v_in row, so no feature defines M_v_out.
_WITHOUT_M_V_OUT = (
    ("2|1,'M_v_in'|1,'M_v_out'", "1|1,'M_v_in'"),
    ("2|1,'M_v_int-m_dot_v_in'|1,'M_v_outt-m_dot_v_out'", "1|1,'M_v_int-m_dot_v_in'"),
    ("2|1,'0'|1,'0'", "1|1,'0'"),
)


def _edited_dmodel(*edits: tuple[str, str]) -> str:
    """Return the passing synthetic dmodel.xml with each original text, which must occur in it, replaced."""
    dmodel = _PASSING_DMODEL
    for original, replacement in edits:
        assert original in dmodel, original
        dmodel = dmodel.replace(original, replacement)
    return dmodel


@pytest.mark.parametrize(
    ("edits", "key", "held"),
    [
        ([('*(w_surf-w_eq)"', '*max(w_surf-w_eq,0)"')], "expression 'm_evap'", "['f_surf*r_surf*max(w_surf-w_eq,0)']"),
        ([('name="Q_evap"', 'name="Q_evap_renamed"')], "expression 'Q_evap'", "absent"),
        (
            [("</Model>", '<expressions T="31" name="w_eq" expr="rho_bu_dry*X_eq_db" descr="copy"/>\n</Model>')],
            "expression 'w_eq'",
            "['rho_bu_dry*X_eq_db', 'rho_bu_dry*X_eq_db']",
        ),
        (
            [("'M_v_outt-m_dot_v_out'", "'M_v_outt+m_dot_v_out'")],
            "global equation 'M_v_out'",
            "[{'equation': 'M_v_outt+m_dot_v_out', 'initialValueU': '0', 'initialValueUt': '0'}]",
        ),
        (
            [(_INITIAL_VALUE_U, _INITIAL_VALUE_U.replace("|1,'0'|", "|1,'1e-3'|"))],
            "global equation 'M_v_in'",
            "[{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '1e-3', 'initialValueUt': '0'}]",
        ),
        (
            [(_INITIAL_VALUE_UT, _INITIAL_VALUE_UT.replace("|1,'0'|", "|1,'1e-3'|"))],
            "global equation 'M_v_in'",
            "[{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '0', 'initialValueUt': '1e-3'}]",
        ),
        (_WITHOUT_M_V_OUT, "global equation 'M_v_out'", "absent"),
    ],
    ids=["different-text", "absent", "duplicate", "different-ode", "nonzero-initial-value", "nonzero-initial-rate", "absent-ode"],
)
def test_transient_template_with_other_formulas_is_refused(generation_config_factory: Any, edits: Any, key: str, held: str) -> None:
    """Refuse a different, absent or duplicate checked expression and a different, nonzero-start or absent ODE, naming what the template holds."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    write_synthetic_template(template_path, dmodel=_edited_dmodel(*edits), note="changed")

    reason = f"{re.escape(key)}: table [^;]+?, template {re.escape(held)}(; |$)"
    with pytest.raises(generation.cases.config.GenerationConfigError, match=reason):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"not a zip archive\n", "has no readable dmodel.xml model tree"),
        (None, "has no readable dmodel.xml model tree"),
        (_edited_dmodel((_INITIAL_VALUE_U, _INITIAL_VALUE_U.replace("2|", "3|"))), "'initialValueU' is not a serialized COMSOL string list"),
    ],
    ids=["not-a-zip", "no-dmodel", "malformed-list"],
)
def test_unreadable_or_malformed_transient_template_is_refused_with_its_path(
    generation_config_factory: Any, content: bytes | str | None, reason: str
) -> None:
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    if isinstance(content, bytes):
        _write_template(template_path, content)
    else:
        write_synthetic_template(template_path, dmodel=content, note="unreadable")

    with pytest.raises(ValueError, match=re.escape(reason)) as refusal:
        generation.cases.config.load_campaign_config(config_path)
    assert str(template_path) in str(refusal.value)
