"""Config-owned COMSOL template locator, byte-identity and transient formula contracts.

Responsibilities:
  - Check configured template locators, exact byte digests, and unsafe/missing path rejection
  - Check that a transient campaign loads only when its template computes the recorded formula table
  - Check that the formulas are parsed only from the bytes whose digest the template identity resolved

Design principles:
  - Template bytes bind simulation identity while locator paths remain provenance
  - Formula refusals are exercised through the public campaign loader on small synthetic .mph zips
  - Each refusal asserts the reason of its own branch, so absent, duplicate, different and malformed stay distinct

This module does NOT:
  - Modify the checked-in template binaries or solve a model
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import TYPE_CHECKING

import pytest
import yaml
from support.generation_fixtures import synthetic_transient_dmodel, write_synthetic_template

from src import common, generation
from src.generation.contracts import generation_contracts_templates as templates

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any


def _write_template(
    repository_root: Path,
    relative_path: str,
    *,
    sidecar: str | None = None,
) -> tuple[Path, str]:
    """Create one test-owned template and adjacent digest sidecar."""
    template_path = repository_root / relative_path
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_bytes(b"synthetic COMSOL template bytes\n")
    digest = hashlib.sha256(template_path.read_bytes()).hexdigest()
    template_path.with_suffix(".sha256").write_text(
        f"{digest}\n" if sidecar is None else sidecar,
        encoding="utf-8",
    )
    return template_path, digest


def test_digest_only_sidecar_is_derived_from_configured_template(tmp_path: Path) -> None:
    """Accept one digest-only sidecar mechanically adjacent to a fake MPH file."""
    template_path, digest = _write_template(tmp_path, "renamed/template_variant.mph")

    resolved = templates.resolve_template_identity(
        "renamed/template_variant.mph",
        repository_root=tmp_path,
    )

    assert resolved.absolute_path == template_path
    assert resolved.sidecar_path == template_path.with_suffix(".sha256")
    assert resolved.sha256 == digest


@pytest.mark.parametrize(
    ("relative_path", "sidecar", "expected_exception"),
    [
        ("missing/template.mph", None, FileNotFoundError),
        ("templates/no_sidecar.mph", "delete", FileNotFoundError),
        ("templates/malformed.mph", "not-a-digest\n", ValueError),
        ("templates/mismatch.mph", "0" * 64 + "\n", ValueError),
    ],
)
def test_template_identity_rejects_missing_or_invalid_bytes(
    tmp_path: Path,
    relative_path: str,
    sidecar: str | None,
    expected_exception: type[Exception],
) -> None:
    """Reject missing templates and sidecars plus malformed or stale digests."""
    if relative_path != "missing/template.mph":
        template_path, _digest = _write_template(tmp_path, relative_path, sidecar=sidecar)
        if sidecar == "delete":
            template_path.with_suffix(".sha256").unlink()

    with pytest.raises(expected_exception):
        templates.resolve_template_identity(relative_path, repository_root=tmp_path)


def test_template_identity_rejects_unsafe_configured_paths(tmp_path: Path) -> None:
    """Reject absolute, traversing, and non-MPH configured paths before lookup."""
    for configured_path in (
        "/absolute/template.mph",
        "../escape.mph",
        "templates/not_a_template.txt",
    ):
        with pytest.raises(ValueError, match=r"repository-relative|normalized"):
            templates.resolve_template_identity(configured_path, repository_root=tmp_path)


def test_template_identity_rejects_symlink_escape(tmp_path: Path) -> None:
    """Reject a configured template symlink whose target escapes the repository."""
    external_template = tmp_path.parent / "external.mph"
    external_template.write_bytes(b"outside repository\n")
    configured_template = tmp_path / "templates/escape.mph"
    configured_template.parent.mkdir(parents=True)
    configured_template.symlink_to(external_template)
    configured_template.with_suffix(".sha256").write_text(
        f"{hashlib.sha256(external_template.read_bytes()).hexdigest()}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="escapes the repository"):
        templates.resolve_template_identity("templates/escape.mph", repository_root=tmp_path)


def test_template_locator_is_provenance_while_bytes_bind_simulation_identity(
    generation_config_factory: Any,
    tmp_path: Path,
) -> None:
    """Keep path relocation semantic-neutral and template bytes simulation-bound."""
    config_path, original_template = generation_config_factory(simulation_profile="steady_flow")
    original_campaign = generation.cases.config.load_campaign_config(config_path)
    original = original_campaign.batches[0]
    original_bundle = generation.cases.case.generate_case_input_bundle(
        original,
        1,
        tmp_path / "original-inputs",
    )

    project_root = original_template.parents[1]
    relocated_template = project_root / "relocated/reference_template.mph"
    relocated_template.parent.mkdir(parents=True)
    relocated_template.write_bytes(original_template.read_bytes())
    relocated_template.with_suffix(".sha256").write_text(
        f"{common.serialization.file_sha256(relocated_template)}\n",
        encoding="utf-8",
    )
    profile_path = config_path.parent / "profile.yaml"
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    profile["template"] = relocated_template.relative_to(project_root).as_posix()
    profile_path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")

    relocated_campaign = generation.cases.config.load_campaign_config(config_path)
    relocated = relocated_campaign.batches[0]
    relocated_bundle = generation.cases.case.generate_case_input_bundle(
        relocated,
        1,
        tmp_path / "relocated-inputs",
    )
    assert relocated.template_relative_path != original.template_relative_path
    assert relocated.template_sha256 == original.template_sha256
    assert relocated.scientific_config_digest == original.scientific_config_digest
    assert relocated.batch_id == original.batch_id
    assert relocated_campaign.campaign_digest == original_campaign.campaign_digest
    assert relocated_bundle.case_input_id == original_bundle.case_input_id
    assert relocated_bundle.simulation_case_id == original_bundle.simulation_case_id

    relocated_template.write_bytes(b"changed synthetic COMSOL template bytes\n")
    relocated_template.with_suffix(".sha256").write_text(
        f"{common.serialization.file_sha256(relocated_template)}\n",
        encoding="utf-8",
    )
    changed_campaign = generation.cases.config.load_campaign_config(config_path)
    changed = changed_campaign.batches[0]
    changed_bundle = generation.cases.case.generate_case_input_bundle(
        changed,
        1,
        tmp_path / "changed-inputs",
    )
    assert changed.scientific_config_digest != relocated.scientific_config_digest
    assert changed.batch_id != relocated.batch_id
    assert changed_campaign.campaign_digest != relocated_campaign.campaign_digest
    assert changed.case_input_config_digest == relocated.case_input_config_digest
    assert changed_bundle.case_input_id == relocated_bundle.case_input_id
    assert changed_bundle.simulation_case_id != relocated_bundle.simulation_case_id


def test_transient_template_computing_the_recorded_formulas_loads(generation_config_factory: Any) -> None:
    """Load a transient campaign whose template defines every checked expression (whitespace ignored) and both ODEs."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")

    campaign = generation.cases.config.load_campaign_config(config_path)

    assert campaign.profile.id == "transient_drying"
    assert campaign.template.sha256 == common.serialization.file_sha256(template_path)


_PASSING_DMODEL = synthetic_transient_dmodel()
_ONE_WAY_EVAPORATION = ('*(w_surf-w_eq)"', '*max(w_surf-w_eq,0)"')
_INITIAL_VALUE_U = "param=\"initialValueU\" value=\"2|1,'0'|1,'0'\""
_INITIAL_VALUE_UT = "param=\"initialValueUt\" value=\"2|1,'0'|1,'0'\""
# Every Global Equations list cut to its M_v_in row, so no feature defines M_v_out.
_WITHOUT_M_V_OUT = (
    ("2|1,'M_v_in'|1,'M_v_out'", "1|1,'M_v_in'"),
    ("2|1,'M_v_int-m_dot_v_in'|1,'M_v_outt-m_dot_v_out'", "1|1,'M_v_int-m_dot_v_in'"),
    ("2|1,'0'|1,'0'", "1|1,'0'"),
)
# Every Global Equations list extended by a copy of its M_v_in row, so the feature defines M_v_in twice, identically.
_REPEATED_M_V_IN = (
    ("2|1,'M_v_in'|1,'M_v_out'", "3|1,'M_v_in'|1,'M_v_out'|1,'M_v_in'"),
    ("2|1,'M_v_int-m_dot_v_in'|1,'M_v_outt-m_dot_v_out'", "3|1,'M_v_int-m_dot_v_in'|1,'M_v_outt-m_dot_v_out'|1,'M_v_int-m_dot_v_in'"),
    ("2|1,'0'|1,'0'", "3|1,'0'|1,'0'|1,'0'"),
)
# A well-formed but different equation list placed before the valid one, which a last-occurrence read would keep.
_REPEATED_EQUATION = (
    '<param T="33" param="equation"',
    '<param T="33" param="equation" value="2|1,\'M_v_int\'|1,\'M_v_outt\'"/>\n<param T="33" param="equation"',
)
# Compression method 6 (PKWARE implode), which zipfile knows by name but does not implement.
_IMPLODE_METHOD = (6).to_bytes(2, "little")
_UNREADABLE = "has no readable dmodel.xml model tree"


def _edited_dmodel(*edits: tuple[str, str]) -> str:
    """Return the passing synthetic dmodel.xml with each original text, which must occur in it, replaced."""
    dmodel = _PASSING_DMODEL
    for original, replacement in edits:
        assert original in dmodel, original
        dmodel = dmodel.replace(original, replacement)
    return dmodel


def _formula_refusal(key: str, template: str) -> str:
    """Return the pattern of one formula problem: the key, any table text, and exactly what the template holds."""
    return f"{re.escape(key)}: table [^;]+?, template {re.escape(template)}(; |$)"


def _unsupported_compression_template() -> bytes:
    """Return a .mph zip whose passing dmodel.xml is stored but declared, in both headers, with a method zipfile lacks."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo("dmodel.xml"), _PASSING_DMODEL)
    content = bytearray(buffer.getvalue())
    # The 2-byte method field sits 8 bytes into the local header, which opens the archive, and 10 into the central one.
    for offset in (8, content.index(b"PK\x01\x02") + 10):
        content[offset : offset + 2] = _IMPLODE_METHOD
    return bytes(content)


@pytest.mark.parametrize(
    ("dmodel", "reason"),
    [
        pytest.param(
            _edited_dmodel(_ONE_WAY_EVAPORATION),
            _formula_refusal("expression 'm_evap'", "['f_surf*r_surf*max(w_surf-w_eq,0)']"),
            id="different-text",
        ),
        pytest.param(_edited_dmodel(('name="Q_evap"', 'name="Q_evap_renamed"')), _formula_refusal("expression 'Q_evap'", "absent"), id="absent"),
        pytest.param(
            _edited_dmodel(("</Model>", '<expressions T="31" name="w_eq" expr="rho_bu_dry*X_eq_db" descr="copy"/>\n</Model>')),
            _formula_refusal("expression 'w_eq'", "['rho_bu_dry*X_eq_db', 'rho_bu_dry*X_eq_db']"),
            id="duplicate",
        ),
        pytest.param(
            _edited_dmodel(("'M_v_outt-m_dot_v_out'", "'M_v_outt+m_dot_v_out'")),
            _formula_refusal("global equation 'M_v_out'", "[{'equation': 'M_v_outt+m_dot_v_out', 'initialValueU': '0', 'initialValueUt': '0'}]"),
            id="different-ode",
        ),
        pytest.param(
            _edited_dmodel((_INITIAL_VALUE_U, _INITIAL_VALUE_U.replace("|1,'0'|", "|1,'1e-3'|"))),
            _formula_refusal("global equation 'M_v_in'", "[{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '1e-3', 'initialValueUt': '0'}]"),
            id="nonzero-initial-value",
        ),
        pytest.param(
            _edited_dmodel((_INITIAL_VALUE_UT, _INITIAL_VALUE_UT.replace("|1,'0'|", "|1,'1e-3'|"))),
            _formula_refusal("global equation 'M_v_in'", "[{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '0', 'initialValueUt': '1e-3'}]"),
            id="nonzero-initial-rate",
        ),
        pytest.param(
            _edited_dmodel(*_REPEATED_M_V_IN),
            _formula_refusal(
                "global equation 'M_v_in'",
                "[{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '0', 'initialValueUt': '0'}, "
                "{'equation': 'M_v_int-m_dot_v_in', 'initialValueU': '0', 'initialValueUt': '0'}]",
            ),
            id="duplicate-ode",
        ),
        pytest.param(_edited_dmodel(*_WITHOUT_M_V_OUT), _formula_refusal("global equation 'M_v_out'", "absent"), id="absent-ode"),
    ],
)
def test_transient_template_with_other_formulas_is_refused(generation_config_factory: Any, dmodel: str, reason: str) -> None:
    """Refuse a different, absent or duplicate checked expression and a different, nonzero-start, duplicate or absent ODE, by its reason."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    write_synthetic_template(template_path, dmodel=dmodel, note="changed")

    with pytest.raises(generation.cases.config.GenerationConfigError, match=reason):
        generation.cases.config.load_campaign_config(config_path)


@pytest.mark.parametrize(
    ("content", "reason", "cause"),
    [
        pytest.param(b"not a zip archive\n", _UNREADABLE, zipfile.BadZipFile, id="not-a-zip"),
        pytest.param(None, _UNREADABLE, KeyError, id="no-dmodel"),
        pytest.param("<Model><expressions", _UNREADABLE, ET.ParseError, id="unparseable-xml"),
        pytest.param(_edited_dmodel(('encoding="UTF-8"', 'encoding="no-such-codec"')), _UNREADABLE, LookupError, id="unknown-encoding"),
        pytest.param(_unsupported_compression_template(), _UNREADABLE, NotImplementedError, id="unsupported-compression"),
        pytest.param(
            _edited_dmodel((_INITIAL_VALUE_U, _INITIAL_VALUE_U.replace("2|", "3|"))),
            "parameter 'initialValueU' is not a serialized COMSOL string list",
            None,
            id="malformed-list",
        ),
        pytest.param(
            _edited_dmodel((_INITIAL_VALUE_UT, _INITIAL_VALUE_UT.replace("2|1,'0'|", "1|"))),
            "has lists of different lengths",
            None,
            id="unequal-list-lengths",
        ),
        pytest.param(_edited_dmodel(_REPEATED_EQUATION), "must carry parameter 'equation' exactly once, found 2", None, id="repeated-ode-parameter"),
    ],
)
def test_unreadable_or_malformed_transient_template_is_refused_with_its_path(
    generation_config_factory: Any,
    content: bytes | str | None,
    reason: str,
    cause: type[Exception] | None,
) -> None:
    """Refuse a template that is no zip, lacks a dmodel.xml Python can read and parse, or repeats, malforms or misaligns ODE parameter lists."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    if isinstance(content, bytes):
        template_path.write_bytes(content)
        template_path.with_suffix(".sha256").write_text(f"{common.serialization.file_sha256(template_path)}\n", encoding="utf-8")
    else:
        write_synthetic_template(template_path, dmodel=content, note="unreadable")

    with pytest.raises(ValueError, match=re.escape(reason)) as refusal:
        generation.cases.config.load_campaign_config(config_path)
    assert str(template_path) in str(refusal.value)
    assert cause is None or isinstance(refusal.value.__cause__, cause)


def test_transient_template_replaced_after_its_digest_check_is_refused(generation_config_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse formulas only from the resolved bytes, so a passing template saved over a refused one after resolution is refused."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    write_synthetic_template(template_path, dmodel=_edited_dmodel(_ONE_WAY_EVAPORATION), note="resolved")
    resolve = templates.resolve_template_identity

    def resolve_then_replace(configured_path: Any, **kwargs: Any) -> templates.ResolvedTemplateIdentity:
        resolved = resolve(configured_path, **kwargs)
        write_synthetic_template(template_path, dmodel=_PASSING_DMODEL, note="replacement")
        return resolved

    monkeypatch.setattr(templates, "resolve_template_identity", resolve_then_replace)

    with pytest.raises(ValueError, match="changed after its SHA-256 was resolved") as refusal:
        generation.cases.config.load_campaign_config(config_path)
    assert str(template_path) in str(refusal.value)


def test_transient_formulas_are_parsed_from_the_verified_handle(generation_config_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse the verified handle, so a passing template renamed over the path after the digest check is never read."""
    config_path, template_path = generation_config_factory(simulation_profile="transient_drying")
    write_synthetic_template(template_path, dmodel=_edited_dmodel(_ONE_WAY_EVAPORATION), note="verified")
    replacement = template_path.with_name("replacement.mph")
    write_synthetic_template(replacement, dmodel=_PASSING_DMODEL, note="replacement")
    open_verified = common.serialization.open_verified_file

    @contextlib.contextmanager
    def open_then_rename(*args: Any) -> Iterator[Any]:
        with open_verified(*args) as verified:
            replacement.replace(template_path)
            yield verified

    monkeypatch.setattr(common.serialization, "open_verified_file", open_then_rename)

    with pytest.raises(generation.cases.config.GenerationConfigError, match="'m_evap'"):
        generation.cases.config.load_campaign_config(config_path)


def test_formula_table_is_partitioned_into_checked_ode_and_descriptive_keys() -> None:
    """Classify every recorded formula as a checked expression, a checked ODE, or a descriptive entry, exactly once."""
    config = generation.cases.config
    groups = (config._TEMPLATE_CHECKED_FORMULAS, frozenset(config._TEMPLATE_GLOBAL_EQUATIONS), config._DESCRIPTIVE_FORMULAS)

    assert sum(len(group) for group in groups) == len(config._FINAL_PHYSICAL_FORMULAS)
    assert frozenset().union(*groups) == frozenset(config._FINAL_PHYSICAL_FORMULAS)


def test_steady_template_is_not_read_for_formulas(generation_config_factory: Any) -> None:
    """Load a steady campaign whose template is opaque bytes, so no formula check reads it."""
    config_path, template_path = generation_config_factory(simulation_profile="steady_flow")
    assert not zipfile.is_zipfile(template_path)

    campaign = generation.cases.config.load_campaign_config(config_path)

    assert campaign.profile.id == "steady_flow"
