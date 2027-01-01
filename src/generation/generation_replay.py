"""Solve stored transient cases again, each with one declared variant of its mesh, solver, tolerance, inlet pressure or heating.

Responsibilities:
  - Load one replay configuration and refuse every key, variant or repetition outside its closed contract
  - Admit the published parent cases and refuse an impossible replay before the first solve
  - Derive the inputs and the export grid of a variant from the parent's stored inputs
  - Give a planner the weather and heater of stored cases and the inlet table that a replay of a heater plan would use
  - Run the missing replays side by side, record a failed one and continue with the rest
  - Publish and read the states, end evidence and wall times of one replay

Design principles:
  - Everything a variant does not name stays the parent's: its stored inputs, frozen science, template and cores
  - Another solver is another template beside the parent's, which must compute the same formulas with the declared Newton settings
  - Preparation, solver execution, licence wait and stall stop are those of a campaign case
  - A result appears complete under its final name or not at all, and is never replaced

This module does NOT:
  - Draw inputs, change a Source or a Dataset, or publish campaign cases
  - Compare a replay with its parent
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np
import yaml

from src import common, domain

from . import generation_campaign_lifecycle as lifecycle_service
from .cases import generation_cases_admission as admission_service
from .cases import generation_cases_case as case_service
from .cases import generation_cases_config as config_service
from .cases import generation_cases_schedule as schedule_service
from .contracts import generation_contracts_comsol_spreadsheet as spreadsheet_contract
from .contracts import generation_contracts_profiles as profiles
from .contracts import generation_contracts_source as source_contract
from .contracts import generation_contracts_templates as templates
from .publication import generation_publication_campaign_evidence as campaign_evidence
from .runtime import generation_runtime_batch as batch_runtime
from .runtime import generation_runtime_comsol as comsol_service
from .runtime import generation_runtime_preparation as preparation_service
from .runtime import generation_runtime_workspace as workspace_service

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

STATES_FILENAME: Final = "states.h5"
RESULT_FILENAME: Final = "result.json"
_CASE_PATTERN: Final = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*/case_[0-9]{4,}")
_VARIANT_PATTERN: Final = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_AIRFLOW_FIELDS: Final = ("u", "v", "p")
# COMSOL takes the settings of its nonlinear solver from the model file alone, so each solver is a template beside the campaign's.
_SOLVERS: Final = {
    "full_newton": ("transient_drying_full_newton_template.mph", {"maxiter": "25", "jtech": "onevery", "dtech": "const", "damp": "1"}),
}
_MINIMUM_NODES: Final = 2


@dataclass(frozen=True, slots=True)
class ReplayRun:
    """One parent case ``<material>/<case id>`` with one named variant."""

    case: str
    variant: str
    settings: dict[str, Any]

    @property
    def label(self) -> str:
        """Return the run's name, which is also its path below the configuration's result directory."""
        return f"{self.case}/{self.variant}"


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    """The replays of one configuration, named after its file, on the cases of one published Source."""

    name: str
    source: str
    runs: tuple[ReplayRun, ...]


@dataclass(frozen=True, slots=True)
class RunState:
    """State of one replay: ``done``, ``failed`` with its recorded reason, or ``missing``."""

    run: ReplayRun
    state: str
    reason: str = ""


@dataclass(frozen=True, slots=True)
class _Parent:
    """One admitted parent case and the frozen configuration it was solved with."""

    config: config_service.GenerationConfig
    reference: admission_service.InputCaseReference


@dataclass(frozen=True, slots=True, eq=False)
class CaseInlet:
    """
    Hold the outside air, the heater and the start of the inlet table of one stored case.

    ``hours`` are the knots of its schedule, ``outside_temperature`` in K and ``humidity_ratio`` in kg/kg its outside air there and
    ``start_hour`` the local time at the start. The heater heats to ``inlet_cap`` in K at most, and ``parameter_registry`` of the
    material holds the ranges its plans are drawn from. The table starts with ``start_row`` and a ramp of ``ramp_duration_h``.
    """

    hours: np.ndarray
    outside_temperature: np.ndarray
    humidity_ratio: np.ndarray
    start_hour: float
    inlet_cap: float
    pressure: float
    start_row: np.ndarray
    ramp_duration_h: float
    parameter_registry: Mapping[str, Any]

    def knot_rows(self, outside_temperature: np.ndarray, humidity_ratio: np.ndarray, rise_K: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return time, inlet temperature and humidity ratio at the knots for a heater plan under the given weather."""
        inlet = domain.heating_plan.heated_inlet(outside_temperature, rise_K, inlet_cap=self.inlet_cap)
        return np.column_stack((self.hours, inlet, humidity_ratio))

    def table(self, outside_temperature: np.ndarray, humidity_ratio: np.ndarray, rise_K: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return the inlet table ``(t, T_in_bc, omega_in_bc)`` that COMSOL gets for a heater plan under the given weather."""
        rows = self.knot_rows(outside_temperature, humidity_ratio, rise_K)
        return schedule_service.boundary_table(rows, self.start_row, ramp_duration_h=self.ramp_duration_h, pressure=self.pressure)


def _keys(value: Any, allowed: set[str], *, label: str, complete: bool = True) -> dict[str, Any]:
    """Return a mapping that holds all of the allowed keys, or without ``complete`` at least one of them, and no other."""
    if not isinstance(value, dict) or not value or set(value) - allowed or (complete and set(value) != allowed):
        message = f"{label} takes {'exactly' if complete else 'at least one of'} the keys {sorted(allowed)}, got {value!r}."
        raise ValueError(message)
    return value


def _number(value: Any, *, label: str, minimum: float, below: float) -> float:
    """Return one real number in ``[minimum, below)``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not minimum <= value < below:
        message = f"{label} must be a number in [{minimum:g}, {below:g}), got {value!r}."
        raise ValueError(message)
    return float(value)


def _variant_settings(value: Any, *, label: str) -> dict[str, Any]:
    """Return the validated settings of one variant, which must change something."""
    settings = _keys(value, {"mesh", "solver", "relative_tolerance", "inlet_pressure_factor", "heating"}, label=label, complete=False)
    result: dict[str, Any] = {}
    if "mesh" in settings:
        mesh = _keys(settings["mesh"], {"nx", "ny"}, label=f"{label}.mesh")
        if any(isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < _MINIMUM_NODES for nodes in mesh.values()):
            message = f"{label}.mesh needs integer node counts of at least {_MINIMUM_NODES}, got {mesh}."
            raise ValueError(message)
        result["mesh"] = {"nx": mesh["nx"], "ny": mesh["ny"]}
    if "solver" in settings:
        if settings["solver"] not in list(_SOLVERS):
            message = f"{label}.solver must be one of {sorted(_SOLVERS)}, got {settings['solver']!r}."
            raise ValueError(message)
        result["solver"] = settings["solver"]
    for name, below in (("relative_tolerance", 1.0), ("inlet_pressure_factor", float("inf"))):
        if name in settings:
            result[name] = _number(settings[name], label=f"{label}.{name}", minimum=0.0, below=below)
            if result[name] in {0.0, 1.0}:
                message = f"{label}.{name} must be positive and change the parent's value, got {result[name]:g}."
                raise ValueError(message)
    if "heating" in settings:
        rises = _keys(settings["heating"], {"rise_K"}, label=f"{label}.heating")["rise_K"]
        if not isinstance(rises, list):
            message = f"{label}.heating.rise_K must be a list with one rise per knot of the inlet schedule, got {rises!r}."
            raise ValueError(message)
        result["heating"] = {"rise_K": [_number(rise, label=f"{label}.heating.rise_K", minimum=0.0, below=float("inf")) for rise in rises]}
    return result


def load_replay_plan(path: Path | str) -> ReplayPlan:
    """
    Load one replay configuration.

    Raises
    ------
    ValueError
        If the file is no valid YAML, a key is unknown, missing or repeated, a case appears twice, a variant changes
        nothing, or one variant name stands for two different settings.

    Notes
    -----
    A heater plan belongs to the weather of its case, so one variant name may hold another plan in every case.

    """
    source = Path(path)
    try:
        document = config_service.load_unique_key_yaml(source.read_bytes(), path=source)
    except yaml.YAMLError as error:
        message = f"Replay configuration is no valid YAML: {source}: {error}"
        raise ValueError(message) from error
    content = _keys(document, {"source", "runs"}, label=str(source))
    source_name = common.paths.validate_logical_name(content["source"], label="source")
    if not isinstance(content["runs"], list) or not content["runs"]:
        message = f"{source} needs a non-empty list of runs."
        raise ValueError(message)
    runs: list[ReplayRun] = []
    cases: set[str] = set()
    named: dict[str, dict[str, Any]] = {}
    for position, value in enumerate(content["runs"]):
        label = f"runs[{position}]"
        entry = _keys(value, {"cases", "variants"}, label=label)
        if not isinstance(entry["cases"], list) or not entry["cases"] or not isinstance(entry["variants"], dict) or not entry["variants"]:
            message = f"{label} needs a non-empty list of cases and a non-empty mapping of variants."
            raise ValueError(message)
        variants: dict[str, dict[str, Any]] = {}
        for name, settings in entry["variants"].items():
            if not isinstance(name, str) or _VARIANT_PATTERN.fullmatch(name) is None:
                message = f"{label} has the variant name {name!r}; use lower-case letters, digits and single underscores."
                raise ValueError(message)
            variants[name] = _variant_settings(settings, label=f"{label}.variants.{name}")
            common_to_cases = {key: value for key, value in variants[name].items() if key != "heating"} | {"heated": "heating" in variants[name]}
            if named.setdefault(name, common_to_cases) != common_to_cases:
                message = f"Variant {name!r} stands for two different settings in {source}."
                raise ValueError(message)
        for case in entry["cases"]:
            if not isinstance(case, str) or _CASE_PATTERN.fullmatch(case) is None or case in cases:
                message = f"{label} needs cases named <material>/case_NNNN, each once in the file, got {case!r}."
                raise ValueError(message)
            cases.add(case)
            runs.extend(ReplayRun(case, name, settings) for name, settings in variants.items())
    return ReplayPlan(common.paths.validate_logical_name(source.stem, label="replay_name"), source_name, tuple(runs))


def _load_record(path: Path) -> dict[str, Any]:
    """Return one record this module wrote."""
    return json.loads(path.read_text(encoding="utf-8"))


def _failure_path(directory: Path) -> Path:
    """Return the record of a failed run, beside the directory its result would have."""
    return directory.with_name(f"{directory.name}.failed.json")


def replay_states(plan: ReplayPlan, *, storage_root: Path | str | None = None) -> tuple[RunState, ...]:
    """Return the state of every run; a finished result of another Source or variant under the same name is refused."""
    root = common.paths.resolve_generation_replay_directory(plan.name, storage_root=storage_root)
    states: list[RunState] = []
    for run in plan.runs:
        directory = root / run.label
        if (directory / RESULT_FILENAME).is_file():
            record = _load_record(directory / RESULT_FILENAME)
            if record["parent"]["source"] != plan.source or record["variant"] != run.settings:
                message = f"{directory} holds the result of other settings; give the changed variant a new name."
                raise ValueError(message)
            states.append(RunState(run, "done"))
        elif _failure_path(directory).is_file():
            states.append(RunState(run, "failed", _load_record(_failure_path(directory))["reason"]))
        else:
            states.append(RunState(run, "missing"))
    return tuple(states)


def _frozen_campaign(plan: ReplayPlan, *, storage: Path) -> config_service.CampaignConfig:
    """Return the campaign the parent cases were solved with, from its frozen plan."""
    run_id = f"source~{profiles.TRANSIENT_DRYING_PROFILE}~{plan.source}"
    manifest = campaign_evidence.load_campaign_run(run_id, storage_root=storage)
    return lifecycle_service.campaign_from_frozen_run(manifest, storage_root=storage)


def comsol_module(plan: ReplayPlan, *, storage_root: Path | str | None = None) -> str:
    """Return the environment module of the COMSOL version the parent cases were solved with, for the job that solves the replays."""
    campaign = _frozen_campaign(plan, storage=common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve())
    (command,) = campaign.batches[0].execution_values["runtime"]["module_initialization"]
    return str(command).removeprefix("module load ")


def _solver_template(parent: templates.ResolvedTemplateIdentity, solver: str) -> templates.ResolvedTemplateIdentity:
    """Return the template of a solver beside the parent's, which must compute the same formulas with the settings of that solver."""
    filename, settings = _SOLVERS[solver]
    relative = Path(parent.relative_path).with_name(filename)
    template = templates.resolve_template_identity(relative.as_posix())
    if templates.read_template_formulas(template) != templates.read_template_formulas(parent):  # the global parameters are among them
        message = f"{relative} does not hold the model of {parent.relative_path}; build it again from that template (docs/03 «Replays»)."
        raise ValueError(message)
    held = {name: value for name, value in templates.read_template_newton_settings(template).items() if name in settings}
    if held != settings:
        message = f"{relative} does not hold the {solver} settings {settings}, but {held}."
        raise ValueError(message)
    return template


def admit_parents(plan: ReplayPlan, runs: Sequence[ReplayRun], *, storage: Path) -> dict[str, _Parent]:
    """Admit every parent of ``runs`` with its digests and refuse a variant that its grid or template cannot carry."""
    campaign = _frozen_campaign(plan, storage=storage)
    for solver in sorted({run.settings["solver"] for run in runs if "solver" in run.settings}):
        _solver_template(campaign.template, solver)
    if any("relative_tolerance" in run.settings for run in runs):
        parameters = templates.read_template_parameters(campaign.template)
        if comsol_service.RELATIVE_TOLERANCE_PARAMETER not in parameters:
            message = (
                f"The template {campaign.template.relative_path} declares no parameter {comsol_service.RELATIVE_TOLERANCE_PARAMETER!r}; "
                "relative_tolerance would have no effect, so nothing was started."
            )
            raise ValueError(message)
    parents: dict[str, _Parent] = {}
    for case in dict.fromkeys(run.case for run in runs):
        material, case_id = case.split("/")
        index = int(case_id.removeprefix("case_"))
        config = next((batch for batch in campaign.batches if batch.material_family == material and index in batch.case_indices), None)
        if config is None or config.case_id(index) != case_id:
            message = f"Source {plan.source} has no case {case}."
            raise ValueError(message)
        metadata = common.paths.resolve_generation_batch_metadata_directory(config.batch_storage_name, storage_root=storage)
        reference = admission_service.admit_input_case_evidence(metadata, index)
        if not common.paths.resolve_generation_case_result_directory(reference.case_directory.parent).is_dir():
            message = f"Case {case} of Source {plan.source} has no published result."
            raise ValueError(message)
        parents[case] = _Parent(config, reference)
    for run in runs:
        rises, knots = run.settings.get("heating", {}).get("rise_K"), _schedule_knots(parents[run.case].config).size
        if rises is not None and len(rises) != knots:
            message = f"{run.label}: heating.rise_K needs one rise for each of the {knots} knots of the inlet schedule, got {len(rises)}."
            raise ValueError(message)
        mesh, grid = run.settings.get("mesh"), parents[run.case].config.scientific_values["grid"]
        if mesh is None:
            continue
        sizes = [(int(grid[name]), mesh[name]) for name in ("nx", "ny")]
        if any(nodes > parent for parent, nodes in sizes) or all(nodes == parent for parent, nodes in sizes):
            message = f"{run.label}: the mesh {mesh} must be coarser than the parent grid {[parent for parent, _ in sizes]}."
            raise ValueError(message)
    return parents


def _replay_config(config: config_service.GenerationConfig, settings: Mapping[str, Any]) -> config_service.GenerationConfig:
    """Return the parent's configuration with the template of the variant's solver and its mesh and export grid."""
    if "solver" in settings:
        config = replace(config, template=_solver_template(config.template, settings["solver"]))
    if "mesh" not in settings:
        return config
    grid = {**config.scientific_values["grid"], **settings["mesh"]}
    grid["dx"], grid["dy"] = grid["Lx"] / (grid["nx"] - 1), grid["Ly"] / (grid["ny"] - 1)
    return replace(config, scientific_values={**config.scientific_values, "grid": grid})


def _schedule_knots(config: config_service.GenerationConfig) -> np.ndarray:
    """Return the times in h of the canonical inlet knots."""
    science = config.scientific_values
    return np.asarray(science.get("schedule_time", science["time"])["regular_times"], dtype=np.float64)


def _case_inlet(parent: _Parent, payload: Mapping[str, Any], stored: case_service.StoredCaseInputs) -> CaseInlet:
    """Return the weather and the heater of an admitted case."""
    if stored.schedule is None:
        message = f"Case {parent.reference.case_id} has no stored inlet schedule."
        raise ValueError(message)
    science, values, diagnostics = parent.config.scientific_values, payload["sampled_values"], payload["schedule_diagnostics"]
    ramp_duration_h = float(science["boundary_schedule"]["startup_ramp"]["duration_h"])
    knots = schedule_service.canonical_knot_rows(
        stored.schedule, diagnostics["boundary_handoff"], knot_times=_schedule_knots(parent.config), ramp_duration_h=ramp_duration_h
    )
    return CaseInlet(
        hours=knots[:, 0],
        outside_temperature=np.asarray(diagnostics["source_air_temperature_K"], dtype=np.float64),
        humidity_ratio=knots[:, 2],
        start_hour=float(values["weather.start_hour"]),
        inlet_cap=float(values["heater.inlet_cap"]),
        pressure=float(science["scientific_fixed_values"]["p_ref"]),
        start_row=stored.schedule[0],
        ramp_duration_h=ramp_duration_h,
        parameter_registry=science["material"]["parameter_registry"],
    )


def case_inlets(source: str, cases: Sequence[str], *, storage: Path) -> dict[str, CaseInlet]:
    """Admit the cases ``<material>/<case id>`` of one published Source and return the weather and the heater of each."""
    parents = admit_parents(ReplayPlan("case-inlets", source, ()), [ReplayRun(case, "parent", {}) for case in cases], storage=storage)
    inlets = {}
    for case, parent in parents.items():
        payload = parent.reference.case_payload()
        inlets[case] = _case_inlet(parent, payload, case_service.read_case_inputs(parent.reference.case_directory, payload))
    return inlets


def _heated_schedule(
    parent: _Parent, payload: Mapping[str, Any], stored: case_service.StoredCaseInputs, rise_K: Sequence[float]
) -> schedule_service.ComsolBoundarySchedule:
    """Rebuild the parent's COMSOL table on its stored weather with the inlet temperature of another heater plan."""
    science, values, diagnostics = parent.config.scientific_values, payload["sampled_values"], payload["schedule_diagnostics"]
    inlet = _case_inlet(parent, payload, stored)
    return schedule_service.build_comsol_boundary_schedule(
        schedule_service.Schedule(
            values=inlet.knot_rows(inlet.outside_temperature, inlet.humidity_ratio, rise_K),
            metadata={name: value for name, value in diagnostics.items() if name != "boundary_handoff"},
        ),
        science["boundary_schedule"]["startup_ramp"],
        initial_temperature=float(values["T_init"]),
        initial_dry_basis_moisture=stored.fields["X_0_db_field"],
        bed_y_coordinates=stored.fields["y"],
        oswin_parameters={name: values[name] for name in ("A_osw", "B_osw", "C_osw")},
        pressure=inlet.pressure,
        output_time_contract=science["time"] if "schedule_time" in science else None,
    )


def _replay_inputs(parent: _Parent, settings: Mapping[str, Any]) -> tuple[case_service.StoredCaseInputs, Mapping[str, Any]]:
    """Return the parent's stored inputs with the pressure and heating of the variant, and the matching schedule diagnostics."""
    payload = parent.reference.case_payload()
    stored = case_service.read_case_inputs(parent.reference.case_directory, payload)
    fields, schedule, diagnostics = dict(stored.fields), stored.schedule, payload["schedule_diagnostics"]
    if "inlet_pressure_factor" in settings:
        fields["p_in_bc"] = fields["p_in_bc"] * settings["inlet_pressure_factor"]
    if "heating" in settings:
        table = _heated_schedule(parent, payload, stored, settings["heating"]["rise_K"])
        schedule, diagnostics = table.values, table.metadata
    return case_service.StoredCaseInputs(fields=fields, scalars=stored.scalars, schedule=schedule), diagnostics


def _read_states(case_file: Path, *, dry_limit: float) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return the states of one converted case with the exact stop as last time, and when it reached the drying target."""
    with h5py.File(case_file, "r") as handle:

        def read(name: str) -> np.ndarray:
            return np.asarray(handle[name])

        stop = float(read("exact_stop/time")[0]) if "exact_stop" in handle else None
        wet = read("global/values")[:, profiles.GLOBAL_FIELD_NAMES.index("f_wet_dm")]
        drying_time, reached, times = domain.time_axis.stored_series_crossing(read("time"), stop, wet, dry_limit)
        fields = read("transient/fields")
        if stop is not None:
            fields = np.concatenate((fields, read("exact_stop/fields")[np.newaxis]))
        static = read("static/fields")
        arrays = {"times_h": times, "x": read("coords/x"), "y": read("coords/y")}
    arrays |= {name: fields[:, channel] for channel, name in enumerate(profiles.TRANSIENT_FIELD_NAMES)}
    arrays |= {name: static[profiles.TRANSIENT_STATIC_FIELD_NAMES.index(name)] for name in _AIRFLOW_FIELDS}
    return arrays, {"target_reached": reached, "drying_time_h": drying_time, "simulated_end_h": float(times[-1])}


def _comsol_version(config: config_service.GenerationConfig, execution: batch_runtime.ExecutionResult) -> str:
    """Return the COMSOL version that the header of the airflow export names."""
    role = profiles.STEADY_FLOW_EXPORT_ROLE
    contract = next(item for item in config.scientific_values["output_contract"]["exports"] if item["role"] == role)
    path = next(Path(item.source_path) for item in execution.exports if item.role == role)
    table = spreadsheet_contract.read_comsol_spreadsheet(path, delimiter=str(contract["delimiter"]), include_values=False)
    return str(table.metadata["Version"])


def _publish(directory: Path, arrays: Mapping[str, np.ndarray], record: Mapping[str, Any]) -> None:
    """Write one result beside its final place and move it there whole; an existing result makes the move fail."""
    staging = workspace_service.create_publication_staging(directory.parent)
    try:
        staged = staging / directory.name
        staged.mkdir()
        with h5py.File(staged / STATES_FILENAME, "w") as handle:
            for name, values in arrays.items():
                handle.create_dataset(name, data=values, compression="gzip", shuffle=True)
        digest = common.serialization.file_sha256(staged / STATES_FILENAME)
        common.serialization.atomic_write_json(staged / RESULT_FILENAME, {**record, "states_sha256": digest})
        staged.rename(directory)
    finally:
        workspace_service.cleanup_publication_staging(staging, publication_root=directory.parent)


def _solve(plan: ReplayPlan, run: ReplayRun, parent: _Parent, directory: Path, *, slot: int, storage: Path, work_root: Path | str | None) -> None:
    """Prepare, solve and publish one replay and remove its scratch directory."""
    config, reference = _replay_config(parent.config, run.settings), parent.reference
    inputs, diagnostics = _replay_inputs(parent, run.settings)
    scratch: preparation_service.PreparedCase | preparation_service.CasePreparationError | None = None
    try:
        try:
            scratch = prepared = preparation_service.prepare_replay_work_directory(
                config, reference, inputs, diagnostics, storage_root=storage, work_root=work_root
            )
        except preparation_service.CasePreparationError as error:
            scratch = error
            raise
        execution = batch_runtime.execute_prepared_case(
            config,
            prepared,
            cores_per_case=int(config.execution_values["cluster"]["cores_per_case"]),
            worker_slot=slot,
            scheduler_kind="slurm",
            relative_tolerance=run.settings.get("relative_tolerance"),
        )
        dry_limit = float(config.scientific_values["scientific_fixed_values"]["f_wet_dm_max"])
        arrays, end = _read_states(execution.canonical_case.path, dry_limit=dry_limit)
        timing = execution.timing
        record = {
            "parent": {
                "source": plan.source,
                "case": run.case,
                "case_input_id": reference.case_input_id,
                "case_json_sha256": reference.case_json_sha256,
                "input_store_sha256": reference.store_identity.sha256,
            },
            "variant": run.settings,
            "template_sha256": config.template_sha256,
            "code": {"git_commit": source_contract.required_git_commit(), "source_tree": common.paths.source_tree_id()},
            **end,
            "wall_seconds": {
                "airflow": timing["comsol_stationary_airflow_seconds"],
                "drying": timing["comsol_transient_drying_seconds"],
                "both": timing["comsol_scientific_solver_seconds"],
                "comsol_process": timing["comsol_process_seconds"],
            },
            "cores": timing["requested_cores"],
            "node": timing["hostname"],
            "comsol_version": _comsol_version(config, execution),
        }
        _publish(directory, arrays, record)
    finally:
        if scratch is not None:
            with suppress(OSError):  # a leftover of the scratch root must not turn a published result into a failure
                workspace_service.cleanup_case_workspace(scratch.work_directory, work_root=scratch.work_root)


def _require_same_solver_templates(finished: Sequence[ReplayRun], parents: Mapping[str, _Parent], *, root: Path) -> None:
    """Refuse to continue a configuration whose finished replays ran another template of their solver than the one installed now."""
    campaign_template = next(iter(parents.values())).config.template
    for run in finished:
        solver = run.settings.get("solver")
        if solver and _load_record(root / run.label / RESULT_FILENAME)["template_sha256"] != _solver_template(campaign_template, solver).sha256:
            message = f"{run.label} ran another {solver} template than the installed one; solve the cases under a new configuration name."
            raise ValueError(message)


def run_replays(
    plan: ReplayPlan, *, workers: int, storage_root: Path | str | None = None, work_root: Path | str | None = None
) -> tuple[RunState, ...]:
    """
    Solve every run without a result, ``workers`` at a time, and return the state of all runs.

    Parameters
    ----------
    plan : ReplayPlan
        Loaded replay configuration.
    workers : int
        Number of COMSOL processes side by side, each with the cores per case of the parent campaign.
    storage_root, work_root : Path | str | None
        Storage and scratch roots; without a scratch root ``TMPDIR`` of the Slurm job applies.

    Returns
    -------
    tuple[RunState, ...]
        State of every run after this call; a run that a cancellation ended or never started stays ``missing``.

    Raises
    ------
    FileNotFoundError, ValueError
        If the Source, a stored input or its digest, the mesh or the template does not admit a missing run; no run was
        started then.
    RuntimeError
        If the launcher named no source commit; no run was started then.
    FileLockUnavailableError
        If another process runs the same configuration.

    """
    if workers < 1:
        message = f"workers must be at least 1, got {workers}."
        raise ValueError(message)
    source_contract.required_git_commit()
    storage = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    root = common.paths.resolve_generation_replay_directory(plan.name, storage_root=storage)
    locks = common.paths.get_generation_state_root(storage_root=storage) / common.paths.GENERATION_LOCKS_DIRNAME

    def attempt(slot: int, run: ReplayRun, parent: _Parent) -> None:
        if batch_runtime.runtime_cancellation_requested():
            return
        directory = root / run.label
        _failure_path(directory).unlink(missing_ok=True)  # a retry that is cancelled leaves the run open, not failed
        try:
            _solve(plan, run, parent, directory, slot=slot, storage=storage, work_root=work_root)
        except batch_runtime.CaseInterruptedError:
            print(f"{run.label}: interrupted", flush=True)
        except Exception as error:  # noqa: BLE001 -- one failed run is recorded and must not stop the others
            reason = f"{type(error).__name__}: {error}"
            common.serialization.atomic_write_json(_failure_path(directory), {"reason": reason})
            print(f"{run.label}: failed: {reason}", flush=True)
        else:
            print(f"{run.label}: done", flush=True)

    with common.locking.exclusive_file_lock(locks / f"replays~{plan.name}.lock", blocking=False):
        states = replay_states(plan, storage_root=storage)
        open_runs = [state.run for state in states if state.state != "done"]
        if open_runs:
            parents = admit_parents(plan, open_runs, storage=storage)
            _require_same_solver_templates([state.run for state in states if state.state == "done"], parents, root=root)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for future in [pool.submit(attempt, slot, run, parents[run.case]) for slot, run in enumerate(open_runs)]:
                    future.result()
        return replay_states(plan, storage_root=storage)


def load_replay_result(directory: Path | str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Return the arrays and the record of one finished replay.

    Parameters
    ----------
    directory : Path | str
        Result directory ``<config name>/<material>/<case id>/<variant>``.

    Returns
    -------
    tuple[dict[str, numpy.ndarray], dict[str, Any]]
        ``times_h`` (h, the exact stop last), the nodes ``x`` and ``y`` (m), ``T``, ``phi``, ``w_surf`` and ``w_int`` as
        ``(time, y, x)``, and ``u``, ``v`` and ``p`` as ``(y, x)`` in SI units; then the content of ``result.json``.

    Raises
    ------
    ValueError
        If ``states.h5`` differs from the digest in the record.

    """
    path = Path(directory)
    record = _load_record(path / RESULT_FILENAME)
    if common.serialization.file_sha256(path / STATES_FILENAME) != record["states_sha256"]:
        message = f"Replay states differ from their recorded digest: {path / STATES_FILENAME}"
        raise ValueError(message)
    with h5py.File(path / STATES_FILENAME, "r") as handle:
        return {str(name): np.asarray(values) for name, values in handle.items()}, record
