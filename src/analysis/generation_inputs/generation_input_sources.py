"""Present canonical input-generated batches as scientific datasets.

Responsibilities:
  - Discover manifest-admitted input batches without exposing completed raw, one dataset per batch of one campaign
  - Admit selected cases lazily, cache empirical dataset diagnostics, and keep the storage root the discovery read
  - Rate campaign candidates per material, declared sampling role (else domain profile) and origin, listed by material in
    the display order of the campaign's frozen plan (ID materials, then held-out test-only ones, each by display label) and
    then by role in the design order, and name the campaign of a Dataset from its batch locator
  - Carry each candidate's design recipe and list a point-list Source's candidates under the ``point_list`` label, without a
    design and outside every Sobol design size; label a point-list input batch and its means the same way

Design principles:
  - A dataset is identified by its task and batch storage name, so two campaigns of one scientific configuration stay apart
  - Dataset means always use every discovered case in the dataset
  - Visible labels remain concise while selector values retain canonical keys

This module does NOT:
  - Refresh sources, generate inputs, or inspect completed simulation output
  - Compute scientific formulas, render plots, or resample persisted inputs

Notes:
  Discovery products:
    - GenerationInputDatasetCatalog holds the admitted input batches and loads case diagnostics lazily for selected views.
    - CampaignOutcomeCatalog is a separate candidate-lifecycle view joined to admitted input metadata; its rows do not change canonical input-dataset
      membership.

"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypeAlias

import numpy as np
import pandas as pd

from src import common
from src.analysis.presentation import analysis_dataset_selection as dataset_selection
from src.analysis.presentation import analysis_display_labels as display_labels
from src.generation.cases import generation_cases_admission as admission
from src.generation.cases.generation_cases_sampling import SOBOL_DESIGN_RECIPES
from src.generation.contracts import generation_contracts_profiles as profiles
from src.generation.contracts import generation_contracts_vocabulary as vocabulary
from src.generation.publication import generation_publication_catalog as campaign_catalog

from . import generation_input_diagnostics as diagnostics
from . import generation_input_labels as labels
from . import generation_input_tables as tables

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

DatasetKey: TypeAlias = tuple[str, str]  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects
CaseKey: TypeAlias = tuple[str, str, str]  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects

DEFAULT_MAX_CACHED_CASES: Final = 24
DEFAULT_MAX_CACHED_DATASETS: Final = 2
CASE_KEY_PARTS: Final = 3
_CANDIDATE_COLUMNS: Final = (
    "material_family",
    "sampling_regime",
    "domain_profile",
    "case_id",
    "origin",
    "outcome",
    "selected",
    "design_key",
    "duration_seconds",
)
# Candidate rates group by material, declared sampling role (else domain profile) and origin, never by the exact design: one
# design is one candidate.
_RATE_KEYS: Final = ("material_family", "sampling_regime", "origin")


@dataclass(frozen=True, slots=True)
class GenerationInputDataset:
    """Describe one admitted input batch of one campaign and its cases in case order."""

    source: admission.InputSource
    profile_id: str
    batch_storage_name: str
    material_family: str
    sampling_regime: str
    campaign_purpose: str
    cases: tuple[admission.InputCaseReference, ...]


def dataset_key(dataset: GenerationInputDataset) -> DatasetKey:
    """Return the immutable profile-qualified storage name of one dataset; campaigns of one configuration share a batch identity, never this."""
    return dataset.profile_id, dataset.batch_storage_name


def case_key(
    dataset: GenerationInputDataset,
    reference: admission.InputCaseReference,
) -> CaseKey:
    """Return one dataset-qualified immutable case-input key."""
    return (*dataset_key(dataset), reference.case_input_id)


def case_display_label(reference: admission.InputCaseReference) -> str:
    """Return the numeric-only visible case selector label."""
    return str(reference.case_index)


def _build_dataset(source: admission.InputSource) -> GenerationInputDataset:
    """Return the dataset of one discovered source."""
    return GenerationInputDataset(
        source=source,
        profile_id=source.profile_id,
        batch_storage_name=source.batch_storage_name,
        material_family=source.material_family,
        # A point list's support batches (``test``, ``parameter_ood``) are bookkeeping, not Sobol regimes: its datasets carry one label.
        sampling_regime=source.sampling_regime if source.design_recipe in SOBOL_DESIGN_RECIPES else display_labels.POINT_LIST_REGIME,
        campaign_purpose=source.campaign_purpose,
        cases=source.cases,
    )


class GenerationInputDatasetCatalog:
    """Own immutable input datasets and bounded lazy diagnostic caches."""

    def __init__(
        self,
        discovery: admission.InputSourceDiscovery,
        *,
        max_cached_cases: int = DEFAULT_MAX_CACHED_CASES,
        max_cached_datasets: int = DEFAULT_MAX_CACHED_DATASETS,
        outcomes: CampaignOutcomeCatalog | None = None,
        storage_root: Path | None = None,
    ) -> None:
        """
        Take every input batch of one manifest-first discovery as one dataset.

        Completed-raw sources are deliberately excluded. Dataset membership is
        never truncated because every empirical mean must use all its cases.
        ``storage_root`` is the root the discovery read, from which views write
        input locations; a catalog built from discovery evidence alone has none.
        """
        if not isinstance(discovery, admission.InputSourceDiscovery):
            msg = "Generation-input catalogs require InputSourceDiscovery evidence."
            raise TypeError(msg)
        for name, value in (
            ("max_cached_cases", max_cached_cases),
            ("max_cached_datasets", max_cached_datasets),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                msg = f"{name} must be a positive integer."
                raise ValueError(msg)
        self.outcomes = outcomes or CampaignOutcomeCatalog(())
        self.storage_root = storage_root
        self._datasets = tuple(_build_dataset(source) for source in discovery.sources if source.source_kind == "input_generated" and source.cases)
        empty_issues = tuple(
            admission.InputDiscoveryIssue(
                source.source_id,
                source.directory,
                "input-generated batch has no case references",
            )
            for source in discovery.sources
            if source.source_kind == "input_generated" and not source.cases
        )
        self._issues = (*discovery.issues, *empty_issues)
        self._max_cached_cases = max_cached_cases
        self._max_cached_datasets = max_cached_datasets
        self._case_cache: OrderedDict[
            CaseKey,
            diagnostics.GenerationInputDiagnostics,
        ] = OrderedDict()
        self._dataset_cache: OrderedDict[
            DatasetKey,
            diagnostics.DatasetDiagnostics,
        ] = OrderedDict()

    @property
    def datasets(self) -> tuple[GenerationInputDataset, ...]:
        """Return canonical datasets in deterministic discovery order."""
        return self._datasets

    @property
    def issues(self) -> tuple[admission.InputDiscoveryIssue, ...]:
        """Return compact invalid-input evidence from notebook discovery."""
        return self._issues

    @property
    def profiles(self) -> tuple[str, ...]:
        """Return represented maintained profiles in stable dataset order."""
        return tuple(dict.fromkeys(dataset.profile_id for dataset in self._datasets))

    @staticmethod
    def _build_labels(
        datasets: tuple[GenerationInputDataset, ...],
    ) -> dict[DatasetKey, str]:
        """Delegate complete visible-label construction to its presentation owner."""
        display_metadata = tuple(
            labels.DatasetLabelMetadata(
                profile_id=dataset.profile_id,
                material_family=dataset.material_family,
                sampling_regime=dataset.sampling_regime,
                campaign_purpose=dataset.campaign_purpose,
                source_identity=dataset.source.source_id.removeprefix("input-"),
            )
            for dataset in datasets
        )
        display_labels = labels.dataset_display_labels(display_metadata)
        return {
            dataset_key(dataset): label
            for dataset, label in zip(
                datasets,
                display_labels,
                strict=True,
            )
        }

    def dataset(self, key: DatasetKey) -> GenerationInputDataset:
        """Resolve one canonical dataset key exactly."""
        matches = tuple(dataset for dataset in self._datasets if dataset_key(dataset) == key)
        if len(matches) != 1:
            msg = f"Generation-input dataset is unavailable or ambiguous: {key!r}."
            raise ValueError(msg)
        return matches[0]

    def reference(self, key: CaseKey) -> admission.InputCaseReference:
        """Resolve one unique dataset-qualified case reference."""
        if len(key) != CASE_KEY_PARTS:
            msg = "Generation-input case key is malformed."
            raise ValueError(msg)
        dataset = self.dataset((key[0], key[1]))
        matches = tuple(reference for reference in dataset.cases if reference.case_input_id == key[2])
        if len(matches) != 1:
            msg = f"Generation-input case is unavailable or ambiguous: {key!r}."
            raise ValueError(msg)
        return matches[0]

    def dataset_options(
        self,
        *,
        profile_ids: Iterable[str] | None = None,
    ) -> tuple[tuple[str, DatasetKey], ...]:
        """Return concise dataset labels and canonical internal keys."""
        allowed = None if profile_ids is None else frozenset(profile_ids)
        visible = tuple(dataset for dataset in self._datasets if allowed is None or dataset.profile_id in allowed)
        labels = self._build_labels(visible)
        return tuple((labels[dataset_key(dataset)], dataset_key(dataset)) for dataset in visible)

    def case_options(
        self,
        key: DatasetKey,
    ) -> tuple[tuple[str, CaseKey], ...]:
        """Return numeric-only labels for every unique dataset case."""
        dataset = self.dataset(key)
        return tuple(
            (
                case_display_label(reference),
                case_key(dataset, reference),
            )
            for reference in dataset.cases
        )

    def load(self, key: CaseKey) -> diagnostics.GenerationInputDiagnostics:
        """Admit one selected input case and update the bounded LRU cache."""
        cached = self._case_cache.pop(key, None)
        if cached is not None:
            self._case_cache[key] = cached
            return cached
        reference = self.reference(key)
        record = diagnostics.build_case_diagnostics(admission.admit_input_case_reference(reference))
        self._case_cache[key] = record
        while len(self._case_cache) > self._max_cached_cases:
            self._case_cache.popitem(last=False)
        return record

    def load_dataset(
        self,
        key: DatasetKey,
    ) -> tuple[diagnostics.GenerationInputDiagnostics, ...]:
        """Load all unique cases from one dataset without display truncation."""
        dataset = self.dataset(key)
        return tuple(self.load(case_key(dataset, reference)) for reference in dataset.cases)

    def dataset_diagnostics(
        self,
        key: DatasetKey,
    ) -> diagnostics.DatasetDiagnostics:
        """Return cached empirical means over every unique dataset case."""
        cached = self._dataset_cache.pop(key, None)
        if cached is not None:
            self._dataset_cache[key] = cached
            return cached
        # The means carry their dataset's label, which names a point list instead of the support regime its cases record.
        summary = replace(diagnostics.build_dataset_diagnostics(self.load_dataset(key)), sampling_regime=self.dataset(key).sampling_regime)
        self._dataset_cache[key] = summary
        while len(self._dataset_cache) > self._max_cached_datasets:
            self._dataset_cache.popitem(last=False)
        return summary


def discover_generation_input_datasets(
    storage_root: Path | str | None = None,
    *,
    max_cached_cases: int = DEFAULT_MAX_CACHED_CASES,
    max_cached_datasets: int = DEFAULT_MAX_CACHED_DATASETS,
) -> GenerationInputDatasetCatalog:
    """
    Discover every valid input batch once, each as one dataset.

    Discovery is performed when the notebook cell executes. It never refreshes,
    generates inputs, or admits completed-raw publications.
    """
    root = common.paths.get_storage_root(storage_root=storage_root).expanduser().resolve()
    discovery = admission.discover_input_batches(root, validation_depth="evidence")
    return GenerationInputDatasetCatalog(
        discovery,
        max_cached_cases=max_cached_cases,
        max_cached_datasets=max_cached_datasets,
        outcomes=discover_campaign_outcomes(root, discovery),
        storage_root=root,
    )


@dataclass(frozen=True, slots=True)
class CampaignOutcomeCatalog:
    """Retain one bounded discovery checkpoint without payload-array reads, with each campaign's frozen design sizes by (task, source name)."""

    rows: tuple[dict[str, Any], ...]
    issues: tuple[str, ...] = ()
    designs: Mapping[tuple[str, str], Mapping[str, Mapping[str, int]]] = field(default_factory=dict)


def discover_campaign_outcomes(storage_root: Path, discovery: admission.InputSourceDiscovery) -> CampaignOutcomeCatalog:
    """Join immutable candidate decisions to already admitted input metadata."""
    references = {
        str((reference.case_directory / "case.json").relative_to(storage_root)): reference
        for source in discovery.sources
        for reference in source.cases
        if reference.case_directory.is_relative_to(storage_root)
    }
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    designs: dict[tuple[str, str], Mapping[str, Mapping[str, int]]] = {}
    for task in profiles.available_profiles():
        try:
            campaigns = campaign_catalog.list_campaigns(task, storage_root=storage_root)
        except (OSError, ValueError, TypeError, KeyError) as error:
            issues.append(f"{task}: {error}")
            continue
        for campaign in campaigns:
            name = campaign["source_name"]
            # Design sizes, the held-out inference and the rates by regime describe Sobol designs only; a point list is listed per case.
            sobol = campaign["design_recipe"] in SOBOL_DESIGN_RECIPES
            if sobol:
                designs[task, name] = campaign["original_design_sizes"]
            try:
                candidates = campaign_catalog.list_campaign_cases(task, name, storage_root=storage_root)
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append(f"{task}/{name}: {error}")
                continue
            for candidate in candidates:
                row = dict(candidate) | {"design_recipe": campaign["design_recipe"]}
                if not sobol:
                    row["sampling_regime"] = display_labels.POINT_LIST_REGIME
                input_locator = row.get("input_case_relative")
                reference = references.get(input_locator) if isinstance(input_locator, str) else None
                if reference is not None:
                    payload = reference.case_payload()
                    row["parameters"] = payload["sampled_values"]
                    row["parameter_units"] = payload["sampled_units"]
                    row["case_input_id"] = reference.case_input_id
                    row["simulation_case_id"] = reference.simulation_case_id
                    row["input_admission"] = "metadata admitted; adapter bytes checked when selected"
                else:
                    row["input_admission"] = "no admitted input metadata at this checkpoint"
                rows.append(row)
    return CampaignOutcomeCatalog(tuple(rows), tuple(issues), designs)


def query_campaign_outcomes(
    catalog: CampaignOutcomeCatalog,
    *,
    task: str,
    source_name: str,
    material_family: str | None = None,
    outcome: str | None = None,
    origin: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Select exact candidate evidence without changing success membership."""
    if outcome not in {None, "pending", "successful", "failed"}:
        message = "Outcome filter must be pending, successful, failed, or None."
        raise ValueError(message)
    filters = {"task": task, "source_name": source_name, "material_family": material_family, "outcome": outcome, "origin": origin}
    return tuple(row for row in catalog.rows if all(value is None or row.get(key) == value for key, value in filters.items()))


def campaign_outcome_table(rows: Iterable[Mapping[str, Any]]) -> tables.CampaignOutcomeTable:
    """
    Project attempts and scientific outcomes separately for human inspection, then every sampled parameter as its own column.

    The table's ``metadata.parameter_units`` holds, as a read-only mapping, the persisted unit of each sampled parameter, for the
    display headers. A column carries one unit: candidates that record one parameter in different units, or without a unit beside
    one, raise ``ValueError``.
    """
    records = []
    units: dict[str, str] = {}
    for row in rows:
        failure = row.get("failure") or {}
        parameters = row.get("parameters")
        recorded = row.get("parameter_units")
        for name in parameters if isinstance(parameters, Mapping) else ():
            unit = str(recorded.get(name, "")) if isinstance(recorded, Mapping) else ""
            if units.setdefault(str(name), unit) != unit:
                message = f"Sampled parameter {name!r} is recorded in the units {units[str(name)]!r} and {unit!r}; a candidate column takes one unit."
                raise ValueError(message)
        records.append(
            {
                **{key: row.get(key) for key in _CANDIDATE_COLUMNS},
                # A point list has no Sobol design: the key of its support batch (``test:3``) would read as one.
                **({} if row.get("design_recipe") in SOBOL_DESIGN_RECIPES else {"design_key": None}),
                "attempts": len(row.get("attempts", ())),
                "failure_stage": failure.get("stage"),
                "failure_class": failure.get("class"),
                "reason_code": failure.get("reason_code"),
                "input_admission": row.get("input_admission"),
                **(dict(parameters) if isinstance(parameters, Mapping) else {}),
            }
        )
    return tables.CampaignOutcomeTable(pd.DataFrame(records), tables.CampaignOutcomeMetadata(MappingProxyType(units)))


def dataset_campaign(dataset: GenerationInputDataset) -> tuple[str, str]:
    """Return the (task, Source name) of the campaign that owns ``dataset``, decoded from its validated batch locator."""
    task, source_name, _material, _regime = common.paths.campaign_batch_parts(dataset.batch_storage_name)
    return task, source_name


def _rate_group(row: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return the rate group of one candidate: its material, its declared role or, without one, its domain profile, and its origin."""
    role = row.get("sampling_regime")
    return str(row["material_family"]), str(row["domain_profile"] if role is None else role), str(row["origin"])


def campaign_material_order(designs: Mapping[str, Mapping[str, int]]) -> tuple[str, ...]:
    """
    Return the materials of a campaign's frozen design sizes by role (``dataset_selection.EVALUATION_GROUP_ORDER``), then by display label.

    A material whose plan holds test designs only is held out (Material OOD), the only design a Dataset plan gives a held-out
    material; every other material is ID. The frozen plan decides, so a checkpoint that reserved only some designs never reorders.
    """
    order = dataset_selection.EVALUATION_GROUP_ORDER
    held_out = {name: {kind for kind, size in sizes.items() if size} == {"test"} for name, sizes in designs.items()}
    return tuple(
        sorted(held_out, key=lambda name: (order.index("material_ood" if held_out[name] else "id"), display_labels.material_display_label(name)))
    )


def _material_order(rows: Sequence[Mapping[str, Any]], materials: Sequence[str]) -> tuple[str, ...]:
    """Return ``materials``, a campaign's ``campaign_material_order``, then any further material of ``rows`` by display label."""
    rest = {str(row["material_family"]) for row in rows}.difference(materials)
    return (*materials, *sorted(rest, key=display_labels.material_display_label))


def _display_order(group: tuple[str, ...], materials: Sequence[str]) -> tuple[int, int, str, str]:
    """Return the list position of a (material, role, origin) group: its material in ``materials``, then its role in the design order."""
    material, role, origin = group
    kinds = vocabulary.DESIGN_KINDS
    return materials.index(material), kinds.index(role) if role in kinds else len(kinds), role, origin


def campaign_outcome_rates(rows: Iterable[Mapping[str, Any]], *, materials: Sequence[str] = ()) -> pd.DataFrame:
    """
    Count outcomes per material, declared role and origin; a group's terminal candidates are its rate denominator, pending stays visible.

    The groups follow ``materials``, the campaign's ``campaign_material_order``, so that no filter reorders them (a material not
    in it follows by display label), then the design order of their role (train, validation, test, parameter OOD).
    """
    candidates = tuple(rows)
    order = _material_order(candidates, materials)
    grouped: dict[tuple[str, ...], dict[str, int]] = {}
    for row in candidates:
        counts = grouped.setdefault(_rate_group(row), {"successful": 0, "failed": 0, "pending": 0})
        counts[str(row["outcome"])] += 1
    values = []
    for key, counts in sorted(grouped.items(), key=lambda item: _display_order(item[0], order)):
        terminal = counts["successful"] + counts["failed"]
        values.append(
            dict(zip(_RATE_KEYS, key, strict=True)) | counts | {"success_fraction_terminal": counts["successful"] / terminal if terminal else None}
        )
    return pd.DataFrame(values)


def campaign_failure_rates(rows: Iterable[Mapping[str, Any]], *, materials: Sequence[str] = ()) -> pd.DataFrame:
    """Count terminal reasons against all terminal candidates of one material, declared role and origin, ordered as ``campaign_outcome_rates``."""
    candidates = tuple(rows)
    order = _material_order(candidates, materials)
    keys = _RATE_KEYS
    totals: dict[tuple[str, ...], int] = {}
    failures: dict[tuple[str, ...], int] = {}
    for row in candidates:
        group: tuple[str, ...] = _rate_group(row)
        outcome = row["outcome"]
        if outcome in {"successful", "failed"}:
            totals[group] = totals.get(group, 0) + 1
        if outcome == "failed":
            failure = row.get("failure") or {}
            reason = tuple(str(failure.get(key) or "unrecorded") for key in ("stage", "class", "reason_code"))
            key = group + reason
            failures[key] = failures.get(key, 0) + 1
    records = []
    for key, count in sorted(failures.items(), key=lambda item: (_display_order(item[0][: len(keys)], order), item[0][len(keys) :])):
        group = key[: len(keys)]
        records.append(
            dict(zip((*keys, "failure_stage", "failure_class", "reason_code"), key, strict=True))
            | {"failed": count, "terminal_candidates": totals[group], "reason_fraction_terminal": count / totals[group]}
        )
    return pd.DataFrame(records)


def parameter_value(row: Mapping[str, Any], name: str, unit: str) -> float | None:
    """Return the finite scalar value a candidate recorded for ``name`` in exactly ``unit``, else ``None``."""
    parameters = row.get("parameters")
    units = row.get("parameter_units")
    if not isinstance(parameters, Mapping) or not isinstance(units, Mapping) or units.get(name) != unit:
        return None
    value = parameters.get(name)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) else None


def outcome_parameter_values(rows: Iterable[Mapping[str, Any]], name: str, unit: str) -> dict[str, np.ndarray]:
    """Return actual finite scalar parameters grouped by observed candidate outcome."""
    groups: dict[str, list[float]] = {"successful": [], "failed": [], "pending": []}
    for row in rows:
        value = parameter_value(row, name, unit)
        if value is not None:
            groups[str(row["outcome"])].append(value)
    return {outcome: np.asarray(values, dtype=np.float64) for outcome, values in groups.items()}
