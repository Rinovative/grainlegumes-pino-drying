"""Own lazy generated-output EDA views and one shared adaptive selection state.

Responsibilities:
  - Describe one admitted batch through its authoritative simulation profile
  - Describe one published package, or the cases of one of its materials, through its manifest, with the evaluation role
    its fixed partition gives the selected cases, labelled «material, role» like the evaluation inventory
  - Materialize and cache validated EDA tables (rows beside their metadata record) only when compatible views need them
  - Retain one session-scoped dataset set and exact shared case selection
  - Resolve profile-derived scientific capabilities without user task selection

Design principles:
  - Generation admission evidence remains authoritative for case identity
  - Simulation profiles describe scientific capability; they are not UI filters
  - Widgets mirror this state owner rather than defining scientific selection

This module does NOT:
  - Discover storage, validate Generation publications, or construct widgets
  - Implement plots, time alignment, or Dataset and Training admission
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from src import datasets, generation
from src.analysis.presentation import analysis_dataset_selection as dataset_selection
from src.analysis.presentation import analysis_display_labels as display_labels
from src.analysis.presentation import analysis_presentation_tables as presentation_tables

from . import eda_dataframe as dataframe
from . import eda_sources as sources

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from . import eda_tables as tables

GeneratedOutputViewKey: TypeAlias = str  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects
GeneratedOutputCapability: TypeAlias = str  # noqa: UP040 -- public runtime aliases must remain their concrete typing or class objects

_CAPABILITY_GENERATED_OUTPUT: GeneratedOutputCapability = "generated_output"
_CAPABILITY_SPATIAL_FIELDS: GeneratedOutputCapability = "spatial_fields"
_CAPABILITY_SPECTRAL: GeneratedOutputCapability = "spectral"
_CAPABILITY_TRANSIENT_STATE: GeneratedOutputCapability = "transient_state"
_CAPABILITY_PHYSICAL_TIME: GeneratedOutputCapability = "physical_time"
_CAPABILITY_SCHEDULE: GeneratedOutputCapability = "schedule"
_CAPABILITY_COMPLETION: GeneratedOutputCapability = "completion"
_NO_SINGLE_ROLE = "no single role"  # the group of a published view whose cases have no one evaluation role (or no partition)


def _profile_capabilities(simulation_profile: str) -> frozenset[GeneratedOutputCapability]:
    """Derive stable EDA capabilities from one authoritative profile schema."""
    profile = generation.contracts.profiles.resolve_profile(simulation_profile)
    capabilities: set[GeneratedOutputCapability] = {
        _CAPABILITY_GENERATED_OUTPUT,
        _CAPABILITY_SPATIAL_FIELDS,
        _CAPABILITY_SPECTRAL,
    }
    learning_views = set(profile.available_learning_views)
    transient_view = generation.contracts.profiles.TRANSIENT_DRYING_LEARNING_VIEW
    if transient_view in learning_views:
        capabilities.update(
            {
                _CAPABILITY_TRANSIENT_STATE,
                _CAPABILITY_PHYSICAL_TIME,
                _CAPABILITY_SCHEDULE,
                _CAPABILITY_COMPLETION,
            }
        )
    return frozenset(capabilities)


class GeneratedOutputEDAView:
    """Describe and lazily materialize one current Generation campaign view."""

    def __init__(
        self,
        *,
        label: str,
        batch: sources.GeneratedOutputEDABatch,
        case_limit: int | None,
        loader: Callable[[], tables.EDATable],
    ) -> None:
        """Retain lightweight identity, profile metadata, and one table loader."""
        if not isinstance(label, str) or not label.strip():
            message = "Generated-output view labels must be non-empty text."
            raise ValueError(message)
        if case_limit is not None and (isinstance(case_limit, bool) or not isinstance(case_limit, int) or case_limit <= 0):
            message = "Generated-output view case_limit must be positive or None."
            raise ValueError(message)
        selected = batch.cases if case_limit is None else batch.cases[:case_limit]
        if not selected:
            message = f"Generated-output view {batch.batch_id!r} requires an admitted case."
            raise ValueError(message)
        self._label = label.strip()
        self._batch = batch
        self._cases = tuple(selected)
        self._loader = loader
        self._capabilities = _profile_capabilities(batch.simulation_profile)
        self._frame: tables.EDATable | None = None

    @property
    def key(self) -> GeneratedOutputViewKey:
        """Return the canonical in-memory key for this admitted batch."""
        return self._batch.batch_id

    @property
    def simulation_profile(self) -> str:
        """Return the authoritative internal simulation-profile identity."""
        return self._batch.simulation_profile

    @property
    def task_id(self) -> str:
        """Return the internal task identity used by the profile-native loader."""
        return self._batch.simulation_profile

    @property
    def capabilities(self) -> frozenset[GeneratedOutputCapability]:
        """Return declared scientific capabilities without loading scientific arrays."""
        return self._capabilities

    def supports(self, required_capabilities: Iterable[GeneratedOutputCapability]) -> bool:
        """Return whether this profile supplies every requested capability."""
        required = frozenset(required_capabilities)
        return required.issubset(self._capabilities)

    @property
    def label(self) -> str:
        """Return the concise globally unique dataset label."""
        return self._label

    @property
    def batch(self) -> sources.GeneratedOutputEDABatch:
        """Return the authoritative admitted Generation batch evidence."""
        return self._batch

    @property
    def tooltip(self) -> str:
        """Describe the actual Generation evidence behind this selector."""
        return "; ".join(
            (
                f"Campaign: {self.batch.campaign_name}",
                f"campaign digest: {self.batch.campaign_digest}",
                f"profile: {self.simulation_profile}",
                f"campaign purpose: {self.batch.campaign_purpose or 'unspecified'}",
                f"domain profile: {self.batch.domain_profile}",
                f"selected successful cases: {self.batch.selected_case_count}",
            )
        )

    @property
    def case_numbers(self) -> tuple[int, ...]:
        """Return bounded admitted case numbers in canonical order."""
        return tuple(case.case_index for case in self._cases)

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Return bounded admitted case identifiers in canonical order."""
        return tuple(case.case_id for case in self._cases)

    @property
    def case_count(self) -> int:
        """Return the number of case references available to this view."""
        return len(self._cases)

    @property
    def is_loaded(self) -> bool:
        """Return whether scientific payloads have been materialized."""
        return self._frame is not None

    def case_id(self, case_number: int) -> str:
        """Resolve one exact admitted case number to its canonical identifier."""
        matches = tuple(case.case_id for case in self._cases if case.case_index == case_number)
        if len(matches) != 1:
            message = f"Generated-output view {self.key!r} has no unique case number {case_number}."
            raise ValueError(message)
        return matches[0]

    def load(self) -> tables.EDATable:
        """Load, validate, and cache this profile-native table once."""
        if self._frame is None:
            frame = self._loader()
            if not isinstance(frame, presentation_tables.AnalysisTable) or frame.rows.empty:
                message = f"Generated-output loader returned no cases for {self.key!r}."
                raise ValueError(message)
            if frame.metadata.task_id != self.simulation_profile:
                message = f"Generated-output dataframe profile disagrees with {self.key!r}."
                raise ValueError(message)
            expected = self.case_ids
            observed = tuple(str(value) for value in frame.rows.index)
            if observed != expected:
                message = f"Generated-output dataframe case membership disagrees with admitted view {self.key!r}."
                raise ValueError(message)
            self._frame = frame
        return self._frame


class PublishedDatasetEDAView:
    """
    Expose one lazy published package, or the cases of one of its materials, without impersonating Generation evidence.

    ``manifest`` stays the admitted package manifest; a ``material`` view selects only that material's cases and takes its
    identity, so a mixed-material package shows one series per material in the material's colour.
    """

    def __init__(
        self,
        *,
        manifest: dict[str, Any],
        case_limit: int | None,
        loader: Callable[[], tables.EDATable],
        material: str | None = None,
        label: str | None = None,
    ) -> None:
        """Bind package (or package-material) membership, a bounded loader of exactly it, and a ``label`` that replaces the derived one."""
        self._material = material
        self._label = label
        self.manifest = manifest
        self._loader = loader
        self._frame: tables.EDATable | None = None
        identities = manifest["source_case_identities"] if material is None else dataframe.material_case_identities(manifest, material)
        self._selected = tuple(identities if case_limit is None else identities[:case_limit])
        if not self._selected:
            message = "Published Dataset EDA requires at least one source case."
            raise ValueError(message)
        self._case_ids = (
            tuple(sorted(str(case["source"]["simulation_case_id"]) for case in self._selected))
            if self.task_id == "transient_drying"
            else tuple(str(case["package_case_id"]) for case in self._selected)
        )
        if len(set(self._case_ids)) != len(self._case_ids):
            message = "Published Dataset EDA source case identities must be unique."
            raise ValueError(message)

    @property
    def package_key(self) -> str:
        """Return the exact immutable package identity."""
        return str(self.manifest["dataset_id"])

    @property
    def key(self) -> str:
        """Return the package identity, followed by the material of a material view."""
        return self.package_key if self._material is None else f"{self.package_key}/{self._material}"

    @property
    def package_label(self) -> str:
        """Return the package name, followed by its identity in brackets when the two differ."""
        name = str(self.manifest["dataset_name"])
        return self.package_key if name == self.package_key else f"{name} [{self.package_key}]"

    @property
    def label(self) -> str:
        """
        Return the given label, else the evaluation inventory's «material, role» label («Lentil, ID»).

        A selection without one role reads «material, no single role»; a whole mixed-material package keeps its name, and its
        identity in brackets when the two differ. The workspace makes equal labels unique by the package name.
        """
        if self._label is not None:
            return self._label
        if (material := self.material_family) is None:
            return self.package_label
        if (role := self.role) is None:
            return f"{display_labels.material_display_label(material)}, {_NO_SINGLE_ROLE}"
        return dataset_selection.dataset_label(material, role)

    @property
    def task_id(self) -> str:
        """Return the admitted model-facing Dataset view."""
        return str(self.manifest["dataset_view"])

    @property
    def simulation_profile(self) -> str:
        """Expose the profile-native EDA frame dispatch identity."""
        return self.task_id

    @property
    def material_family(self) -> str | None:
        """Return the view's material, else its package's one material, or ``None`` for a whole mixed-material package."""
        materials = self.manifest["materials"]
        return self._material or (str(materials[0]) if len(materials) == 1 else None)

    @property
    def role(self) -> str | None:
        """Return the role (``id``, ``parameter_ood``, ``material_ood``) the fixed partition gives every selected case, else ``None``."""
        partition = self.manifest["case_partition"]
        if partition is None:
            return None
        members = {str(case["package_case_id"]) for case in self._selected}
        ood = {stored: role for role, stored in datasets.contracts.partition.OOD_PARTITION_ROLES.items()}
        roles = {ood.get(stored, "id") for stored in datasets.contracts.partition.CASE_ROLES if members.intersection(partition[stored])}
        return roles.pop() if len(roles) == 1 else None

    @property
    def capabilities(self) -> frozenset[GeneratedOutputCapability]:
        """Expose stored states and conditioning without inventing full schedules."""
        return _profile_capabilities(self.task_id) - {_CAPABILITY_COMPLETION, _CAPABILITY_SCHEDULE}

    def supports(self, required_capabilities: Iterable[GeneratedOutputCapability]) -> bool:
        """Resolve content availability without opening scientific arrays."""
        return frozenset(required_capabilities).issubset(self.capabilities)

    @property
    def tooltip(self) -> str:
        """Disclose package membership, provenance and deferred hash admission."""
        scope = "" if self._material is None else f"; material: {self._material} (cases of this material only)"
        return f"Published Dataset: {self.package_key}{scope}; view: {self.task_id}; selected cases: {self.case_count}; payload hash checked on load."

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Return exact selected source identities in frame order."""
        return self._case_ids

    @property
    def case_numbers(self) -> tuple[int, ...]:
        """Return stable one-based package selection positions."""
        return tuple(range(1, len(self._case_ids) + 1))

    @property
    def case_count(self) -> int:
        """Return the bounded case count before array materialization."""
        return len(self._case_ids)

    @property
    def is_loaded(self) -> bool:
        """Report whether this package has been materialized."""
        return self._frame is not None

    def case_id(self, case_number: int) -> str:
        """Resolve a visible package position without changing source identity."""
        if case_number not in self.case_numbers:
            message = f"Published Dataset has no case position {case_number}."
            raise ValueError(message)
        return self._case_ids[case_number - 1]

    def load(self) -> tables.EDATable:
        """Cache one bounded physical package projection after exact admission."""
        if self._frame is None:
            frame = self._loader()
            if frame.metadata.task_id != self.task_id or tuple(map(str, frame.rows.index)) != self.case_ids:
                message = f"Published EDA frame disagrees with package membership: {self.key}."
                raise ValueError(message)
            self._frame = frame
        return self._frame


type EDAView = GeneratedOutputEDAView | PublishedDatasetEDAView


class GeneratedOutputEDACatalog:
    """Hold deterministic profile-native views over one admitted source catalog."""

    def __init__(
        self,
        views: Iterable[EDAView],
        *,
        source_catalog: sources.GeneratedOutputEDACatalog | sources.PublishedDatasetEDACatalog,
    ) -> None:
        """Validate globally unique batch keys and concise labels without loading frames."""
        resolved = tuple(views)
        if not isinstance(source_catalog, sources.GeneratedOutputEDACatalog | sources.PublishedDatasetEDACatalog):
            message = "Generated-output catalog requires its source admission catalog."
            raise TypeError(message)
        keys = tuple(view.key for view in resolved)
        if len(keys) != len(set(keys)):
            message = "Generated-output catalog view keys must be globally unique."
            raise ValueError(message)
        labels = tuple(view.label for view in resolved)
        if len(labels) != len(set(labels)):
            message = "Generated-output labels must be globally unique."
            raise ValueError(message)
        self._views = resolved
        self._source_catalog = source_catalog
        self._views_by_key = {view.key: view for view in resolved}

    @property
    def views(self) -> tuple[EDAView, ...]:
        """Return profile-native views in deterministic presentation order."""
        return self._views

    @property
    def source_catalog(self) -> sources.GeneratedOutputEDACatalog | sources.PublishedDatasetEDACatalog:
        """Return the authoritative source-level admission accounting."""
        return self._source_catalog

    @property
    def capabilities(self) -> frozenset[GeneratedOutputCapability]:
        """Return the union of capabilities declared across every catalog view."""
        return frozenset().union(*(view.capabilities for view in self._views))

    def view(self, key: GeneratedOutputViewKey) -> EDAView:
        """Resolve one unique profile-native view."""
        try:
            return self._views_by_key[key]
        except KeyError as error:
            message = f"Generated-output EDA view is unavailable: {key!r}."
            raise ValueError(message) from error

    def views_for_capabilities(
        self,
        required_capabilities: Iterable[GeneratedOutputCapability],
        *,
        keys: Iterable[GeneratedOutputViewKey] | None = None,
    ) -> tuple[EDAView, ...]:
        """Return selected or catalog views supplying every requested capability."""
        candidates = self._views if keys is None else tuple(self.view(key) for key in keys)
        return tuple(view for view in candidates if view.supports(required_capabilities))

    def labels(self) -> Mapping[GeneratedOutputViewKey, str]:
        """Return stable globally unique view-key to concise-label mappings."""
        return {view.key: view.label for view in self._views}

    def frames(
        self,
        keys: Iterable[GeneratedOutputViewKey],
        *,
        required_capabilities: Iterable[GeneratedOutputCapability] = (),
    ) -> dict[str, tables.EDATable]:
        """Load only selected compatible views and return label-keyed tables."""
        selected = tuple(keys)
        if not selected:
            return {}
        compatible = self.views_for_capabilities(required_capabilities, keys=selected)
        return {view.label: view.load() for view in compatible}


@dataclass(frozen=True, slots=True)
class GeneratedOutputSelection:
    """Hold the one current dataset set and exact shared case number."""

    dataset_keys: tuple[GeneratedOutputViewKey, ...]
    case_number: int | None


def _shared_case_numbers(
    catalog: GeneratedOutputEDACatalog,
    keys: tuple[GeneratedOutputViewKey, ...],
) -> tuple[int, ...]:
    """Return exact case-number intersection in the first selected view order."""
    if not keys:
        return ()
    views = tuple(catalog.view(key) for key in keys)
    shared = set(views[0].case_numbers)
    for view in views[1:]:
        shared.intersection_update(view.case_numbers)
    return tuple(number for number in views[0].case_numbers if number in shared)


class GeneratedOutputSelectionState:
    """Own one guarded global selection across adaptive EDA views."""

    def __init__(self, catalog: GeneratedOutputEDACatalog) -> None:
        """Resolve the all-dataset default without materializing scientific payloads."""
        if not isinstance(catalog, GeneratedOutputEDACatalog):
            message = "Generated-output selection requires its view catalog."
            raise TypeError(message)
        if not catalog.views:
            message = "Generated-output selection requires at least one view."
            raise ValueError(message)
        self._catalog = catalog
        self._observers: list[Callable[[GeneratedOutputSelection], None]] = []
        self._notifying = False
        self._channel_preferences: dict[str, tuple[str, ...]] = {}
        self._scope_preferences: dict[str, str] = {}
        self._physical_time_preferences: dict[str, float] = {}
        self._scale_preferences: dict[str, str] = {}
        keys = tuple(view.key for view in catalog.views)
        shared = _shared_case_numbers(catalog, keys)
        self._selection = GeneratedOutputSelection(
            dataset_keys=keys,
            case_number=shared[0] if shared else None,
        )

    @property
    def catalog(self) -> GeneratedOutputEDACatalog:
        """Return the immutable view catalog bound to this state owner."""
        return self._catalog

    @property
    def selection(self) -> GeneratedOutputSelection:
        """Return the one current global selection."""
        return self._selection

    @staticmethod
    def _preference_key(capability: str) -> str:
        """Validate one explicit in-memory view-capability preference key."""
        if not isinstance(capability, str):
            message = "EDA preference capability keys must be text."
            raise TypeError(message)
        key = capability.strip()
        if not key:
            message = "EDA preference capability keys must be non-empty."
            raise ValueError(message)
        return key

    def channel_selection(self, capability: str) -> tuple[str, ...] | None:
        """Return the retained ordered channel selection for one capability."""
        return self._channel_preferences.get(self._preference_key(capability))

    def select_channels(self, capability: str, channels: Iterable[str]) -> None:
        """Retain one unique ordered channel selection without altering identity."""
        key = self._preference_key(capability)
        resolved = tuple(channels)
        if len(resolved) != len(set(resolved)) or any(not isinstance(channel, str) or not channel for channel in resolved):
            message = "EDA channel preferences require unique non-empty names."
            raise ValueError(message)
        self._channel_preferences[key] = resolved

    def scope_selection(self, capability: str, *, default: str) -> str:
        """Return one retained aggregate/single scope."""
        key = self._preference_key(capability)
        if default not in {"aggregate", "single"}:
            message = "EDA scope defaults must be 'aggregate' or 'single'."
            raise ValueError(message)
        return self._scope_preferences.get(key, default)

    def select_scope(self, capability: str, scope: str) -> None:
        """Retain one aggregate/single scope for compatible views."""
        key = self._preference_key(capability)
        if scope not in {"aggregate", "single"}:
            message = "EDA scope preferences must be 'aggregate' or 'single'."
            raise ValueError(message)
        self._scope_preferences[key] = scope

    def physical_time_selection(self, capability: str) -> float | None:
        """Return one retained exact physical time for a view capability."""
        return self._physical_time_preferences.get(self._preference_key(capability))

    def select_physical_time(self, capability: str, physical_time: float) -> None:
        """Retain one finite selected physical time in canonical hours."""
        key = self._preference_key(capability)
        value = float(physical_time)
        if not math.isfinite(value):
            message = "EDA physical-time preferences must be finite."
            raise ValueError(message)
        self._physical_time_preferences[key] = value

    def scale_selection(self, capability: str, *, default: str = "shared") -> str:
        """Return one retained shared/individual color-scale mode."""
        key = self._preference_key(capability)
        if default not in {"shared", "individual"}:
            message = "EDA scale defaults must be 'shared' or 'individual'."
            raise ValueError(message)
        return self._scale_preferences.get(key, default)

    def select_scale(self, capability: str, scale: str) -> None:
        """Retain one shared/individual color-scale mode."""
        key = self._preference_key(capability)
        if scale not in {"shared", "individual"}:
            message = "EDA scale preferences must be 'shared' or 'individual'."
            raise ValueError(message)
        self._scale_preferences[key] = scale

    def shared_case_numbers(
        self,
        *,
        required_capabilities: Iterable[GeneratedOutputCapability] = (),
    ) -> tuple[int, ...]:
        """Return exact shared cases across selected views compatible with one view."""
        compatible = self._catalog.views_for_capabilities(
            required_capabilities,
            keys=self._selection.dataset_keys,
        )
        return _shared_case_numbers(self._catalog, tuple(view.key for view in compatible))

    def selected_views(
        self,
        *,
        required_capabilities: Iterable[GeneratedOutputCapability] = (),
    ) -> tuple[EDAView, ...]:
        """Return selected views compatible with every requested capability."""
        return self._catalog.views_for_capabilities(
            required_capabilities,
            keys=self._selection.dataset_keys,
        )

    def observe(self, callback: Callable[[GeneratedOutputSelection], None]) -> None:
        """Register one state observer exactly once."""
        if callback not in self._observers:
            self._observers.append(callback)

    def _notify(self) -> None:
        """Notify every observer once without recursive state replacement."""
        if self._notifying:
            return
        self._notifying = True
        try:
            for callback in tuple(self._observers):
                callback(self._selection)
        finally:
            self._notifying = False

    def select_datasets(self, keys: Iterable[GeneratedOutputViewKey]) -> None:
        """Select any ordered dataset subset and reconcile its shared case exactly."""
        resolved = tuple(keys)
        if len(resolved) != len(set(resolved)):
            message = "Generated-output dataset selection cannot contain duplicates."
            raise ValueError(message)
        available_order = tuple(view.key for view in self._catalog.views)
        if any(key not in available_order for key in resolved):
            message = "Generated-output dataset selection contains an unavailable view."
            raise ValueError(message)
        requested = set(resolved)
        ordered = tuple(key for key in available_order if key in requested)
        shared = _shared_case_numbers(self._catalog, ordered)
        current = self._selection
        case_number = current.case_number if current.case_number in shared else (shared[0] if shared else None)
        replacement = GeneratedOutputSelection(dataset_keys=ordered, case_number=case_number)
        if replacement == current:
            return
        self._selection = replacement
        self._notify()

    def select_case(
        self,
        case_number: int,
        *,
        required_capabilities: Iterable[GeneratedOutputCapability] = (),
    ) -> None:
        """Select one case shared by the compatible selected-dataset subset."""
        if isinstance(case_number, bool) or not isinstance(case_number, int):
            message = "Generated-output case numbers must be integers."
            raise TypeError(message)
        shared = self.shared_case_numbers(required_capabilities=required_capabilities)
        if case_number not in shared:
            message = f"Case {case_number} is unavailable for the compatible selected datasets."
            raise ValueError(message)
        current = self._selection
        replacement = GeneratedOutputSelection(dataset_keys=current.dataset_keys, case_number=case_number)
        if replacement == current:
            return
        self._selection = replacement
        self._notify()
