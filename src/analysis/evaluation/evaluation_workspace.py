"""Prepare automatic run-discovery workspaces for Evaluation notebooks.

Responsibilities:
  - Discover persisted experiments once and retain the normalized catalog
  - Offer the runs as one open selector grouped by architecture: one run (single, closes after the pick) or several compatible (comparison);
    a transient run evaluated at several steps is one choice per evaluated step, loaded at that step and step mode
  - Label every run once over the catalog (``FNO · B · seed 9``) for the run selector, the single-run panel and the details, which
    alone name the full run and its storage-relative directory; a comparison's panel and details, of a failed load too, name its
    runs by the fewest leading facets they differ in that tell them apart, and its panel's figures and tables name the facets
    they share once, as a subtitle under the title, followed by a run key of the differing facets the labels leave out
  - Replace the label of a run in its views by the owner's custom name (``run_names``, keyed by the storage-relative run
    directory), stripped and validated fail-closed against the catalog, never changed, and met by no automatic label
  - Load validated artifacts read-only only for artifact-ready selections
  - Present lifecycle, provenance, compatibility, and recovery status without tracebacks, as one summary line with details on demand
  - Delegate task-aware scientific panels to maintained Evaluation sessions

Design principles:
  - Notebook startup never reconstructs models or contacts tracking services
  - Human labels remain separate from exact run, Dataset, and checkpoint evidence
  - EDA's Aggregate and Single case values select task-appropriate section sets
  - Widget changes reuse the catalog and close superseded artifact sessions
  - Preparation and its outcome run inside the publication into the workspace panel's plot place, so a newer selection supersedes an older one
    and an older failure cannot clear a newer panel

This module does NOT:
  - Generate, rebuild, or delete Evaluation artifacts
  - Infer task, stage, Dataset, or protocol identity from directory names
  - Reimplement scientific metrics, plotting, or artifact admission
  - Choose among the datasets of a run; the views of the panel do

Notes:
  Workspace modes:
    - Single-run mode admits every available role for one selected run and keeps missing, partial, or invalid artifact states visible without building
      artifacts.
    - Comparison mode requests every role whose exact Dataset binding all selected runs share; the workflow admits each role on its own, and a role it
      or the metadata refused is listed as unavailable with its reason instead of failing the others.
    - An existing validation artifact is listed as «Validation» and shown only where no held-out role is, so no figure mixes the two.
  Selection lifecycle:
    - Run discovery is retained across widget changes; replacing a prepared workflow closes its previous session.

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, cast

import ipywidgets as widgets
from IPython.display import HTML

from src import analysis, common
from src.analysis.presentation import analysis_compute as compute

from . import evaluation_run_discovery as run_discovery
from . import evaluation_selection as selection
from . import evaluation_transient_artifact as transient_artifact
from . import evaluation_workflow as workflow
from .evaluation_plot import evaluation_plot_transient as transient_plots

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from src.analysis.artifacts.analysis_artifact_plan import EvaluationStep

WorkspaceKind = Literal["single", "comparison"]

_MINIMUM_COMPARISON_RUNS = 2
_LABEL_CELL = "font-weight:bold;text-align:left;vertical-align:top;white-space:nowrap;padding-right:1.25em"
_VALUE_CELL = "text-align:left;vertical-align:top"
ArtifactRole = transient_artifact.DatasetRole
_ARTIFACT_ROLES: tuple[ArtifactRole, ...] = transient_artifact.DATASET_ROLES
_VALIDATION_ALONE = "never shown beside held-out cases"
_GPU_NOTE = "GPU work is limited to transient aggregate error reductions under a Slurm GPU allocation; other views use CPU."
_NAMED_FACETS = ("architecture", "stage", "seed")  # the facets of a run label by name; every other one is a saved training token
_PAIR_HEAD = "b-a1"  # the fixed first token of every B/A1 pair key (``experiments_config_naming.pair_key``)


@dataclass(frozen=True, slots=True)
class PreparedEvaluationWorkspace:
    """Hold one read-only catalog, selection state, live panel, and audit summary."""

    catalog: run_discovery.EvaluationRunCatalog
    selection_state: selection.EvaluationSelectionState | None
    panel: widgets.Widget | None
    summary_text: str
    kind: WorkspaceKind
    _controller: _EvaluationWorkspaceController | None

    def close(self) -> None:
        """Release the currently loaded Evaluation session."""
        if self._controller is not None:
            self._controller.close()


@dataclass(frozen=True, slots=True)
class _Outcome:
    """What loading one selection came to: the prepared workflow or none, the summary line, its level, and the details."""

    prepared: workflow.PreparedEvaluationWorkflow | None
    summary: str
    level: analysis.ui.controls.Level
    details: str


def _artifact_for_role(
    run: run_discovery.EvaluationRunDiscovery,
    role: ArtifactRole,
) -> run_discovery.EvaluationArtifactInspection | None:
    """Return one selected artifact inspection."""
    if role == "validation":
        return run.validation_artifact
    return run.id_artifact if role == "id" else run.ood_artifacts.get(role)


def _listed_roles(runs: Sequence[run_discovery.EvaluationRunDiscovery]) -> tuple[ArtifactRole, ...]:
    """Return the held-out roles, and the validation role where one of ``runs`` has its artifact."""
    return tuple(role for role in _ARTIFACT_ROLES if role != "validation" or any(run.validation_artifact is not None for run in runs))


def _shown_together(roles: Sequence[ArtifactRole]) -> tuple[ArtifactRole, ...]:
    """Return the held-out ones of ``roles``, else the validation role, so no figure mixes the two."""
    return tuple(role for role in roles if role != "validation") or tuple(roles)


def _role_label(role: str) -> str:
    """Return the exact task-owned artifact presentation term."""
    if role == "all":
        return "All"
    if role not in _ARTIFACT_ROLES:
        message = f"Unsupported Evaluation regime {role!r}."
        raise ValueError(message)
    return analysis.presentation.display_labels.evaluation_role_display_label(role)


def _run_facets(runs: Sequence[run_discovery.EvaluationRunDiscovery]) -> list[dict[str, str]]:
    """
    Return the label facets of each of ``runs`` in label order: architecture, stage (where set), seed, then each training token.

    The architecture is the family's display name (else the run's architecture descriptor) and the tokens of its run name's
    architecture descriptor (``m64x80``, ``h32``) that not every run of its family among ``runs`` shares. A training token is
    any other token of the saved run name (configuration, budget, k, schedule, revision, B/A1 pair key), keyed by itself, but
    its seed and stage, which the named facets give, and the fixed head of the pair key (``b-a1``), which the stage names.
    """
    families = {spec.family: spec.label for spec in analysis.presentation.visual_semantics.ARCHITECTURES}
    names = [run.run_name.split("__") for run in runs]
    details = [name[0].split("_")[1:] for name in names]
    facets: list[dict[str, str]] = []
    for run, name, detail in zip(runs, names, details, strict=True):
        kin = [other for other, peer in zip(details, runs, strict=True) if peer.model_family == run.model_family]
        own = [token for token in detail if any(token not in other for other in kin)]  # where runs of its family differ
        model = " ".join([families.get(run.model_family or "") or run.model_label, *own])
        named = {"architecture": model} | ({} if run.stage is None else {"stage": run.stage}) | {"seed": _seed_text(run)}
        skipped = {(run.stage or "").lower(), _PAIR_HEAD}
        facets.append(named | {token: token for token in name[1:] if token not in skipped and not token.startswith("seed-")})
    return facets


def _facet_text(facet: Mapping[str, str], names: Collection[str], *, inside: bool) -> str:
    """Return the facets of ``facet`` whose name is (``inside``) or is not in ``names``, the named ones by « · », the tokens as one last part."""
    shown = {name: value for name, value in facet.items() if (name in names) is inside}
    tokens = " ".join(value for name, value in shown.items() if name not in _NAMED_FACETS)
    return " · ".join([*(value for name, value in shown.items() if name in _NAMED_FACETS), *([tokens] if tokens else [])])


def _comparison_facets(runs: Sequence[run_discovery.EvaluationRunDiscovery], names: Mapping[Path, str] | None = None) -> tuple[tuple[str, ...], str]:
    """
    Return the label of each compared run and the subtitle: the line of the facets all share, then the run key.

    A facet (``_run_facets``) differs where two runs give it different values or one run has it and another lacks it. The
    differing facets form kinds in label order: architecture, stage, seed, then each training token by its name before the
    first «-» (``lr-3p9em4`` and ``lr-5p3em4`` are one kind), in the order the runs first give them. Every label names
    the same leading kinds, the fewest that make the labels of the runs without a custom name (``names``, by run directory)
    non-empty, distinct and unlike every custom name («FNO», «U-NO»; «A0», «B»; «lr-3p9em4», «lr-5p3em4»). Where no such
    lead exists, a run whose label would stay empty names the facets of those kinds it lacks («without rev-1»), runs alike
    in every facet keep their architecture, and labels still equal take a separating facet (``_separated``). A custom name
    replaces its run's label and never changes. The shared facets («A1 · seed 9 · rollout-32») stand in no label but once
    under every figure and table title of the comparison (``evaluation_panel.set_figure_subtitle``), followed by the run
    key: one line «label: facets» per run without a custom name that has a differing facet the labels leave out.
    """
    facets = _run_facets(runs)
    if not facets:
        return (), ""
    custom = [None if names is None else names.get(run.run_dir) for run in runs]
    shared = {name for name, value in facets[0].items() if all(facet.get(name) == value for facet in facets)}
    kinds: dict[str, dict[str, None]] = {name: {} for name in _NAMED_FACETS}  # named kinds first, in label order; training kinds as they appear
    for facet in facets:
        for name in facet:
            if name not in shared:
                kinds.setdefault(name if name in _NAMED_FACETS else name.split("-", 1)[0], {})[name] = None
    groups = [group for group in kinds.values() if group]

    def labels(count: int, *, lacking: bool) -> list[str]:
        chosen = [name for group in groups[:count] for name in group]
        texts = [_facet_text(facet, chosen, inside=True) for facet in facets]
        if lacking:
            texts = [text or f"without {' '.join(name for name in chosen if name not in facet)}" for text, facet in zip(texts, facets, strict=True)]
        return texts

    def fits(texts: Sequence[str]) -> bool:
        own = [text for text, name in zip(texts, custom, strict=True) if name is None]
        return all(own) and len(set(own)) == len(own) and not set(own) & set(custom)

    leads = [(count, lacking) for lacking in (False, True) for count in range(1, len(groups) + 1)]
    count, lacking = next((lead for lead in leads if fits(labels(lead[0], lacking=lead[1]))), (len(groups), True))
    automatic = labels(count, lacking=lacking) if groups else [facet["architecture"] for facet in facets]
    final = _separated([name or label for label, name in zip(automatic, custom, strict=True)], runs, names or {})
    left = [name for group in groups[count:] for name in group]
    key = [
        f"{label}: {text}"
        for label, facet, name in zip(final, facets, custom, strict=True)
        if name is None and (text := _facet_text(facet, left, inside=True))
    ]
    subtitle = "\n".join(line for line in (_facet_text(facets[0], shared, inside=True), *key) if line)
    return final, subtitle


def _seed_text(run: run_discovery.EvaluationRunDiscovery) -> str:
    """Return the seed facet of a run label: ``seed 9``, or ``seed unavailable`` where none is saved."""
    return f"seed {run.seed}" if run.seed is not None else "seed unavailable"


def _run_keys(runs: Sequence[run_discovery.EvaluationRunDiscovery], root: Path) -> dict[Path, str]:
    """
    Return the key of each run for ``run_names``, by run directory: the run directory relative to the storage root as the owner sees it.

    That is the name of the experiments root ``root``, then the run directory below the resolved root, in POSIX form
    (``03_experiments/...``), also where the experiments directory links elsewhere; a run directory a link leads outside the
    resolved root keeps its absolute path.
    """
    name, resolved = root.expanduser().name, root.expanduser().resolve(strict=False)  # discovery resolves the root and run directories alike
    return {
        run.run_dir: (PurePosixPath(name, run.run_dir.relative_to(resolved)) if run.run_dir.is_relative_to(resolved) else run.run_dir).as_posix()
        for run in runs
    }


def _custom_names(run_keys: Mapping[Path, str], run_names: Mapping[str, str]) -> dict[Path, str]:
    """
    Return the stripped custom name of each run that ``run_names`` names by its key (``run_keys``, by run directory), by run directory.

    Every name is stripped of surrounding whitespace before it is judged, as every view shows it, so «Baseline» and «Baseline »
    are one name. Fails closed (``ValueError`` naming the keys): a key that names no discovered run, an empty name, or one name
    for two runs.
    """
    by_key = {key: run_dir for run_dir, key in run_keys.items()}
    stripped = {key: name.strip() if isinstance(name, str) else "" for key, name in run_names.items()}
    named: dict[str, list[str]] = {}
    for key, name in stripped.items():
        named.setdefault(name, []).append(key)
    problems = {
        "name no discovered run (keys are run directories relative to the storage root, in POSIX form)": [
            key for key in stripped if key not in by_key
        ],
        "give an empty name": [key for key, name in stripped.items() if not name],
        "give two runs one name": [key for keys in named.values() if len(keys) > 1 for key in keys],
    }
    message = "; ".join(f"run_names keys that {problem}: {', '.join(map(repr, keys))}" for problem, keys in problems.items() if keys)
    if message:
        raise ValueError(message)
    return {by_key[key]: name for key, name in stripped.items()}


def _separated(bases: Sequence[str], runs: Sequence[run_discovery.EvaluationRunDiscovery], names: Mapping[Path, str]) -> tuple[str, ...]:
    """
    Return ``bases`` made unique over ``runs``: runs of one label take their first separating saved facet in compact form.

    The facets are the pair, configuration, run name, Dataset and directory, last a short digest of the catalog key, which
    always separates, so a label never carries a full run name or path. The run name comes before the Dataset: two A0 of one
    configuration on different Datasets differ in a run name token (``ep-100``) where their Dataset aliases differ at length.
    A run directory listed at several evaluated steps is one run: its entries take one label, separated from other runs by
    those facets, and each then names its complete Δt after it, as every view names it (``Δt 15 min (untrained Δt)``,
    ``transient_plots.step_display``), never shortened as a facet beyond 24 characters is and never its artifact folder;
    entries of one run whose Δt read alike, or that meet the custom name of a run listed once, take the digest of their own
    catalog key, so that custom name stays as given. A run's custom name (``names``, by run
    directory) changes only by that Δt: its run separates by its facets, takes its name back, and an automatic label then
    still equal to a custom name (its tokens all shared) separates once more against a run that offers no token, so it
    always takes a facet.
    """
    digest = common.serialization.canonical_json_sha256
    leads = {run.run_dir: (run, base) for run, base in zip(runs, bases, strict=True)}  # one per run; its entries share base and facets
    facets = [(run.pair_label, run.config_label, run.run_name, run.dataset_id, str(run.run_dir), digest(run.key)) for run, _base in leads.values()]
    unique = analysis.presentation.display_labels.unique_display_labels
    kept = [names.get(run_dir) or label for run_dir, label in zip(leads, unique([base for _run, base in leads.values()], facets), strict=True)]
    custom = [("",) * len(facet) if run_dir in names else facet for run_dir, facet in zip(leads, facets, strict=True)]
    labels = dict(zip(leads, unique(kept, custom), strict=True))
    entries = Counter(run.run_dir for run in runs)
    stepped = [
        f"{labels[run.run_dir]} · {transient_plots.step_display(run.evaluation_step.time_step_h, run.evaluation_step.step_mode)}"
        if run.evaluation_step is not None and entries[run.run_dir] > 1
        else labels[run.run_dir]
        for run in runs
    ]
    # A custom name of a run listed once offers no token, so an entry whose stepped label meets it takes the digest instead.
    return unique(stepped, [("",) if run.run_dir in names and entries[run.run_dir] == 1 else (digest(run.key),) for run in runs])


def _run_labels(
    runs: Sequence[run_discovery.EvaluationRunDiscovery], *, compared: bool = False, names: Mapping[Path, str] | None = None
) -> tuple[str, ...]:
    """
    Return one short label per run, unique across ``runs`` (``FNO · B · seed 9``, ``PI-U-NO · seed 9``); the details name the full run.

    ``compared`` runs are the runs of one comparison: each label names the fewest leading facets they differ in that tell them
    apart, or the custom name ``names`` gives its run (``_comparison_facets``), and the other facets stand in the figures'
    subtitle and run key instead. Without ``compared`` (the catalog's run choice, and the one run of a single view, which so
    stays told apart from its catalog neighbours) a label is family, stage and seed, and only colliding labels take a facet
    (``_separated``).
    """
    if compared:
        return _comparison_facets(runs, names)[0]
    families = {spec.family: spec.label for spec in analysis.presentation.visual_semantics.ARCHITECTURES}
    # The display name of the model family; a run whose family does not resolve keeps its architecture descriptor. Discovery
    # normalizes the stage (A0, B, A1).
    bases = [
        " · ".join([families.get(run.model_family or "") or run.model_label, *([] if run.stage is None else [run.stage]), _seed_text(run)])
        for run in runs
    ]
    return _separated(bases, runs, {})


def _artifact_state_label(
    inspection: run_discovery.EvaluationArtifactInspection,
) -> str:
    """Return one concise human lifecycle state with scoped coverage."""
    labels = {
        "ready": "available",
        "generating": "generating",
        "scoped_partial": "scoped partial",
        "missing": "missing",
        "invalid": "invalid",
    }
    label = labels[inspection.state]
    if inspection.state == "scoped_partial" and inspection.case_count is not None:
        return f"{label} ({inspection.case_count} case{'s' if inspection.case_count != 1 else ''})"
    return label


def _compatibility_issues(
    runs: Sequence[run_discovery.EvaluationRunDiscovery],
    labels: Mapping[str, str],
) -> tuple[str, ...]:
    """
    Return explicit persisted-metadata incompatibilities before artifact loading, naming each run by its short label from ``labels``.

    The Evaluation protocol is compared by the digest of the persisted Evaluation config, which runs evaluated at different
    steps share, never by the step-bound protocol identity of their artifacts.
    """
    if len(runs) < _MINIMUM_COMPARISON_RUNS:
        return ("Select at least two runs.",)
    fields = {
        "task": "task",
        "evaluation objective": "evaluation_protocol",
        "evaluation protocol": "evaluation_config_identity",
        "spatial stride": "spatial_stride",
    }
    issues = [f"{labels[run.key]}: {reason}" for run in runs for reason in run.metadata_issues]
    for label, field in fields.items():
        values = {getattr(run, field) for run in runs}
        if len(values) > 1:
            issues.append(f"Selected runs have incompatible {label}.")
    return tuple(issues)


def _compute_text(requested: str) -> str:
    """Return the HTML paragraph that states the analysis compute route."""
    return f"<p><b>Analysis compute:</b> {escape(compute.selection_status(requested))}. {_GPU_NOTE}</p>"


def _dispose_workflow(prepared: workflow.PreparedEvaluationWorkflow) -> None:
    """Close the panel and its rendered views before the session they read from, and the session whatever happens."""
    try:
        analysis.evaluation.panel.close_panel(prepared.panel)
    finally:
        prepared.close()


class _EvaluationWorkspaceController:
    """Bind one cached run catalog to task-inferred load-only workflows."""

    def __init__(
        self,
        catalog: run_discovery.EvaluationRunCatalog,
        *,
        kind: WorkspaceKind,
        title: str,
        evaluation_compute_device: str,
        keys: Mapping[Path, str],
        names: Mapping[Path, str],
    ) -> None:
        """Create one run explorer without loading numerical payloads; ``keys`` and ``names`` by run directory (``_run_keys``, ``_custom_names``)."""
        ui = analysis.ui
        self.catalog = catalog
        self.kind = kind
        self.title = title
        self._keys = dict(keys)
        self._names = dict(names)
        self.widths = ui.notebook.WidthScope()
        self.compute_preference = compute.AnalysisComputePreference(evaluation_compute_device)
        self._compute_text = _compute_text(self.compute_preference.requested)
        self._details = ""
        self._updating_compute = False
        compute_options = tuple(dict.fromkeys((evaluation_compute_device, "auto", "cpu", "cuda", *compute.visible_cuda_options())))
        self.compute_selector = ui.controls.dropdown(compute_options, description="Evaluation compute", value=evaluation_compute_device)
        self.compute_selector.observe(self._compute_device_changed, names="value")
        self.state = selection.EvaluationSelectionState(
            catalog,
            comparison=kind == "comparison",
        )
        self._workflow: workflow.PreparedEvaluationWorkflow | None = None
        self.detail_slot = ui.panel.PlotSlot()
        # One label per run over the whole catalog, so a run reads the same in the selector, the legends and the details; only the
        # details name the full run.
        self._labels = dict(zip((run.key for run in catalog.runs), _run_labels(catalog.runs), strict=True))
        by_name: dict[tuple[str, str | None, str | None, EvaluationStep | None], str] = {
            (run.task, run.dataset_id, run.run_name, run.evaluation_step): run.key for run in catalog.runs
        }
        options = [
            ui.selectors.RunOption(
                name=self._labels[run.key],
                family=run.model_family,
                key=run.key,
                issue="; ".join(run.metadata_issues) or None,
                # A B or A1 run stands below its A0 at the same evaluated step when that is listed.
                parent=by_name.get((run.task, run.dataset_id, run.a0_run_name, run.evaluation_step)),
            )
            for run in catalog.runs
        ]
        self.runs = ui.selectors.RunSelector(
            options, multiple=kind == "comparison", selected=self._initial_runs(), opened=True, close_on_pick=kind == "single"
        )
        self.runs.observe(self._render)
        details_header, details_body = ui.panel.disclosure("Details", self.detail_slot.widget)
        self.view = ui.panel.ViewPanel(
            [ui.panel.row(self.runs.header, self.compute_selector, details_header)],
            slot=ui.panel.PlotSlot(),
            popovers=[(self.runs.header, self.runs.body), (details_header, details_body)],
        )
        self.panel = widgets.VBox((ui.style.stylesheet_widget(), self.view.widget))
        self.panel.add_class(ui.style.ROOT_CLASS)
        self.panel.add_class("glp-host")
        self._render()

    def close(self) -> None:
        """Release the loaded artifact state and clear the panel, retaining the cached run catalog."""
        previous, self._workflow = self._workflow, None
        analysis.ui.viewers.render_view(self.view, lambda: None)
        if previous is not None:
            _dispose_workflow(previous)

    def _initial_runs(self) -> tuple[str, ...]:
        """Return the run (single) or the first compatible ready pair (comparison) the selector starts on."""
        known = {spec.family for spec in analysis.presentation.visual_semantics.ARCHITECTURES}
        runs = tuple(run for run in self.catalog.runs if run.model_family in known)
        if self.kind == "single":
            return tuple(run.key for run in runs[:1])
        for left_index, left in enumerate(runs):
            for right in runs[left_index + 1 :]:
                candidate = (left, right)
                if not _compatibility_issues(candidate, self._labels) and self._common_dataset_bindings(candidate):
                    return tuple(run.key for run in candidate)
        return ()

    def _say(self, summary: str, level: analysis.ui.controls.Level, details: str) -> None:
        """Show the one-line summary under the selectors and the details behind the «Details» disclosure."""
        self.view.status.set(summary, level)
        self._details = details
        self._show_details()

    def _show_details(self) -> None:
        self.detail_slot.show((HTML(f"{self._compute_text}{self._details}"),))

    def _compute_device_changed(self, change: Mapping[str, object]) -> None:
        """Update the one shared route while retaining mounted field choices."""
        if self._updating_compute:
            return
        requested = change.get("new")
        if not isinstance(requested, str):
            return
        try:
            self.compute_preference.set_requested(requested)
        except (ValueError, RuntimeError) as error:
            self._updating_compute = True
            try:
                self.compute_selector.value = self.compute_preference.requested
            finally:
                self._updating_compute = False
            self.view.status.set(f"Analysis compute unavailable: {error}", "warning")
            return
        self._compute_text = _compute_text(requested)
        self._show_details()

    def _run_by_key(self, key: str) -> run_discovery.EvaluationRunDiscovery:
        """Return one exact catalog entry, a run at its evaluated step, by its catalog key."""
        matches = tuple(run for run in self.catalog.runs if run.key == key)
        if len(matches) != 1:
            message = f"Selected run is absent from the Evaluation catalog: {key}"
            raise RuntimeError(message)
        return matches[0]

    def _group_for_run(
        self,
        run: run_discovery.EvaluationRunDiscovery,
    ) -> run_discovery.EvaluationRunGroup:
        """Return the exact logical experiment that owns one selected child."""
        matches = tuple(group for group in self.catalog.groups if run in group.children)
        if len(matches) != 1:
            message = "Selected Evaluation run has no unique logical experiment owner."
            raise RuntimeError(message)
        return matches[0]

    @staticmethod
    def _available_roles(
        run: run_discovery.EvaluationRunDiscovery,
    ) -> tuple[ArtifactRole, ...]:
        """Return every complete or explicitly scoped artifact role of one run that one panel may show (``_shown_together``)."""
        return _shown_together(
            tuple(
                role
                for role in _ARTIFACT_ROLES
                if (artifact := _artifact_for_role(run, role)) is not None and artifact.state in {"ready", "scoped_partial"}
            )
        )

    @staticmethod
    def _artifact_role(
        roles: Sequence[ArtifactRole],
    ) -> selection.ArtifactRole:
        """Collapse an available role inventory into shared selection state."""
        admitted = tuple(roles)
        if len(admitted) > 1:
            return "all"
        if len(admitted) == 1:
            return admitted[0]
        return "id"

    @staticmethod
    def _dataset_binding_label(
        *,
        dataset_name: str,
        role: ArtifactRole,
        declared_role: str | None = None,
    ) -> str:
        """Display the authored Dataset name and its exact evaluation role."""
        role_text = analysis.presentation.display_labels.evaluation_role_display_label(declared_role) if declared_role else _role_label(role)
        return f"{dataset_name} · {role_text}"

    def _dataset_bindings(
        self,
        run: run_discovery.EvaluationRunDiscovery,
    ) -> dict[str, tuple[str, ArtifactRole]]:
        """Return exact available Dataset choices and their artifact roles."""
        bindings: dict[str, tuple[str, ArtifactRole]] = {}
        if run.dataset_id is not None and run.id_artifact.state == "ready":
            bindings[f"id:{run.dataset_id}"] = (
                self._dataset_binding_label(dataset_name=run.dataset_id, role="id"),
                "id",
            )
        if run.dataset_id is not None and run.validation_artifact is not None and run.validation_artifact.state == "ready":
            label = self._dataset_binding_label(dataset_name=run.dataset_id, role="validation")
            bindings[f"validation:{run.dataset_id}"] = (label, "validation")
        for role, artifact in run.ood_artifacts.items():
            if artifact.state != "ready":
                continue
            dataset_ids = run.ood_dataset_ids[role]
            identity = common.serialization.canonical_json_sha256({"source_dataset_ids": list(dataset_ids)})
            labels = tuple(
                self._dataset_binding_label(dataset_name=dataset_name, role=artifact.role, declared_role=str(assignment["role"]))
                for dataset_name, assignment in zip(dataset_ids, run.evaluation_assignments[role], strict=True)
            )
            bindings[f"{role}:{identity}"] = (" + ".join(dict.fromkeys(labels)), artifact.role)
        return bindings

    def _common_dataset_bindings(
        self,
        runs: Sequence[run_discovery.EvaluationRunDiscovery],
    ) -> dict[str, tuple[str, ArtifactRole]]:
        """Return the exact available Material/Dataset intersection."""
        admitted = tuple(runs)
        if not admitted:
            return {}
        inventories = tuple(self._dataset_bindings(run) for run in admitted)
        keys = set(inventories[0])
        for inventory in inventories[1:]:
            keys.intersection_update(inventory)
        result: dict[str, tuple[str, ArtifactRole]] = {}
        for key in sorted(keys):
            values = {inventory[key] for inventory in inventories}
            if len(values) == 1:
                result[key] = next(iter(values))
        return result

    def _unshared_roles(
        self,
        runs: Sequence[run_discovery.EvaluationRunDiscovery],
        shared: Sequence[ArtifactRole],
    ) -> dict[str, str]:
        """Return why each role some selected run holds is not offered: a run without it ready, or another Dataset binding."""
        refused: dict[str, str] = {}
        for role in _ARTIFACT_ROLES:
            if role in shared:
                continue
            lacking = [self._labels[run.key] for run in runs if (artifact := _artifact_for_role(run, role)) is None or artifact.state != "ready"]
            if len(lacking) < len(runs):
                alone = _VALIDATION_ALONE if role == "validation" else "different dataset binding per run"
                refused[role] = f"not ready in {', '.join(lacking)}" if lacking else alone
        return refused

    def _status_html(
        self,
        run: run_discovery.EvaluationRunDiscovery,
        *,
        selected_roles: Sequence[ArtifactRole],
        detail: str | None = None,
        material_coverage: Sequence[tuple[str, str, ArtifactRole]] = (),
    ) -> str:
        """Return one compact EDA-aligned overview and lifecycle action."""
        del selected_roles
        label = self._labels[run.key]
        step = run.evaluation_step
        coverage_roles = _ARTIFACT_ROLES
        coverage = (
            "; ".join(
                f"{analysis.presentation.display_labels.material_role_display_label(material, declared_role)} · "
                f"{_artifact_state_label(cast('run_discovery.EvaluationArtifactInspection', _artifact_for_role(run, slot)))}"
                for material, declared_role, slot in material_coverage
            )
            if material_coverage
            else "; ".join(
                f"{_role_label(role)} · {_artifact_state_label(artifact)}"
                for role in coverage_roles
                if (artifact := _artifact_for_role(run, role)) is not None
            )
        )
        rows = (
            (
                "Task",
                analysis.presentation.display_labels.task_display_label(
                    run.task,
                ),
            ),
            ("Model", label if label.startswith(run.model_label) else f"{label} ({run.model_label})"),
            ("Stage", run.stage or "—"),
            ("Seed", "—" if run.seed is None else str(run.seed)),
            ("Metadata", "; ".join(run.metadata_issues) if run.metadata_issues else "Available"),
            ("Run name", run.run_name),
            ("Dataset", run.dataset_id or "unavailable"),
            ("Run directory", self._keys[run.run_dir]),  # the key of ``run_names``, ready to copy
            (
                "Protocol",
                "unavailable"
                if run.evaluation_protocol is None
                else analysis.presentation.display_labels.evaluation_protocol_display_label(run.evaluation_protocol),
            ),
            ("Spatial stride", "—" if run.spatial_stride is None else str(run.spatial_stride)),
            ("Evaluated Δt", "—" if step is None else transient_plots.step_display(step.time_step_h, step.step_mode)),
            ("Run state", run.status),
            ("Artifact coverage", coverage),
        )
        # Labels bold on one line, values left-aligned right behind the widest label, all starting at the top of their row.
        table = "".join(
            f"<tr><th style='{_LABEL_CELL}'>{escape(label)}</th><td style='{_VALUE_CELL}'>{escape(value)}</td></tr>" for label, value in rows
        )
        states = {artifact.state for artifact in run.artifacts()}
        command = ""
        if states.intersection({"missing", "scoped_partial"}):
            command = f"<p><b>Generate full artifact coverage</b><br><code>{escape(run.artifact_command)}</code></p>"
        extra = "" if detail is None else f"<p>{escape(detail)}</p>"
        return f"<h3>Run overview</h3><table style='overflow-wrap:anywhere;margin-left:0'>{table}</table>{extra}{command}"

    def _publish(self, load: Callable[[], _Outcome]) -> None:
        """
        Load one selection inside the publication of the panel, so only the newest selection shows or reports its outcome.

        A selection made while ``load`` runs, or while its panel is displayed, supersedes it: its prepared panel is closed
        unshown and its summary, details and failure are dropped. The panel it replaces is closed after the new one is shown.
        """
        outcomes: list[_Outcome] = []
        requested: list[int] = []

        def plot() -> widgets.Widget | None:
            requested.append(self.view.generation)  # ``render_view`` superseded before calling this: the generation of this request
            outcomes.append(load())
            return None if outcomes[0].prepared is None else outcomes[0].prepared.panel

        published = analysis.ui.viewers.render_view(self.view, plot)
        outcome = outcomes[0] if outcomes else None
        if not published or requested[0] != self.view.generation:
            if outcome is not None and outcome.prepared is not None:
                _dispose_workflow(outcome.prepared)
            return
        previous, self._workflow = self._workflow, None if outcome is None else outcome.prepared
        if outcome is None:  # the load itself failed; the panel shows the failure in the plot's place
            self._say("Loading the Evaluation failed; the failure is shown below.", "error", "")
        else:
            self._say(outcome.summary, outcome.level, outcome.details)
        if previous is not None:
            _dispose_workflow(previous)

    def _render(self) -> None:
        """Dispatch the selected runs through their persisted task metadata."""
        if self.kind == "single":
            self._render_single()
        else:
            self._render_comparison()

    def _render_single(self) -> None:
        """Render every available Dataset role for one exact selected run."""
        keys = self.runs.selected()
        if not keys:
            self._publish(lambda: _Outcome(None, "Select a run.", "warning", "<p>No run with architecture metadata is selected.</p>"))
            return
        run = self._run_by_key(str(keys[0]))
        group = self._group_for_run(run)
        self.state.select_experiment(group.identity_sha256, keys=(run.key,))
        selected_roles = self._available_roles(run)
        self.state.select_artifact_role(self._artifact_role(selected_roles))
        self._publish(lambda: self._load_single(run, selected_roles))

    def _load_single(self, run: run_discovery.EvaluationRunDiscovery, selected_roles: tuple[ArtifactRole, ...]) -> _Outcome:
        """Prepare the workflow of one run, or say why none is prepared; the caller publishes the outcome."""
        if not run.evaluable:
            detail = "This run is not terminal and checkpoint-admitted for Evaluation."
            return _Outcome(None, detail, "warning", self._status_html(run, selected_roles=selected_roles, detail=detail))
        if not selected_roles:
            states = {artifact.state for artifact in run.artifacts()}
            if "generating" in states:
                detail = "Artifact generation is active; completed staging payloads remain hidden until atomic publication."
            elif "invalid" in states:
                detail = "Artifact evidence is invalid or stale and was not admitted."
            else:
                detail = "No completed artifact is available; generation remains an explicit host workflow."
            return _Outcome(None, detail, "warning", self._status_html(run, selected_roles=(), detail=detail))
        scoped_roles: tuple[ArtifactRole, ...] = tuple(
            role for role in selected_roles if (artifact := _artifact_for_role(run, role)) is not None and artifact.state == "scoped_partial"
        )
        artifact_roots: dict[workflow.ArtifactSelectionRole, Path] = {
            role: artifact.root for role in scoped_roles if (artifact := _artifact_for_role(run, role)) is not None
        }
        sections: Sequence[str] | str = ("sample_viewer",) if scoped_roles and run.task == "transient_drying" else "all"
        try:
            prepared = workflow.prepare_single_model_evaluation_workspace(
                run.run_dir,
                label=self._names.get(run.run_dir) or self._labels[run.key],
                evaluation_step=run.evaluation_step,
                expected_task=run.task,
                artifact_roles=selected_roles,
                artifact_roots=artifact_roots or None,
                sections=sections,
                selection_state=self.state,
                evaluation_compute_device=self.compute_preference,
                widths=self.widths,
            )
        except Exception as error:  # noqa: BLE001 -- bounded notebook status
            detail = f"Artifact admission failed ({type(error).__name__}): {error}"
            return _Outcome(None, detail, "error", self._status_html(run, selected_roles=selected_roles, detail=detail))
        try:
            return self._single_outcome(run, selected_roles, scoped_roles, prepared)
        except BaseException:
            _dispose_workflow(prepared)  # nothing publishes it: its session must not stay open
            raise

    def _single_outcome(
        self,
        run: run_discovery.EvaluationRunDiscovery,
        selected_roles: tuple[ArtifactRole, ...],
        scoped_roles: tuple[ArtifactRole, ...],
        prepared: workflow.PreparedEvaluationWorkflow,
    ) -> _Outcome:
        """Return the outcome of one prepared single-run workflow: its summary and the run overview with the material coverage."""
        listed = _listed_roles((run,))
        unavailable = tuple(role for role in listed if role not in selected_roles)
        availability_detail: str | None = None
        if scoped_roles:
            availability_detail = "Selected-case evidence is admitted for Single-case Evaluation only; aggregate coverage remains unavailable."
        elif unavailable:
            availability_detail = (
                "Available Dataset roles were loaded automatically; unavailable roles remain capability-gated: "
                + ", ".join(f"{_role_label(role)} ({_VALIDATION_ALONE})" if role == "validation" else _role_label(role) for role in unavailable)
                + "."
            )
        material_coverage: tuple[tuple[str, str, ArtifactRole], ...] = ()
        session_inventory = getattr(getattr(prepared, "session", None), "partitioned_case_inventory", None)
        if callable(session_inventory):
            entries = tuple(cast("Any", session_inventory)())
            unique: dict[tuple[str, str, ArtifactRole], tuple[int, int]] = {}
            artifact_positions: dict[Path, int] = {}
            for entry in entries:
                role = cast("ArtifactRole", entry.dataset_role)
                assignment = getattr(entry, "evaluation_assignment", None)
                declared_role = str(assignment["role"]) if isinstance(assignment, Mapping) else role
                artifact_position = artifact_positions.setdefault(
                    entry.artifact_root,
                    len(artifact_positions),
                )
                material_position = entry.dataset_name.find(entry.material_family)
                unique.setdefault(
                    (entry.material_family, declared_role, role),
                    (
                        artifact_position,
                        material_position if material_position >= 0 else len(entry.dataset_name),
                    ),
                )
            material_coverage = tuple(
                key
                for key, _position in sorted(
                    unique.items(),
                    key=lambda item: (*item[1], item[0][0]),
                )
            )
        return _Outcome(
            prepared,
            f"{self._labels[run.key]}: {len(selected_roles)} of {len(listed)} dataset roles loaded.",
            "normal",
            self._status_html(run, selected_roles=selected_roles, detail=availability_detail, material_coverage=material_coverage),
        )

    def _render_comparison(self) -> None:
        """Render one task-compatible comparison over every dataset role the selected runs share."""
        selected = tuple(self._run_by_key(str(key)) for key in self.runs.selected())
        issues = list(_compatibility_issues(selected, self._labels))
        bindings = self._common_dataset_bindings(selected)
        if selected and not bindings:
            issues.append("Selected runs share no available Material/Dataset artifact.")
        if issues:
            items = "".join(f"<li>{escape(issue)}</li>" for issue in dict.fromkeys(issues))
            note = "All discovered runs remain visible; incompatible artifacts are capability-gated."
            html = f"<h3>Compatible selected runs</h3><ul>{items}</ul><p>{note}</p>{self._run_names(selected)}"
            self._publish(lambda: _Outcome(None, issues[0], "warning", html))
            return
        shared = {role for _label, role in bindings.values()}
        roles = _shown_together(tuple(role for role in _ARTIFACT_ROLES if role in shared))
        self.state.select_catalog_runs(tuple(run.key for run in selected))
        self.state.select_artifact_role(self._artifact_role(roles))
        self._publish(lambda: self._load_comparison(selected, roles))

    def _load_comparison(self, selected: tuple[run_discovery.EvaluationRunDiscovery, ...], roles: tuple[ArtifactRole, ...]) -> _Outcome:
        """
        Prepare the comparison of the selected runs over ``roles``, or say why none is prepared; the caller publishes the outcome.

        The panel and the details, of a failure too, name the compared runs by labels unique over them (``_run_labels`` of the
        selection) or their custom names: a facet the catalog needs only against a run outside the comparison is shown for none
        of them, and the facets they share, then the run key, stand once under every figure and table title of the panel
        (``evaluation_panel.set_figure_subtitle``).
        """
        labels = _run_labels(selected, compared=True, names=self._names)
        compared = dict(zip((run.key for run in selected), labels, strict=True))
        try:
            prepared = workflow.prepare_model_comparison_evaluation_workspace(
                tuple(run.run_dir for run in selected),
                labels=labels,
                evaluation_steps=tuple(run.evaluation_step for run in selected),
                expected_task=selected[0].task,
                artifact_roles=roles,
                sections="all",
                selection_state=self.state,
                evaluation_compute_device=self.compute_preference,
                widths=self.widths,
                refused_roles=self._unshared_roles(selected, roles),
            )
        except Exception as error:  # noqa: BLE001 -- bounded notebook status
            detail = f"{type(error).__name__}: {error}"
            html = f"<h3>Compatibility warning</h3><p>{escape(detail)}</p>{self._run_names(selected, compared)}"
            return _Outcome(None, f"Compatibility warning ({detail})", "error", html)
        try:
            analysis.evaluation.panel.set_figure_subtitle(prepared.panel, _comparison_facets(selected, self._names)[1])
            return self._comparison_outcome(selected, roles, prepared, compared)
        except BaseException:
            _dispose_workflow(prepared)  # nothing publishes it: its session must not stay open
            raise

    def _comparison_outcome(
        self,
        selected: tuple[run_discovery.EvaluationRunDiscovery, ...],
        roles: tuple[ArtifactRole, ...],
        prepared: workflow.PreparedEvaluationWorkflow,
        compared: Mapping[str, str],
    ) -> _Outcome:
        """Return the outcome of one prepared comparison: its summary, each run's label (``compared``) with its full name, and the roles."""
        admitted = [role for role in roles if role not in prepared.refused_roles]
        refused = "".join(f"<li>{escape(_role_label(role))}: {escape(reason)}</li>" for role, reason in prepared.refused_roles.items())
        names = escape(", ".join(_role_label(role) for role in admitted))
        return _Outcome(
            prepared,
            f"{len(selected)} runs compared on {len(admitted)} of {len(_listed_roles(selected))} dataset roles.",
            "normal",
            f"<h3>Compatible selected runs</h3>{self._run_names(selected, compared)}"
            f"<p>{len(selected)} artifacts admitted for {names} using exact persisted metadata.</p>"
            + (f"<p>Not available:</p><ul>{refused}</ul>" if refused else ""),
        )

    def _run_names(self, selected: Sequence[run_discovery.EvaluationRunDiscovery], labels: Mapping[str, str] | None = None) -> str:
        """Return the list of each selected run's short label (of ``labels``, else the catalog's) with its full name and its key; none for no run."""
        shown = self._labels if labels is None else labels
        runs = "".join(
            f"<li>{escape(shown[run.key])}: {escape(run.run_name)} <code>{escape(self._keys[run.run_dir])}</code></li>" for run in selected
        )
        return f"<ul>{runs}</ul>" if runs else ""


def _summary(
    catalog: run_discovery.EvaluationRunCatalog,
    *,
    kind: WorkspaceKind,
) -> str:
    """Build one concise plain-text discovery and artifact audit."""
    task_counts = ", ".join(f"{task}={count}" for task, count in sorted(catalog.counts_by_task.items())) or "none"
    states = ", ".join(f"{state}={count}" for state, count in sorted(catalog.counts_by_artifact_state.items())) or "none"
    return (
        f"Evaluation workspace summary\n\n"
        f"Mode: {kind}\n"
        f"Discovered runs: {len(catalog.runs)}\n"
        f"Logical experiments: {len(catalog.groups)}\n"
        f"Tasks: {task_counts}\n"
        f"Artifact roles: {states}\n"
        f"Discovery issues: {len(catalog.issues)}"
    )


def prepare_evaluation_workspace(
    *,
    experiments_root: Path | str | None = None,
    storage_root: Path | str | None = None,
    kind: WorkspaceKind,
    title: str,
    evaluation_compute_device: str = "auto",
    run_names: Mapping[str, str] | None = None,
) -> PreparedEvaluationWorkspace:
    """
    Discover runs once and prepare one automatic Evaluation notebook workspace.

    ``run_names`` maps a run's directory relative to the storage root, in POSIX form (the «Run directory» of the details), to the
    custom name that replaces its label in every figure, table and export of the views; the run choice keeps the automatic
    label. A key starts with the experiments root's name (``03_experiments/...``), also where that directory is a link, and a
    name is stripped of surrounding whitespace. A key that names no discovered run, an empty name, or one name for two runs
    raises ``ValueError``.
    """
    if kind not in {"single", "comparison"}:
        message = f"Unsupported Evaluation workspace kind {kind!r}."
        raise ValueError(message)
    if experiments_root is not None and storage_root is not None:
        message = "Provide experiments_root or storage_root, not both."
        raise ValueError(message)
    compute.admit_analysis_request(evaluation_compute_device)
    compute_status = compute.selection_status(evaluation_compute_device)
    root = Path(experiments_root) if experiments_root is not None else common.paths.get_experiments_root(storage_root=storage_root)
    catalog = run_discovery.discover_evaluation_runs(root)
    keys = _run_keys(catalog.runs, root)
    names = _custom_names(keys, run_names or {})
    if not catalog.groups:
        message = "No persisted Evaluation runs were discovered. Complete or inspect Training runs below the canonical experiments root."
        empty_catalog = run_discovery.EvaluationRunCatalog(
            catalog.runs,
            catalog.groups,
            (
                *catalog.issues,
                run_discovery.EvaluationDiscoveryIssue(Path(root), message),
            ),
            catalog.counts_by_task,
            catalog.counts_by_status,
            catalog.counts_by_identity,
            catalog.counts_by_artifact_state,
        )
        placeholder = analysis.ui.panel.ViewPanel((), status=analysis.ui.controls.StatusLine(message, "warning"))
        return PreparedEvaluationWorkspace(
            catalog=empty_catalog,
            selection_state=None,
            panel=placeholder.widget,
            summary_text=_summary(empty_catalog, kind=kind) + f"\nAnalysis compute: {compute_status}",
            kind=kind,
            _controller=None,
        )
    controller = _EvaluationWorkspaceController(
        catalog,
        kind=kind,
        title=title,
        evaluation_compute_device=evaluation_compute_device,
        keys=keys,
        names=names,
    )
    return PreparedEvaluationWorkspace(
        catalog=catalog,
        selection_state=controller.state,
        panel=controller.panel,
        summary_text=_summary(catalog, kind=kind) + f"\nAnalysis compute: {compute_status}",
        kind=kind,
        _controller=controller,
    )


def prepare_single_model_evaluation_workspace(
    *,
    experiments_root: Path | str | None = None,
    storage_root: Path | str | None = None,
    title: str = "Single-model Evaluation",
    evaluation_compute_device: str = "auto",
    run_names: Mapping[str, str] | None = None,
) -> PreparedEvaluationWorkspace:
    """Prepare automatic single-model Evaluation without run-name cells; ``run_names`` as in ``prepare_evaluation_workspace``."""
    return prepare_evaluation_workspace(
        experiments_root=experiments_root,
        storage_root=storage_root,
        kind="single",
        title=title,
        evaluation_compute_device=evaluation_compute_device,
        run_names=run_names,
    )


def prepare_model_comparison_evaluation_workspace(
    *,
    experiments_root: Path | str | None = None,
    storage_root: Path | str | None = None,
    title: str = "Model comparison",
    evaluation_compute_device: str = "auto",
    run_names: Mapping[str, str] | None = None,
) -> PreparedEvaluationWorkspace:
    """Prepare automatic compatible-run comparison without a Python run list; ``run_names`` as in ``prepare_evaluation_workspace``."""
    return prepare_evaluation_workspace(
        experiments_root=experiments_root,
        storage_root=storage_root,
        kind="comparison",
        title=title,
        evaluation_compute_device=evaluation_compute_device,
        run_names=run_names,
    )
