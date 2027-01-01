"""Classify and validate executable experiment, saved-resume and search configs.

Responsibilities:
  - Identify workflow families from strict root-schema ownership
  - Resolve experiments and studies through their owners
  - Validate an exact run-owned resolved config without applying authored overrides
  - Return typed task, run-label, and source-path summaries
  - Report the existing run directories of the requested unit and the frozen source tree it last ran in
  - Reject a config of the other workflow with the command that runs it

Design principles:
  - Mixed schema ownership fails before workflow dispatch
  - Semantic admission delegates to the maintained configuration and study loaders
  - Inspection allocates no GPU, scheduler, run, or study state
  - Source-tree discovery reads saved summaries only after the workflow is admitted
  - Saved-config resume checks structure only; the scientific implementation that runs it is known once the binding is

This module does NOT:
  - Submit the suggested commands or execute training and optimization
  - Define model, loss, temporal, or budget semantics
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import common, experiments

from . import experiments_config_loader as loader
from . import experiments_config_naming as config_naming

if TYPE_CHECKING:
    from collections.abc import Mapping

EXPERIMENT_FAMILY = "experiment"
OPTUNA_FAMILY = "optuna"
_WORKFLOW_FAMILY = {"train": EXPERIMENT_FAMILY, "optuna": OPTUNA_FAMILY}


@dataclass(frozen=True, slots=True)
class ConfigPreflight:
    """Describe one strictly validated executable config without runtime allocation.

    ``unit_run_dirs`` are the existing run directories of the request: the one run it
    names, or a study's trials. ``unit_study_dir`` is a study's directory.
    ``bound_source_tree`` is the ``<commit12>-<fingerprint12>`` tree the unit last
    ran in and is set by :func:`validate_workflow` only.
    """

    family: str
    task: str
    run_label: str
    source_path: Path
    canonical_path: str
    unit_run_dirs: tuple[Path, ...] = ()
    unit_study_dir: Path | None = None
    bound_source_tree: str | None = None


def _canonical_config_path(path: Path) -> str:
    """Return a stable repository-relative config path when one is available."""
    source = path.expanduser().resolve()
    project_root = common.paths.get_project_root().expanduser().resolve()
    try:
        return source.relative_to(project_root).as_posix()
    except ValueError:
        return str(source)


def _classify_root(raw: Mapping[str, object]) -> str:
    """Classify strict schema ownership from parsed root keys, never path names."""
    from src.experiments.tuning import experiments_tuning_space as spaces  # noqa: PLC0415

    experiment_keys = loader.EXPERIMENT_ROOT_KEYS.intersection(raw)
    search_keys = set(spaces.FILE_KEYS).intersection(raw)
    if experiment_keys and search_keys:
        msg = f"Configuration root mixes experiment and search sections. Experiment={sorted(experiment_keys)}, search={sorted(search_keys)}."
        raise loader.ConfigError(msg)
    if search_keys:
        return OPTUNA_FAMILY
    if experiment_keys:
        return EXPERIMENT_FAMILY
    msg = f"Configuration family could not be identified from strict root ownership. Found root keys: {sorted(raw)}."
    raise loader.ConfigError(msg)


def _saved_resume_config_path(source: Path, resume: Path | str | None) -> Path | None:
    """Identify an exact run-owned config path and validate its storage boundary."""
    if resume is None:
        return None
    source_path = source.resolve(strict=True)
    run_dir = Path(resume).expanduser().resolve(strict=False)
    if source_path != (run_dir / common.paths.RUN_CONFIG_FILENAME).resolve(strict=False):
        return None
    run_dir = run_dir.resolve(strict=True)
    if not run_dir.is_dir():
        msg = f"Resume target is not a run directory: {run_dir}"
        raise loader.ConfigError(msg)
    storage_root = common.paths.get_storage_root().expanduser().resolve(strict=False)
    if not run_dir.is_relative_to(storage_root):
        msg = f"Saved-effective resume must remain below durable storage: {run_dir}"
        raise loader.ConfigError(msg)
    saved_config = (run_dir / common.paths.RUN_CONFIG_FILENAME).resolve(strict=True)
    if saved_config != source_path or not saved_config.is_file():
        msg = f"Saved-effective resume config must be the exact run-owned {common.paths.RUN_CONFIG_FILENAME}: {source_path}"
        raise loader.ConfigError(msg)
    return saved_config


def _inspect_experiment(
    source: Path,
    *,
    length: int | None = None,
    train_dataset: str | None = None,
    revision: str | None = None,
    seed: int | None = None,
    resume: Path | str | None = None,
) -> ConfigPreflight:
    """Validate one experiment, or the saved config of the run ``resume`` names, which takes no override."""
    raw = loader.load_authored_config(source)
    saved_resume_config = _saved_resume_config_path(source, resume)
    resolved: Mapping[str, Any]
    if saved_resume_config is not None:
        if any(value is not None for value in (length, train_dataset, revision, seed)):
            msg = "Saved-effective resume config does not accept semantic overrides; resume the saved config unchanged."
            raise loader.ConfigError(msg)
        resolved = loader.validate_resolved_config(raw, verify_layout_identity=False)
        unit_run_dirs: tuple[Path, ...] = (saved_resume_config.parent,)
    else:
        raw = loader.apply_training_overrides(raw, length=length, train_dataset=train_dataset, revision=revision, seed=seed)
        resolved = loader.resolve_config(raw, source=config_naming.config_source_from_path(source))
        run_dir = common.paths.resolve_config_run_dir(resolved)
        unit_run_dirs = (run_dir,) if run_dir.is_dir() else ()
    return ConfigPreflight(
        EXPERIMENT_FAMILY, resolved["task"], resolved["run"]["name"], source.resolve(), _canonical_config_path(source), unit_run_dirs
    )


def _inspect_study(source: Path, **options: Any) -> ConfigPreflight:
    """Validate the study that a search file and the options of ``load_study`` name."""
    from src.experiments.tuning import experiments_tuning_study as studies  # noqa: PLC0415

    study = studies.load_study(source, **options)
    trials = experiments.source_binding.existing_study_run_dirs(study.folder)
    return ConfigPreflight(OPTUNA_FAMILY, study.space.task, study.name, source.resolve(), _canonical_config_path(source), trials, study.folder)


def validate_workflow(path: Path | str, *, requested_workflow: str, **options: Any) -> ConfigPreflight:
    """
    Strictly validate one config without allocating runtime state and reject workflow-family mismatches.

    Parameters
    ----------
    path : Path | str
        An experiment config, a search file, or the ``config.yaml`` of the run directory given as ``resume``, which is admitted as
        saved effective state: only its structure is validated, because the implementation that will run it is chosen afterwards.
    requested_workflow : str
        ``train`` or ``optuna``.
    **options : Any
        For ``train`` ``length``, ``train_dataset``, ``revision``, ``seed`` and ``resume``; for ``optuna`` those of ``load_study``.

    Returns
    -------
    ConfigPreflight
        The summary, with the frozen source tree the unit's newest Slurm session ran in (``None`` for a new unit).

    """
    if requested_workflow not in _WORKFLOW_FAMILY:
        msg = f"Unsupported config workflow preflight: {requested_workflow!r}."
        raise ValueError(msg)
    source = Path(path).expanduser()
    family = _classify_root(loader.load_yaml(source))
    if family != _WORKFLOW_FAMILY[requested_workflow]:
        workflow = "optuna" if family == OPTUNA_FAMILY else "train"
        msg = f"This config belongs to another workflow; run ./scripts/slurm_ml.sh RESOURCE_OPTIONS {workflow} '{_canonical_config_path(source)}'."
        raise loader.ConfigError(msg)
    result = _inspect_study(source, **options) if family == OPTUNA_FAMILY else _inspect_experiment(source, **options)
    return replace(result, bound_source_tree=experiments.source_binding.bound_source_tree_id(result.unit_run_dirs, study=result.unit_study_dir))
