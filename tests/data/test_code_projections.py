"""Protect the declared code projections that decide scientific implementation identity.

Responsibilities:
  - Check that every declared projection resolves, and that every static import of every member is classified
  - Check on one synthetic tree which imports the classification reports, and that it reports contradictory runtime bindings of a name
  - Check member resolution including package initializers, the syntax-only digest, composition, and the task separation of the training projections
  - Check that the model projection follows fit and application code while loss, metric and lifecycle edits spare it
  - Check that the analysis projection includes the model projection of its task and follows metric and artifact code
    while training-only edits and the other task spare it
  - Check that the owners compute their identities from their declared projections

Design principles:
  - Classification is verified from the source syntax and never by importing or executing members
  - Projection fixtures are tiny test-owned trees; the real tree is only read
  - One resolver of the real tree is shared by the projection checks; synthetic trees get new ones
  - A scientific dependency can no longer be omitted silently: a new import must be added to a projection or exempted with a reason

This module does NOT:
  - Prove that a classification is scientifically right; the projection owners declare it
  - Test the Dataset, checkpoint, Generation or Optuna lifecycles that consume the digests
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from support import import_closure

from src import common, datasets, domain, generation, learning
from src.analysis.artifacts import analysis_artifact_contracts as artifact_contracts
from src.experiments.tuning import experiments_tuning_optuna as optuna_runtime

if TYPE_CHECKING:
    from collections.abc import Mapping

CodeProjection = common.code_identity.CodeProjection

_SOURCE_ROOT = Path(common.code_identity.__file__).resolve().parents[1]
_PER_TASK_TABLES: dict[str, Mapping[str, CodeProjection]] = {
    "dataset_conversion": datasets.packages.reproduction.DATASET_CONVERSION_PROJECTIONS,
    "model": learning.training.checkpoint.MODEL_PROJECTIONS,
    "training": learning.training.checkpoint.TRAINING_PROJECTIONS,
    "hpo": optuna_runtime.HPO_PROJECTIONS,
    "analysis": artifact_contracts.ANALYSIS_PROJECTIONS,
}
_DECLARED: tuple[CodeProjection, ...] = (
    generation.contracts.source.GENERATION_INPUT_PROJECTION,
    generation.contracts.source.GENERATION_SOURCE_PROJECTION,
    *(projection for table in _PER_TASK_TABLES.values() for projection in table.values()),
)
_PROJECTIONS: dict[str, CodeProjection] = {projection.name: projection for projection in _DECLARED}
# Declared projections that decide no Generation, Dataset, model, training, study or analysis identity.
_OUTSIDE_THE_SWEEP = {
    "neuraloperator": "digest of the installed third-party neuraloperator package, not of src",
}
_ONE = "value = 1\n"


@pytest.fixture(scope="module")
def real_tree() -> import_closure.SourceTree:
    """Share the cached file analyses of the unchanged executing source tree across this module's projection checks."""
    return import_closure.SourceTree(_SOURCE_ROOT)


def _write_tree(root: Path, files: Mapping[str, str]) -> None:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _declared_projection_names() -> set[str]:
    """Return the name of every ``CodeProjection`` that the source syntax constructs, found without importing a module."""
    names: set[str] = set()
    for path in sorted(_SOURCE_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "CodeProjection(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and ast.unparse(node.func).rsplit(".", 1)[-1] == "CodeProjection":
                [name] = [keyword.value for keyword in node.keywords if keyword.arg == "name"]
                assert isinstance(name, ast.Constant), path
                names.add(str(name.value))
    return names


def test_all_declared_projections_are_covered() -> None:
    """Cover generation input and source, and the Dataset view, model, training, study and analysis projection of each task.

    The sweep must equal every projection the source declares, apart from the reasoned exceptions, so dropping one from
    the tables above or declaring a new one without sweeping it fails here; every projection keeps its own name.
    """
    declared = _declared_projection_names()
    assert set(_PROJECTIONS) == declared - set(_OUTSIDE_THE_SWEEP)
    assert set(_OUTSIDE_THE_SWEEP) <= declared
    [tasks] = {frozenset(table) for table in _PER_TASK_TABLES.values()}  # every table owns a projection for the same tasks
    assert len(tasks) > 1
    assert all(domain.tasks.registry.get_task(task_id).id == task_id for task_id in tasks)
    assert len(_PROJECTIONS) == len(_DECLARED)


@pytest.mark.parametrize("name", sorted(_PROJECTIONS))
def test_every_static_import_of_every_member_is_classified(real_tree: import_closure.SourceTree, name: str) -> None:
    """
    Require each intra-src import of a member to be a member, infrastructure, an exemption, or cross-task.

    Every package name a member reaches has one runtime module, so alias resolution never has to pick between two.
    """
    unclassified = import_closure.unclassified_imports(_PROJECTIONS[name], real_tree)
    assert not unclassified, "\n".join(item.message() for item in unclassified)
    contradictions = import_closure.contradictory_aliases(_PROJECTIONS[name], real_tree)
    assert not contradictions, "\n".join(item.message() for item in contradictions)


def test_exemptions_and_infrastructure_name_existing_modules_outside_their_projection() -> None:
    """Keep the entries from going stale after a rename or removal, and a module either hashed or exempted."""
    entries = {
        **common.code_identity.INFRASTRUCTURE_MODULES,
        **{
            name: reason
            for projection in _PROJECTIONS.values()
            for part in import_closure.flatten(projection)
            for name, reason in part.exemptions.items()
        },
    }
    for name, reason in entries.items():
        assert (_SOURCE_ROOT / name).is_file(), name
        assert reason.strip(), name
    for directory, reason in common.code_identity.INFRASTRUCTURE_DIRECTORIES.items():
        assert (_SOURCE_ROOT / directory).is_dir(), directory
        assert reason.strip(), directory
    for projection in _PROJECTIONS.values():
        assert set(projection.members()).isdisjoint(projection.exemptions), projection.name


def test_the_import_check_reports_every_unclassified_runtime_import_and_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct, aliased, function-local and lazily tabled imports count; typed-only, exempt, infrastructure and other-task ones do not."""
    _write_tree(
        tmp_path,
        {
            "__init__.py": "",
            "pkg/__init__.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from . import pkg_typing_only as aliased\n"
                "_MODULES = {'aliased': 'pkg_aliased'}\n"
            ),
            "pkg/pkg_member.py": (
                "from src import pkg\n"
                "from . import pkg_direct, pkg_exempt, pkg_infra, pkg_transient_dispatch\n"
                "def run() -> object:\n"
                "    from . import pkg_local as local\n"
                "    return pkg.aliased, local\n"
            ),
            **{f"pkg/pkg_{name}.py": _ONE for name in ("typing_only", "aliased", "direct", "exempt", "infra", "transient_dispatch", "local")},
        },
    )
    monkeypatch.setattr(common.code_identity, "INFRASTRUCTURE_MODULES", {"pkg/pkg_infra.py": "test infrastructure module"})
    projection = CodeProjection(
        name="synthetic", files=("pkg/pkg_member.py",), excluded_markers=("transient",), exemptions={"pkg/pkg_exempt.py": "test exemption"}
    )
    tree = import_closure.SourceTree(tmp_path)
    reported = {(item.lineno, item.target) for item in import_closure.unclassified_imports(projection, tree)}
    assert reported == {(2, "pkg/pkg_direct.py"), (4, "pkg/pkg_local.py"), (5, "pkg/pkg_aliased.py")}
    assert import_closure.contradictory_aliases(projection, tree) == []

    # Two runtime bindings of one package name leave its module undecided.
    _write_tree(tmp_path, {"pkg/__init__.py": "from . import pkg_local as aliased\n_MODULES = {'aliased': 'pkg_aliased'}\n"})
    [contradiction] = import_closure.contradictory_aliases(projection, import_closure.SourceTree(tmp_path))
    assert (contradiction.name, contradiction.targets) == ("aliased", ("pkg/pkg_aliased.py", "pkg/pkg_local.py"))


def test_members_resolve_directories_recursively_with_markers_and_never_filter_explicit_files(tmp_path: Path) -> None:
    """Remove other-task directory members by filename marker while keeping explicitly declared files."""
    _write_tree(
        tmp_path,
        {
            "area/area_core.py": _ONE,
            "area/sub/area_deep.py": _ONE,
            "area/area_transient_only.py": _ONE,
            "area/not_python.txt": "text\n",
            "single.py": _ONE,
            "other/other_transient_declared.py": _ONE,
        },
    )
    projection = CodeProjection(
        name="synthetic",
        directories=("area",),
        files=("single.py", "other/other_transient_declared.py"),
        excluded_markers=("transient",),
    )
    assert projection.members(tmp_path) == (
        "area/area_core.py",
        "area/sub/area_deep.py",
        "other/other_transient_declared.py",
        "single.py",
    )


def test_members_add_the_package_initializers_up_to_the_source_root(tmp_path: Path) -> None:
    """Hash the initializers a member runs through, existing ones only, without adding unrelated packages."""
    _write_tree(
        tmp_path,
        {
            "__init__.py": "",
            "area/__init__.py": "",
            "area/sub/area_deep.py": _ONE,
            "namespace/inner/__init__.py": "",
            "namespace/inner/inner_core.py": _ONE,
            "other/__init__.py": "",
            "other/other_core.py": _ONE,
        },
    )
    projection = CodeProjection(name="synthetic", files=("area/sub/area_deep.py", "namespace/inner/inner_core.py"))
    assert projection.declared_members(tmp_path) == ("area/sub/area_deep.py", "namespace/inner/inner_core.py")
    assert projection.members(tmp_path) == (
        "__init__.py",
        "area/__init__.py",
        "area/sub/area_deep.py",
        "namespace/inner/__init__.py",
        "namespace/inner/inner_core.py",
    )


@pytest.mark.parametrize("projection", [CodeProjection(name="folder", directories=("absent",)), CodeProjection(name="file", files=("absent.py",))])
def test_a_declaration_of_a_missing_path_is_refused(tmp_path: Path, projection: CodeProjection) -> None:
    """A renamed or removed module never leaves an identity silently."""
    with pytest.raises(ValueError, match="declares a missing"):
        projection.members(tmp_path)


def test_digest_ignores_comments_and_docstrings_and_follows_code_and_membership(tmp_path: Path) -> None:
    """Bind code semantics: presentation edits keep the digest; real code, membership or the dispatch of a member's package change it."""
    _write_tree(
        tmp_path,
        {
            "area/area_core.py": '"""Module doc."""\n\n\ndef compute(x):\n    """Doc."""\n    return x + 1  # comment\n',
            "area/area_extra.py": _ONE,
            "area/__init__.py": '"""Package doc."""\nfrom . import area_core as chosen\n',
        },
    )
    projection = CodeProjection(name="synthetic", files=("area/area_core.py",))
    baseline = projection.sha256(tmp_path)
    core = tmp_path / "area/area_core.py"
    core.write_text('"""Changed module doc."""\n# new comment\n\n\ndef compute(x):\n    """Changed doc."""\n    return x + 1\n', encoding="utf-8")
    assert projection.sha256(tmp_path) == baseline
    core.write_text('"""Module doc."""\n\n\ndef compute(x):\n    """Doc."""\n    return x + 2\n', encoding="utf-8")
    changed = projection.sha256(tmp_path)
    assert changed != baseline
    widened = CodeProjection(name="synthetic", files=("area/area_core.py", "area/area_extra.py"))
    assert widened.sha256(tmp_path) != changed
    (tmp_path / "area/__init__.py").write_text('"""Package doc."""\nfrom . import area_extra as chosen\n', encoding="utf-8")
    assert projection.sha256(tmp_path) != changed


def test_current_implementation_guard_accepts_the_running_digest_and_refuses_drift_or_missing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass a matching digest; refuse a changed or missing one, naming unit, projection and remedy."""
    _write_tree(tmp_path, {"core.py": _ONE})
    unrooted_sha256 = CodeProjection.sha256
    monkeypatch.setattr(CodeProjection, "sha256", lambda self, root=None: unrooted_sha256(self, tmp_path if root is None else root))
    projection = CodeProjection(name="synthetic", files=("core.py",))
    recorded = projection.sha256()
    guard = common.code_identity.require_current_implementation

    guard(projection, recorded, unit="Run x", remedy="start a new run")
    (tmp_path / "core.py").write_text("value = 2\n", encoding="utf-8")
    digests = rf"recorded {recorded[:12]}\b.*current {projection.sha256()[:12]}\b"
    with pytest.raises(ValueError, match=rf"^Run x\b.*synthetic implementation changed.*{digests}.*start a new run"):
        guard(projection, recorded, unit="Run x", remedy="start a new run")
    with pytest.raises(ValueError, match=r"^Run x\b.*synthetic .*missing or malformed.*start a new run"):
        guard(projection, None, unit="Run x", remedy="start a new run")


def test_composition_includes_the_included_members_in_members_and_digest(tmp_path: Path) -> None:
    """Resolve an including projection as its own files plus the included projection, hash included."""
    _write_tree(tmp_path, {"own.py": _ONE, "shared/shared.py": _ONE})
    shared = CodeProjection(name="shared", files=("shared/shared.py",))
    including = CodeProjection(name="including", files=("own.py",), includes=(shared,))
    assert including.members(tmp_path) == ("own.py", "shared/shared.py")
    before = including.sha256(tmp_path)
    (tmp_path / "shared/shared.py").write_text("value = 2\n", encoding="utf-8")
    assert including.sha256(tmp_path) != before


@pytest.mark.parametrize("task_id", sorted(learning.training.checkpoint.TRAINING_PROJECTIONS))
def test_a_model_change_invalidates_training_and_a_training_change_the_study_of_its_task(task_id: str) -> None:
    """The training projection includes the model projection of its task and the study projection the training one, never the other way round."""
    model = learning.training.checkpoint.MODEL_PROJECTIONS[task_id]
    training = learning.training.checkpoint.TRAINING_PROJECTIONS[task_id]
    study = optuna_runtime.HPO_PROJECTIONS[task_id]
    assert (training.includes, study.includes) == ((model,), (training,))
    assert set(model.members()) < set(training.members())
    tuning = {f"experiments/tuning/{name}.py" for name in ("__init__", "experiments_tuning_optuna", "experiments_tuning_search_space")}
    assert set(study.members()) - set(training.members()) == tuning


def test_owners_compute_identities_from_their_declared_projections() -> None:
    """Bind the digest functions to the declared projections."""
    checkpoint = learning.training.checkpoint
    for task_id, projection in checkpoint.TRAINING_PROJECTIONS.items():
        assert checkpoint.scientific_implementation_digest(task_id) == projection.sha256()
        assert checkpoint.model_implementation_digest(task_id) == checkpoint.MODEL_PROJECTIONS[task_id].sha256()
        assert optuna_runtime._hpo_implementation_sha256(task_id) == optuna_runtime.HPO_PROJECTIONS[task_id].sha256()
        assert artifact_contracts.analysis_producer(task_id) == {"analysis_sha256": artifact_contracts.ANALYSIS_PROJECTIONS[task_id].sha256()}
    for view, projection in datasets.packages.reproduction.DATASET_CONVERSION_PROJECTIONS.items():
        assert datasets.packages.reproduction.conversion_implementation_sha256(view) == projection.sha256()
    source = generation.contracts.source
    identity = source.source_producer_identity()
    assert identity["implementation_sha256"] == source.GENERATION_INPUT_PROJECTION.sha256()
    assert identity["source_implementation_sha256"] == source.GENERATION_SOURCE_PROJECTION.sha256()


def test_generation_source_identity_includes_input_code_but_input_identity_excludes_solver_code() -> None:
    """Keep solver edits out of input reuse while any input-producing edit moves the Source identity."""
    source = generation.contracts.source
    input_members = set(source.GENERATION_INPUT_PROJECTION.members())
    source_members = set(source.GENERATION_SOURCE_PROJECTION.members())
    assert input_members < source_members
    assert "generation/runtime/generation_runtime_comsol.py" in source_members - input_members


def test_time_axis_rules_bind_every_identity_that_reads_transient_times() -> None:
    """An edit of the shared time-axis rules moves Generation, transient conversion, model, training, study and analysis identities."""
    time_axis = "domain/domain_time_axis.py"
    source = generation.contracts.source
    projections = (
        source.GENERATION_INPUT_PROJECTION,
        source.GENERATION_SOURCE_PROJECTION,
        *(table["transient_drying"] for table in _PER_TASK_TABLES.values()),
    )
    assert [projection.name for projection in projections if time_axis not in projection.members()] == []


@pytest.mark.parametrize("task_id", sorted(artifact_contracts.ANALYSIS_PROJECTIONS))
def test_analysis_projection_includes_the_model_projections_it_predicts_with(task_id: str) -> None:
    """Refuse stale artifacts after edits of the prediction code they run; transient artifacts also run the steady model (condition C)."""
    models = learning.training.checkpoint.MODEL_PROJECTIONS
    expected = {"steady_flow": (models["steady_flow"],), "transient_drying": (models["transient_drying"], models["steady_flow"])}
    analysis = artifact_contracts.ANALYSIS_PROJECTIONS[task_id]
    assert analysis.includes == expected[task_id]
    for model in expected[task_id]:
        assert set(model.members()) < set(analysis.members())


@pytest.mark.parametrize(
    ("task_id", "relative_path", "changed"),
    [
        ("steady_flow", "learning/models/learning_models_factory.py", {"model", "training", "analysis"}),
        ("steady_flow", "datasets/runtime/dataset_runtime_training.py", {"model", "training", "analysis"}),
        ("steady_flow", "learning/losses/learning_losses_pino.py", {"training"}),
        ("steady_flow", "learning/metrics/learning_metrics.py", {"training", "analysis"}),
        ("steady_flow", "learning/transient/learning_transient_rollout.py", set()),
        ("steady_flow", "analysis/artifacts/analysis_artifact_service.py", {"analysis"}),
        ("steady_flow", "analysis/artifacts/analysis_artifact_generation.py", {"analysis"}),
        ("steady_flow", "analysis/artifacts/analysis_artifact_transient.py", set()),
        ("transient_drying", "learning/transient/learning_transient_rollout.py", {"model", "training", "analysis"}),
        ("transient_drying", "learning/losses/learning_losses_transient.py", {"training"}),
        ("transient_drying", "analysis/evaluation/evaluation_transient_metrics.py", {"analysis"}),
        ("transient_drying", "learning/transient/learning_transient_curriculum.py", {"training"}),
        ("transient_drying", "analysis/artifacts/analysis_artifact_generation.py", set()),
        ("transient_drying", "analysis/artifacts/analysis_artifact_transient.py", {"analysis"}),
        ("transient_drying", "domain/tasks/domain_task_steady_flow.py", {"analysis"}),
        ("transient_drying", "learning/inference/learning_inference.py", {"analysis"}),
        ("transient_drying", "learning/inference/learning_inference_airflow.py", {"analysis"}),
    ],
)
def test_analysis_projection_composes_with_model_and_training_identities(
    tmp_path: Path,
    task_id: str,
    relative_path: str,
    changed: set[str],
) -> None:
    """Prediction and fit code moves all three identities, a loss training only, a metric training and analysis, artifact code analysis only."""
    projections = {
        "model": learning.training.checkpoint.MODEL_PROJECTIONS[task_id],
        "training": learning.training.checkpoint.TRAINING_PROJECTIONS[task_id],
        "analysis": artifact_contracts.ANALYSIS_PROJECTIONS[task_id],
    }
    root = tmp_path / "src"
    _write_tree(root, dict.fromkeys({member for projection in projections.values() for member in projection.members(_SOURCE_ROOT)}, _ONE))
    _write_tree(root, {relative_path: _ONE})
    before = {name: projection.sha256(root) for name, projection in projections.items()}
    (root / relative_path).write_text("value = 2\n", encoding="utf-8")
    assert {name for name, projection in projections.items() if projection.sha256(root) != before[name]} == changed
