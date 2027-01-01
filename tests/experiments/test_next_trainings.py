"""Protect which training comes next, from the pilot to the comparison, on invented results.

Responsibilities:
  - Check the trainings of the two steps of the pilot, and a judgement of which one measure passes and the other fails
  - Walk the ladder of several studies to its end, with a drop, a hold, a network that the refit admits, the cap and studies where none holds
  - Follow the swap, which happens once, the values beyond a bound and the comparison to the end
  - Check that a study counts only with the search file it was run with
  - Check that a running, an interrupted and an unscored training is named and never planned as a new one

Design principles:
  - Every printed command is carried out as ``train`` would resolve it, so a run is found only if command, config file and registry agree
  - Errors and times are functions of the resolved config; the ranges, trials, seeds and terms an outcome hangs on are those of this module

This module does NOT:
  - Train or score a network
"""

from __future__ import annotations

import dataclasses
import math
import shlex
import shutil
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import yaml
from support import overview_runs

from src import common, datasets, experiments
from src.experiments.cli import cli_next_trainings
from src.experiments.config import experiments_config_loader as loader
from src.experiments.config import experiments_config_naming as naming
from src.experiments.tuning import experiments_tuning_space as spaces
from src.experiments.tuning import experiments_tuning_steps as steps
from src.experiments.tuning import experiments_tuning_study as studies

if TYPE_CHECKING:
    from collections.abc import Callable

_CONFIGS = Path(__file__).resolve().parents[2] / "configs/03_learning"
_FLOW, _DRYING = "steady_flow", "transient_drying"
_SEEDS = {"pilot": [12, 13], "choosing": [21, 22], "comparison": [31, 32]}
_FIRST, _SECOND = _SEEDS["choosing"]
_PILOT = {"lengths": [0.125, 0.25, 0.5, 1, 2], "lr_factors": [0.32, 3.2], "networks": 12, "faster": 8}
# The flow ranges of the invented studies, on whose bounds the values beyond a bound hang.
_RANGES = yaml.safe_load("""
part_1:
  common:
    lr: {low: 1.0e-4, high: 1.0e-2, log: true}
    update: {low: 1, high: 5, step: 1}
    grid_1: &weight {low: 0, high: 4, step: 1}
    grid_2: *weight
    grid_5: *weight
    grid_10: *weight
    momentum_on: &switch {values: [true, false]}
    momentum_weight: &factor {low: 0.01, high: 100.0, log: true}
    continuity_on: *switch
    continuity_weight: *factor
    boundary_on: *switch
    boundary_weight: *factor
  fno:
    width: {low: 16, high: 96, step: 8}
    modes: {low: 6, high: 128, step: 1, log: true}
    layers: {low: 2, high: 6, step: 1}
  uno:
    width: {low: 16, high: 64, step: 8}
    modes: {low: 6, high: 96, step: 1, log: true}
    halvings: {low: 1, high: 2, step: 1, edge: fixed}
    middle_layers: {low: 1, high: 3, step: 1, edge: fixed_low}
    end_layers: {values: [false, true]}
part_2:
  common:
    scheduler: {values: [cosine, reduce_on_plateau]}
    weight_decay: {low: 1.0e-6, high: 1.0e-2, log: true}
    weight_average: {values: [null, 0.99, 0.999]}
    channel_mlp_expansion: {low: 0.25, high: 2.0, log: true}
    physics_warmup: {low: 0.0, high: 0.5, edge: fixed_low}
    flow_reference: {values: [pressure, permeability]}
  fno: {}
  uno:
    mode_ratio: {low: 0.25, high: 0.7}
""")
_LIMIT = 0.1
_SHORT = 2.0  # a short training of the invented networks has this many times the error of a whole one
_LOSS = 1.2  # and with physics loss this many times more
Truth = tuple[float, float]  # error after a whole training and seconds on the full grid


def _noise(config: dict[str, Any]) -> Truth:
    """Return an error and a time that depend on the network alone, the errors of all networks within some 10 %."""
    size = config["model"]["params"]["hidden_channels"] + 7 * len(config["data"]["coarse_shares"] or {}) + 1000 * config["optimizer"]["lr"]
    return _LIMIT * math.exp(0.1 * math.sin(size)), 0.01 * size


class _Lab:
    """A project and a storage root of invented results; ``truth`` gives every network its error and time."""

    def __init__(self, root: Path, task: str, truth: Callable[[dict[str, Any]], Truth] = _noise) -> None:
        """Take the roots; the environment must name them."""
        self.root, self.task, self.truth = root, task, truth
        self.tree = root / "repo/configs/03_learning" / task
        self.datasets = ["--train-dataset", "data", *(["--drying-dataset", "dry"] if task == _FLOW else [])]
        self.trained: list[tuple[str, int, bool]] = []  # model label, seed and whether it was short

    def step(self, step: str, *options: str) -> str:
        """Return what the command prints for a step."""
        capture = pytest.MonkeyPatch()
        printed: list[str] = []
        with capture.context() as context:
            context.setattr("builtins.print", lambda *texts, **_options: printed.append(" ".join(map(str, texts))))
            assert cli_next_trainings.main([str(self.tree / "search.yaml"), step, *self.datasets, *options]) == 0, printed
        return "\n".join(printed)

    def commands(self, step: str, *options: str) -> list[str]:
        """Return the training commands a step prints."""
        return [line for line in self.step(step, *options).splitlines() if line.startswith("./scripts/slurm_ml.sh train")]

    def resolve(self, command: str) -> tuple[dict[str, Any], bool]:
        """Return the config a command trains, resolved as ``train`` does, and whether it is a short training."""
        _script, _train, path, _length, length, _seed, seed = shlex.split(command)
        authored = loader.load_authored_config(self.root / "repo" / path)
        config = loader.apply_training_overrides(authored, length=int(length), seed=int(seed))
        return loader.resolve_config(config, source=naming.config_source_from_path(self.root / "repo" / path)), int(length) < authored["training"][
            "length"
        ]

    def predictions(self, config: dict[str, Any], *, short: bool) -> list[dict[str, Any]]:
        """Return the invented predictions on every grid; a coarser one is faster and a little worse."""
        error, seconds = self.truth(config)
        error *= (_SHORT * (_LOSS if config["loss"]["physics"]["enabled"] else 1.0)) if short else 1.0
        space = spaces.load_search_space(self.task)
        return [
            {"stride": stride, "step_h": step, "final_q95": error * (1 + stride / 1000), "seconds": seconds * (1 - stride / 100)}
            for stride in spaces.fitting_grids(space, config["model"])
            for step in config["data"].get("time_steps_h", [None])
        ]

    def train(
        self, command: str, *, status: str = "completed", scored: bool = True, gpu: str = overview_runs.ADA, checkpoint: bool = False
    ) -> dict[str, Any]:
        """Carry out a command: write its run with this status, bind it and score it, with an unreadable score on the other half of the validation."""
        config, short = self.resolve(command)
        run_dir = overview_runs.write_run(self.root / "storage/03_experiments", config, status=status)
        experiments.registry.ensure_bound(config, run_dir)
        self.trained.append((config["run"]["layout"]["model_label"], config["run"]["seed"], short))
        for own in self.predictions(config, short=short) if status == "completed" and scored else ():
            stride = None if own["stride"] == config["data"]["spatial_stride"] else own["stride"]
            named: dict[str, Any] = {"step_h": own["step_h"], "stride": stride, "dataset": self.datasets[-1], "gpu": gpu}
            factor = own["final_q95"] / overview_runs.score_error(config, step_h=own["step_h"])
            pace = own["seconds"] / overview_runs.score_seconds(config, step_h=own["step_h"], stride=stride)
            path = overview_runs.write_score(run_dir, config, factor=factor, pace=pace, **named)
            path.with_name(f"{self.datasets[-1]}__confirmation.json").write_text("not to be opened", encoding="utf-8")
        if checkpoint:
            common.paths.resolve_last_checkpoint_file(run_dir).touch()
        return config

    def finish(self, step: str) -> list[dict[str, Any]]:
        """Carry out a step until it needs no training more and return the trained configs."""
        done = []
        while commands := self.commands(step):
            done += [self.train(command) for command in commands]
        return done

    def write_study(self, family: str, trials: list[dict[str, Any]], *, physics: bool = False, second: tuple[dict[str, Any], ...] = ()) -> None:
        """Run both parts of a study: the given draws get the predictions of a short training of their network, every further one diverges."""

        def train(_study: Any, config: dict[str, Any], _card: Any, context: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
            if context["trial_number"] >= len(draws):
                return "diverged", []
            return "scored", [{**own, "mean_error": own["final_q95"] / 2, "two_core_seconds": 1.0} for own in self.predictions(config, short=True)]

        options: dict[str, Any] = {"family": family, "physics": physics, "train_dataset": "data", "drying_dataset": "dry"}
        for part, draws in ((1, trials), (2, second)):
            study = studies.load_study(self.tree / "search.yaml", part=cast("Any", part), **options)
            study.folder.mkdir(parents=True)
            stored = studies._open_study(study, studies.study_identity(study))
            for place, draw in enumerate(draws):
                stored.enqueue_trial(draw, user_attrs={"start": place})
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(studies, "_train_and_score", train)
                studies.run_study(study, device="cpu")

    def draw(self, family: str, *, physics: bool = False, **changes: Any) -> dict[str, Any]:
        """Return drawn values of part 1 that lie on no bound."""
        space = spaces.load_search_space(self.task)
        inside = {
            "modes": 10,
            "layers": 4,
            "halvings": 1,
            "middle_layers": 2,
            "end_layers": True,
            "lr": 1e-3,
            "update": 3,
            "grid_1": 1,
            "grid_2": 1,
            "grid_5": 0,
            "grid_10": 0,
        }
        values = spaces.start_draws(space, family)[0] | inside | changes
        names = spaces.asked_ranges(space, family, physics=physics, part=1)
        weights = {name: 1.0 for name in names if name.endswith("_weight")} | {name: True for name in names if name.endswith("_on")}
        return {name: (weights | changes).get(name, values[name]) for name in names}


def _edit(tree: Path, **blocks: dict[str, Any]) -> None:
    """Give some blocks of a search file other values."""
    raw = yaml.safe_load((tree / "search.yaml").read_text(encoding="utf-8"))
    for name, values in blocks.items():
        raw[name] |= values
    (tree / "search.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def _write_project(root: Path, task: str, **blocks: dict[str, Any]) -> Path:
    """Write the maintained configs of a task as a project of its own, with other values in some blocks of its search file."""
    tree = root / "repo/configs/03_learning" / task
    shutil.copytree(_CONFIGS / task, tree, ignore=shutil.ignore_patterns("experiments"))
    _edit(tree, **blocks)
    return root


@pytest.fixture(scope="module")
def pilot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a flow project with a finished pilot once, whose search file states the terms of the invented networks."""
    terms = dict.fromkeys(("per_log_seconds", "rollout", "fno", "uno"), 0.0) | {"measure": "final_q95"}
    terms |= {"limit_points": _LIMIT, "constant": math.log(_SHORT), "physics": math.log(_LOSS)}
    small: dict[str, dict[str, Any]] = {"pilot": {"lengths": [0.125, 1], "lr_factors": [2.0], "networks": 4, "faster": 2}}
    small |= {"trials": {"length_share": 0.125, "part_1": 4, "start_share": 0.25, "part_2": 1, "part_2_networks": 1}}
    small |= {"ladder": {"networks": 3, "drop_above": 1.1}, "seeds": _SEEDS, "plateau": {"factor": 0.5, "patience": 0}}
    root = _write_project(tmp_path_factory.mktemp("pilot"), _FLOW, judgement=terms, **small, **_RANGES)
    lab = _Lab(root, _FLOW)
    with pytest.MonkeyPatch.context() as patch:
        _enter(root, patch)
        for step in ("reference", "drawn"):
            for command in lab.commands(step):
                lab.train(command)
            assert lab.commands(step) == []
    return root


def _enter(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make the project and the storage below ``root`` those of the test; a Dataset is its name, and the code of the scores, slow to hash, none."""
    monkeypatch.setenv("PROJECT_ROOT", str(root / "repo"))
    monkeypatch.setenv("STORAGE_ROOT", str(root / "storage"))
    monkeypatch.setattr(datasets.packages.manifest, "load_package_manifest", lambda _kind, name, **_options: {"dataset_digest": name})
    monkeypatch.setattr(studies.score_runs, "code_identity", dict)
    return root


@pytest.fixture
def copied(pilot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a copy of the finished pilot that a test may go on with."""
    shutil.copytree(pilot, tmp_path / "copy")
    return _enter(tmp_path / "copy", monkeypatch)


def test_the_pilot_trains_the_maintained_networks_and_spread_groups_of_drawn_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finds a missing or doubled training, physics loss tied to rollout, a shape left out, and a short length that changes the full training."""
    lab = _Lab(_enter(_write_project(tmp_path, _DRYING, pilot=_PILOT, trials={"length_share": 0.125}), monkeypatch), _DRYING)
    space = spaces.load_search_space(_DRYING)

    reference = [lab.resolve(command)[0] for command in lab.commands("reference")]
    for family, network in space.networks.items():
        own = [config for config in reference if config["model"]["kind"] == family]
        runs = Counter((config["training"]["length"] / space.reference_length, config["run"]["seed"]) for config in own)
        rates = {round(config["optimizer"]["lr"] / network["optimizer"]["lr"], 6) for config in own}
        seeds, lengths = space.seeds["pilot"], space.pilot["lengths"]
        assert set(runs) == {(length, seeds[0]) for length in lengths} | {(length, seed) for length in (min(lengths), 1) for seed in seeds}
        assert runs.total() == len(runs) + len(space.pilot["lr_factors"])
        assert sorted(rates) == pytest.approx(sorted([1.0, *space.pilot["lr_factors"]]))
        assert all(config["data"]["spatial_stride"] == 2 and config["data"]["time_steps_h"] == [4.0] for config in own)
        assert not any(config["loss"]["physics"]["enabled"] or config["training"]["normal_share"] < 1 for config in own)

    drawn = [lab.resolve(command) for command in lab.commands("drawn")]
    for family in space.networks:
        full = [config for config, short in drawn if config["model"]["kind"] == family and not short]
        assert len(full) == sum(config["model"]["kind"] == family for config, short in drawn if short) == space.pilot["networks"]
        sides = Counter((config["loss"]["physics"]["enabled"], config["training"]["normal_share"] < 1) for config in full)
        assert set(sides.values()) == {space.pilot["networks"] / 4}
        if family in {"uno", "urno"}:
            names, ranges = ("halvings", "middle_layers", "end_layers"), space.ranges(family)
            shapes = math.prod(len(ranges[name].every()) for name in names)
            assert len({tuple(config["model"]["params"][name] for name in names) for config in full}) == min(shapes, len(full))
    assert [lab.resolve(command) for command in lab.commands("drawn", "--length-share", "1/4") if not lab.resolve(command)[1]] == [
        own for own in drawn if not own[1]
    ]


def test_the_judgement_checks_every_network_by_a_fit_without_it(copied: Path) -> None:
    """The 95 % error of the invented short trainings foretells the full one exactly; their mean error scatters more than the full errors do."""
    text = _Lab(copied, _FLOW).step("judgement")

    assert "Check by final_q95: passed" in text
    assert "Check by mean_error: NOT passed" in text
    block = yaml.safe_load(text[text.index("judgement:\n") :])["judgement"]
    assert block["measure"] == "final_q95"
    for family in ("fno", "uno"):
        assert block["constant"] + block[family] == pytest.approx(math.log(_SHORT), abs=0.01)
    assert block["physics"] == pytest.approx(math.log(_LOSS), abs=0.01)


def test_the_judgement_waits_for_the_whole_pilot(copied: Path) -> None:
    """A run that is missing is named with the step that makes it, and nothing is fitted on the rest."""
    shutil.rmtree(next((copied / "storage/03_experiments").glob("*/*/drawn/*")))
    for step in ("judgement", "ladder"):
        text = _Lab(copied, _FLOW).step(step)
        assert "cli_next_trainings configs/03_learning/steady_flow/search.yaml drawn --train-dataset data --drying-dataset dry" in text
        assert "judgement:\n" not in text


def _by_width(table: dict[tuple[str, int], tuple[tuple[float, ...], float]]) -> Callable[[dict[str, Any]], Truth]:
    """Return the truth of networks by family and width: the error of each choosing seed, of which a trial takes the first, and the seconds."""

    def truth(config: dict[str, Any]) -> Truth:
        errors, seconds = table[naming.model_family(config), config["model"]["params"]["hidden_channels"]]
        return errors[-1 if config["run"]["seed"] == _SECOND else 0], seconds

    return truth


@pytest.mark.parametrize("together", [True, False], ids=["all-at-once", "one-by-one"])
def test_the_ladder_trains_the_fastest_first_until_none_is_faster(copied: Path, together: bool) -> None:
    """Whatever order the jobs of the studies end in, each study trains the same networks and names the same winner."""
    # Error expected after the short training, then those of the two seeds. uno 16 drops, 24 holds and lets the refit admit 32, whose first seed
    # alone holds on a slower grid than that of 24 and which wins by the mean of both; 40 is slower. No pi-uno holds, two of them by the mean of
    # their seeds alone, and the cap leaves the fourth out. No fno and no pi-fno is expected within the limit; the fno and the second seed of the
    # pi-fno diverge.
    table = {
        ("uno", 16): ((0.090, 0.112), 1.0),
        ("uno", 24): ((0.080, 0.034, 0.045), 2.0),
        ("uno", 32): ((0.1005, 0.0985, 0.085), 1.9),
        ("uno", 40): ((0.050, 0.050), 5.0),
        ("pi-uno", 16): ((0.090, 0.099, 0.105), 1.0),
        ("pi-uno", 24): ((0.093, 0.112), 2.0),
        ("pi-uno", 32): ((0.093, 0.104, 0.106), 3.0),
        ("pi-uno", 40): ((0.093, 0.050), 4.0),
        ("fno", 16): ((0.300, 0.300), 1.0),
        ("fno", 24): ((0.200, 0.200), 2.0),
        ("pi-fno", 16): ((0.300, 0.105), 1.0),
    }
    lab = _Lab(copied, _FLOW, _by_width({key: ((own[0],), seconds) for key, (own, seconds) in table.items()}))
    text = lab.step("ladder")
    assert "optuna configs/03_learning/steady_flow/search.yaml --architecture fno --physics --part 1 --train-dataset data" in text
    assert "--part 2" not in text
    for name in ("uno", "pi-uno", "fno", "pi-fno"):
        family, physics = name.removeprefix("pi-"), name.startswith("pi-")
        lab.write_study(family, [lab.draw(family, physics=physics, width=width) for own, width in table if own == name], physics=physics)
    lab.truth = _by_width({key: (own[1:], seconds) for key, (own, seconds) in table.items()})

    while commands := lab.commands("ladder"):
        families = [naming.model_family(lab.resolve(command)[0]) for command in commands]
        assert len(set(families)) == len(families)
        for command in commands if together else commands[-1:]:
            diverges = "/fno_" in command or ("/pi-fno_" in command and command.endswith(f" {_SECOND}"))
            lab.train(command, status="unsuccessful" if diverges else "completed")

    text = lab.step("ladder")
    trained = Counter((label.split("_")[0], int(label.split("_h")[1].split("_")[0]), seed) for label, seed, _short in lab.trained)
    assert trained == Counter(
        [
            *(("uno", width, _FIRST) for width in (16, 24, 32)),
            *(("uno", width, _SECOND) for width in (24, 32)),
            *(("pi-uno", width, _FIRST) for width in (16, 24, 32)),
            *(("pi-uno", width, _SECOND) for width in (16, 32)),
            ("fno", 24, _FIRST),
            *(("pi-fno", 16, seed) for seed in (_FIRST, _SECOND)),
        ]
    ), text
    winners = [line.split()[:5] for line in text.splitlines() if "winner" in line or "does not hold the limit" in line]
    for name, trial in (("uno", "2"), ("pi-uno", "0"), ("pi-fno", "0")):
        assert [name, "part", "1,", "trial", trial] in winners, text
    assert [line for line in text.splitlines() if "finite" in line] == ["fno: No network has a finite error, so none goes on."]
    shutil.rmtree(next((copied / "storage/03_experiments").glob("*/*/optuna/fno_physics_part-2_*")))
    assert "--architecture fno --physics --part 2 " in lab.step("ladder")


def test_a_winner_is_swapped_tried_beyond_its_bounds_and_compared(copied: Path) -> None:
    """The network beyond the coarsest grid joins the ladder and wins; one value lies beyond a number, none beyond the coarsest stored grid."""

    def truth(config: dict[str, Any]) -> Truth:
        physics, width = config["loss"]["physics"]["enabled"], config["model"]["params"]["hidden_channels"]
        coarsest = "stride_25" in (config["data"]["coarse_shares"] or {})
        if width == 80 or (physics and coarsest):
            return 0.2, 0.5
        return 0.08, 3.0 if width == 40 else 0.9 if coarsest else 0.95 if physics else 1.0

    lab = _Lab(copied, _FLOW, truth)
    first = lab.draw("uno", width=64, grid_10=2)
    later = {"network": 0, "scheduler": "cosine", "weight_decay": 1e-4, "weight_average": None, "channel_mlp_expansion": 0.7}
    later |= {"flow_reference": "pressure", "mode_ratio": 0.5}
    lab.write_study("uno", [first], second=(later,))
    lab.write_study("uno", [lab.draw("uno", physics=True, width=40, momentum_weight=3.0)], physics=True)

    ladder = lab.finish("ladder")
    assert "uno: The step swap comes first" in lab.step("edge")
    swapped = lab.finish("swap")
    space = spaces.load_search_space(_FLOW)
    assert [config["run"]["seed"] for config in swapped] == [_FIRST, _SECOND]
    assert {config["model"]["params"]["hidden_channels"] for config in swapped} == {64}
    assert swapped[0]["loss"]["physics"]["momentum_weight"]["target"] == 3.0 * space.physics["momentum_weight"]["target"]
    assert [line.count(" of ") for line in lab.step("swap").splitlines() if " finished " in line] == [1, 1]  # the faster winner now, not swapped back

    beyond = lab.finish("edge")
    sizes = Counter((naming.model_family(config), config["model"]["params"]["hidden_channels"]) for config in beyond)
    assert sizes == {("uno", 80): 1, ("uno", 64): 1, ("pi-uno", 80): 1, ("pi-uno", 64): 1}, lab.step("edge")
    assert {config["data"]["coarse_shares"]["stride_25"] for config in beyond if config["model"]["params"]["hidden_channels"] == 64} == {1 / 3}

    assert "uno: The step ladder comes first" in lab.step("compare")
    joined = lab.finish("ladder")
    assert [("stride_25" in config["data"]["coarse_shares"], config["run"]["seed"]) for config in joined] == [(True, _FIRST), (True, _SECOND)]
    assert len(lab.finish("swap")) == 1  # it trains on the other side too and is dropped there
    assert "grid_10: no value lies beyond its bound" in lab.step("edge")
    lab.finish("edge")
    compared = lab.finish("compare")
    winners = Counter((naming.model_family(config), "stride_25" in config["data"]["coarse_shares"]) for config in compared)
    assert winners == {("uno", True): len(space.seeds["comparison"]), ("pi-uno", False): len(space.seeds["comparison"])}
    assert {config["run"]["seed"] for config in compared} == set(space.seeds["comparison"])
    assert len(ladder) == 4


def test_a_network_is_swapped_once_whoever_wins_on_the_other_side_later(copied: Path) -> None:
    """
    Finds no swap where one winner alone holds the limit, and a begun swap that is left or done again with other values of the physics loss.

    The values come from a winner that misses the limit, and a winner that holds it comes after the swap has begun.
    """
    # Error expected after the short training, then those of the two seeds. pi-uno 40 misses the limit, so 48 trains with the second network.
    table = {("uno", 64): ((0.05, 0.05), 1.0), ("pi-uno", 64): ((0.05, 0.09, 0.2), 1.0)}
    table |= {("pi-uno", 40): ((0.05, 0.105), 2.0), ("pi-uno", 48): ((0.05, 0.05), 2.1)}
    lab = _Lab(copied, _FLOW, _by_width({key: (own[:1], seconds) for key, (own, seconds) in table.items()}))
    lab.write_study("uno", [lab.draw("uno", width=64)])
    lab.write_study("uno", [lab.draw("uno", physics=True, width=width, momentum_weight=width / 40) for width in (40, 48)], physics=True)
    lab.truth = _by_width({key: (own[1:], seconds) for key, (own, seconds) in table.items()})

    _edit(lab.tree, ladder={"networks": 1})
    assert len(lab.finish("ladder")) == 4
    (begun,) = [lab.train(command) for command in lab.commands("swap")]
    _edit(lab.tree, ladder={"networks": 2})
    assert len(lab.finish("ladder")) == 2
    (ended,) = lab.finish("swap")
    assert (ended["loss"], begun["run"]["seed"], ended["run"]["seed"]) == (begun["loss"], _FIRST, _SECOND)


@pytest.mark.parametrize("hours", [4, 8])
def test_a_network_whose_physics_loss_would_never_count_is_not_swapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hours: int) -> None:
    """Finds a network of the 8 h step alone that comes back as one with physics loss, although both are the same training."""
    lab = _Lab(_enter(_write_project(tmp_path, _DRYING), monkeypatch), _DRYING)
    study = studies.load_study(lab.tree / "search.yaml", family="fno", physics=False, train_dataset="data", drying_dataset=None, part=1)
    physics = {**study.space.physics, "start_h": {"dt_1": 3, "dt_2": 4, "dt_4": 12, "dt_8": None}}
    study = dataclasses.replace(study, space=dataclasses.replace(study.space, physics=physics))
    own_steps = {f"step_{step}": int(step == hours) for step in (1, 2, 4, 8)}
    draws = {physics: lab.draw("fno", physics=physics, width=48 if physics else 64, **own_steps) for physics in (False, True)}
    won = {physics: steps.Network("trial 1", "fno", physics, drawn) for physics, drawn in draws.items()}
    track = steps._Track(study)
    monkeypatch.setattr(track, "_trials", lambda _family, *, physics: ([won[physics]], None))
    monkeypatch.setattr(track, "_edges", lambda _network: [])
    ended = steps.Training(won[False], 1.0, _FIRST, {}, {}, state=steps.FINISHED)
    monkeypatch.setattr(track, "_full", lambda network: steps._Full([ended], {"seconds": 1.0}, holds=not network.physics, due=False))
    outcomes = {physics: steps._Outcome(network, holds=not physics, due=False, trainings=[]) for physics, network in won.items()}
    monkeypatch.setattr(track, "_outcomes", lambda _family: outcomes)

    trainings, notes = track.swap("fno")

    assert [network.origin for network in track._pool("fno")[True].values()] == ([None, won[False]] if hours == 4 else [None])
    assert len(trainings) == (1 if hours == 4 else 0)
    assert ["the physics loss never counts" in note for note in notes] == ([] if hours == 4 else [True])


def test_a_training_beyond_a_bound_ends_whoever_wins_by_then(copied: Path) -> None:
    """
    Finds a running training that no step names any more, because another network won meanwhile.

    The other study has no network with a finite error, so nothing is swapped and the edge step is open at once.
    """

    def truth(config: dict[str, Any]) -> Truth:
        coarsest = "stride_25" in (config["data"]["coarse_shares"] or {})
        return 0.2 if config["loss"]["physics"]["enabled"] else 0.08, 0.9 if coarsest else 1.0

    lab = _Lab(copied, _FLOW, truth)
    lab.write_study("uno", [lab.draw("uno", width=64, grid_10=2)])
    lab.write_study("uno", [lab.draw("uno", physics=True, width=40)], physics=True)
    for command in lab.commands("ladder"):
        lab.train(command, status="unsuccessful" if "/pi-uno_" in command else "completed")
    lab.finish("ladder")
    assert "uno: No swap, because the other study has no network with a finite error." in lab.step("swap")
    for command in lab.commands("edge"):
        lab.train(command, status="running" if lab.resolve(command)[0]["model"]["params"]["hidden_channels"] == 80 else "completed")
    assert len(lab.finish("ladder")) == 2
    assert sum("width 80" in line and " running " in line for line in lab.step("edge").splitlines()) == 1


def test_a_study_of_another_search_file_is_refused_by_what_differs(copied: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Finds trials whose full training would take a setting their study never had; the study started anew has a label."""
    lab = _Lab(copied, _FLOW)
    lab.write_study("fno", [lab.draw("fno")])
    assert "--architecture fno --part" not in lab.step("ladder")
    _edit(lab.tree, plateau={"patience": 1})
    assert cli_next_trainings.main([str(lab.tree / "search.yaml"), "ladder", *lab.datasets]) == 1
    assert "another plateau" in capsys.readouterr().err
    assert "--architecture fno --part 1 --train-dataset data --drying-dataset dry --revision anew" in lab.step("ladder", "--revision", "anew")


def test_what_exists_is_named_and_never_planned_as_new(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A training is started once and continued where it lies, also after its job was killed; a finished one is scored; no call changes a file."""
    lab = _Lab(_enter(_write_project(tmp_path, _FLOW, pilot=_PILOT, seeds=_SEEDS), monkeypatch), _FLOW)
    assert lab.commands("reference", "--dry-run")
    assert not (lab.tree / "experiments").exists()
    commands = lab.commands("reference")
    # The network of the last command has one training alone; it began from a config of another family that is gone.
    other = commands[-1].replace("/reference/", "/other/")
    own, moved = (lab.root / "repo" / shlex.split(command)[2] for command in (commands[-1], other))
    moved.parent.mkdir()
    own.rename(moved)
    left = [lab.train(other, status="interrupted", checkpoint=True), lab.train(commands[0], status="running", checkpoint=True)]
    moved.unlink()
    files = {path: path.read_bytes() for path in (lab.tree / "experiments").rglob("*") if path.is_file()}
    assert all(content.startswith(b"# Role: ") for content in files.values())
    lab.train(commands[1], status="interrupted")
    lab.train(commands[2], scored=False)
    lab.train(commands[3], gpu="Tesla V100S-PCIE-32GB")
    lab.train(commands[4])
    lab.train(commands[5], status="running")

    text = lab.step("reference")

    resumed = [f"./scripts/slurm_ml.sh train --resume {common.paths.resolve_config_run_dir(config)}" for config in left]
    parts = text.split("If the job of a running training was killed")
    printed = [[line for line in part.splitlines() if line.startswith("./scripts/slurm_ml.sh train")] for part in parts]
    assert printed == [[commands[1], *commands[6:-1], resumed[0]], [resumed[1], commands[5]]]
    rows = [line for line in text.splitlines() if "reference" in line and not line.startswith("./")]
    states = Counter(state for state in ("running", "interrupted", "not scored", "finished") for row in rows if f" {state} " in row)
    assert states == {"running": 2, "interrupted": 2, "not scored": 2, "finished": 1}
    scores = [shlex.split(line) for line in text.splitlines() if line.startswith("./scripts/slurm_ml.sh score")]
    assert {(words[-5], words[-3], words[-1]) for words in scores} == {("validation", str(own), "dry") for own in (1, 2)}
    assert all(len(words) == 10 for words in scores)  # both runs in one call
    assert "move its three files away" in text
    assert "__confirmation" not in text
    assert {path: path.read_bytes() for path in (lab.tree / "experiments").rglob("*") if path.is_file()} == files

    path = next(iter(files))
    path.write_text(path.read_text(encoding="utf-8").replace("lr: ", "lr: 1"), encoding="utf-8")
    refused = [str(lab.tree / "search.yaml"), "reference", *lab.datasets]
    assert cli_next_trainings.main(refused) == 1
