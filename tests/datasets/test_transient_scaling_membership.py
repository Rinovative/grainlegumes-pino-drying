"""Protect the Train-only fits of transient training through the public training-loader boundary.

Responsibilities:
  - Fit the scaler through ``create_transient_training_loaders`` on the compact published transient package
  - Compare the fitted case-equal state, equilibrium-water and scalar moments and the case count with Train-only values
    recomputed from the published PT shards
  - Require an identity-bound scaler cache hit to restore the identical fitted evidence for another model-step list
    and sampling, since scaling is step-independent
  - Fit a ``train_subset`` run on its Train prefix only and record the subset in the split
  - Fit the increment deviation of A0's start-state noise on the Train cases only

Design principles:
  - Each held-out case moves every checked group's mean away from the Train-only value, so fitting any group on another
    membership is visible
  - Expected statistics use the documented case-equal definition, transforms and isotherm on test-read tensors and never
    call scaler code

This module does NOT:
  - Train models, judge physical accuracy, or cover scaler cache identity drift and restored-scaler handoff
"""

from __future__ import annotations

import copy
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pytest
import torch
from support.scaling import tensorizer_spec

from src import datasets
from src.learning.transient.learning_transient_start_noise import fit_increment_std

if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.datasets.preprocessing.dataset_preprocessing_normalization import TrainScaling

_TOLERANCE = 1.0e-5
_ONE_STEP = datasets.contracts.transient.TransientSamplingSpec(mode="one_step_transition")
_CHAINS = datasets.contracts.transient.TransientSamplingSpec(mode="trajectory")
_BASE_INPUTS: Mapping[str, Any] = MappingProxyType({})


_CaseValues = dict[str, dict[str, torch.Tensor]]


def _group_values(case: dict[str, Any]) -> _CaseValues:
    """Return one stored case's float64 values per checked group and candidate channel, isotherm, rates and transforms written out."""
    order = case["field_order"]
    states = dict(zip(order["dynamic"], case["states"].to(torch.float64).transpose(0, 1).flatten(2), strict=True))
    T, phi = states["T"], states["phi"]
    density = case["static"][order["static"].index("rho_bu_dry")].to(torch.float64).flatten()
    stored = dict(zip(order["scalars"], case["scalars"].to(torch.float64), strict=True))
    power = (phi / (1.0 - phi)) ** stored["C_osw"]
    water = 0.01 * density * (stored["A_osw"] + stored["B_osw"] * (T - 273.15)) * power
    equilibrium = {
        "w_eq": water,
        "dw_eq_dT": 0.01 * density * stored["B_osw"] * power,
        "dw_eq_dphi": (water * stored["C_osw"] / (phi * (1.0 - phi))).log(),
        "equilibrium_distance": states["w_surf"] - water,
    }
    scalar = {name: value.logit() if name == "f_surf" else value.log() for name, value in stored.items() if not name.endswith("_osw")}
    scalar["surface_evaporation_rate"] = (stored["f_surf"] * stored["r_surf_0"]).log()
    scalar["internal_exchange_rate"] = ((1.0 - stored["f_surf"]) * stored["r_int_surf"] * stored["r_surf_0"]).log()
    return {"state": states, "equilibrium": equilibrium, "scalar": scalar}


def _published_values(package: dict[str, Any]) -> dict[str, _CaseValues]:
    """Read every case's values of the checked groups from the published PT shards."""
    shards = datasets.packages.transient_shards
    root, dataset_id = package["root"], package["train_dataset"]
    receipt = shards.load_transient_shard_receipt(dataset_id, storage_root=root, validation_depth="evidence")
    values: dict[str, _CaseValues] = {}
    for shard_index in range(receipt["shard_count"]):
        payload = shards.load_transient_shard_payload(dataset_id, shard_index, storage_root=root, receipt=receipt)
        for case in payload["cases"]:
            values[str(case["case_record"]["package_case_id"])] = _group_values(case)
    return values


def _channel_moments(blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the per-channel mean and population std in which every case weighs one and its values weigh equally."""
    mean = torch.stack([block.mean(dim=1) for block in blocks]).mean(dim=0)
    variance = torch.stack([(block - mean[:, None]).square().mean(dim=1) for block in blocks]).mean(dim=0)
    return mean, variance.sqrt()


def _assert_fitted_on(artifact: TrainScaling, members: list[_CaseValues], others: list[_CaseValues]) -> None:
    """Require the statistics of every checked group to be those of ``members``, which any one case of ``others`` would move visibly."""

    def block(values: _CaseValues, group: str) -> torch.Tensor:
        return torch.stack([values[group][name].flatten() for name in artifact.group(group).names])

    for group in members[0]:
        mean, std = _channel_moments([block(member, group) for member in members])
        for other in others:
            moved, _ = _channel_moments([block(case, group) for case in (*members, other)])
            assert bool(((moved - mean).abs() > 10 * _TOLERANCE * mean.abs()).any()), f"fixture premise: each other case moves the {group} mean"
        torch.testing.assert_close(artifact.group(group).mean.to(torch.float64), mean, rtol=_TOLERANCE, atol=0.0)
        torch.testing.assert_close(artifact.group(group).std.to(torch.float64), std, rtol=_TOLERANCE, atol=0.0)


def _create(
    package: dict[str, Any],
    sampling: Any,
    *,
    train_subset: int | None = None,
    time_steps_h: tuple[float, ...] = (1.0,),
    inputs: Mapping[str, Any] = _BASE_INPUTS,
    **extra: Any,
) -> Any:
    """Create the public transient training loaders on the compact hourly package at the given model steps and input switches."""
    return datasets.runtime.transient_training.create_transient_training_loaders(
        train_dataset_id=package["train_dataset"],
        material_ood_dataset_ids=[],
        train_subset=train_subset,
        tensorizer=tensorizer_spec(**inputs),
        train_sampling=sampling,
        loader_settings=datasets.runtime.factory.LoaderSettings(batch_size=1, num_workers=0),
        units_per_update=2,
        memory_batch=1,
        model_sha256="a" * 64,
        storage_root=str(package["root"]),
        time_steps_h=time_steps_h,
        **extra,
    )


def _close(loaders: Any) -> None:
    """Close every loader Dataset the training loaders own."""
    for loader in (loaders.train, loaders.evaluation):
        loader.dataset.close()


def _fit(package: dict[str, Any], sampling: Any, **options: Any) -> tuple[TrainScaling, dict[str, Any], list[str]]:
    """Create the public loaders once and return the fitted scaler, split evidence and scaler cache outcomes."""
    cache_outcomes: list[str] = []

    def record(event: str, values: Any) -> None:
        if event == "scaler_cache":
            cache_outcomes.append(str(values["state"]))

    loaders = _create(package, sampling, startup_callback=record, **options)
    try:
        return loaders.scaling, loaders.split, cache_outcomes
    finally:
        _close(loaders)


def test_scaler_statistics_come_from_train_cases_only(transient_package: dict[str, Any]) -> None:
    """Fit case-equal moments on Train cases only, and restore them identically from the cache at other steps.

    Each held-out case alone moves the mean of the state, the equilibrium-water and the scalar group beyond tolerance, so a
    fit that admits validation or ID-test evidence into any one of them is visible. A run of whole chains at 1 h and 2 h
    has the same scaling identity, so it hits the cache of the 1 h one-step run.
    """
    sampling = _ONE_STEP
    partition = transient_package["case_partition"]
    by_case = _published_values(transient_package)
    train = [by_case[case_id] for case_id in partition["train"]]
    held_out = [by_case[case_id] for role in ("validation", "id_test") for case_id in partition[role]]
    assert train
    assert held_out

    artifact, split, first_cache = _fit(transient_package, sampling)

    _assert_fitted_on(artifact, train, held_out)
    assert split["roles"]["train"]["case_ids"] == partition["train"]
    assert artifact.train_case_count == len(train)

    restored, _, second_cache = _fit(transient_package, _CHAINS, time_steps_h=(1.0, 2.0))

    assert first_cache == ["miss"]
    assert second_cache == ["hit"]
    assert restored.digest == artifact.digest
    for name, statistics in artifact.groups.items():
        assert torch.equal(restored.group(name).mean, statistics.mean)
        assert torch.equal(restored.group(name).std, statistics.std)

    # Other input switches are another scaling identity, never a hit of the base cache, and their channels are fitted on Train alone too.
    switched, _, third_cache = _fit(transient_package, sampling, inputs={"equilibrium_distance": True, "kinetics": "rates"})
    assert third_cache == ["miss"]
    assert switched.group("equilibrium").names[-1] == "equilibrium_distance"
    assert switched.group("scalar").names[:2] == ("surface_evaporation_rate", "internal_exchange_rate")
    _assert_fitted_on(switched, train, held_out)


def test_a_train_subset_fits_its_scaler_on_the_train_prefix_only(transient_package: dict[str, Any]) -> None:
    """``train_subset`` 1 trains and fits on the first Train case of the ID material and records the subset in the split."""
    partition = transient_package["case_partition"]
    by_case = _published_values(transient_package)
    assert len(partition["train"]) == 2
    prefix, rest = (by_case[case_id] for case_id in partition["train"])

    artifact, split, _ = _fit(transient_package, _ONE_STEP, train_subset=1)

    assert split["train_subset"] == 1
    assert split["roles"]["train"]["case_ids"] == partition["train"][:1]
    _assert_fitted_on(artifact, [prefix], [rest])
    assert artifact.train_case_count == 1
    with pytest.raises(ValueError, match=r"data.train_subset 4 exceeds the Train cases of \['lentil'\]"):
        _fit(transient_package, _ONE_STEP, train_subset=4)


def test_the_start_state_noise_deviation_comes_from_train_cases_only(transient_package: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Doubling the states of a held-out case leaves the fitted increment deviation unchanged; doubling those of a Train case moves it."""
    partition = transient_package["case_partition"]
    shards = datasets.packages.transient_shards
    read = shards.stored_case_from_shard

    def deviation(changed: str | None = None) -> dict[float, tuple[float, ...]]:
        def reading(payload: Any, **kwargs: Any) -> Any:
            case = read(payload, **kwargs)
            return replace(case, states=2.0 * case.states) if case.package_case_id == changed else case

        loaders = _create(transient_package, _ONE_STEP)
        try:
            with monkeypatch.context() as changes:
                changes.setattr(shards, "stored_case_from_shard", reading)
                return fit_increment_std(loaders.train.dataset.iter_stored_cases(), time_steps_h=(1.0,))
        finally:
            _close(loaders)

    fitted = deviation()
    held_out = [case_id for role in ("validation", "id_test") for case_id in partition[role]]
    assert held_out
    assert all(deviation(case_id) == fitted for case_id in held_out)
    assert all(deviation(case_id) != fitted for case_id in partition["train"])


@pytest.mark.parametrize(
    ("field", "foreign"),
    [("dataset_identity", {"dataset_id": "foreign"}), ("train_membership_digest", "b" * 64)],
)
def test_restored_scaling_state_with_a_foreign_identity_is_refused(transient_package: dict[str, Any], field: str, foreign: Any) -> None:
    """Refuse a restored artifact whose envelope identity matches while its fitted state repeats another Dataset or membership."""
    sampling = _ONE_STEP
    first = _create(transient_package, sampling)
    try:
        envelope = copy.deepcopy(first.scaling_artifact)
    finally:
        _close(first)
    envelope["state"][field] = foreign

    with pytest.raises(ValueError, match=field):
        _create(transient_package, sampling, scaling_artifact=envelope)
