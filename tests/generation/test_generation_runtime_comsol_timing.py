"""Verify structural COMSOL scientific solver timing ownership.

Responsibilities:
  - Check structurally owned solver phase timing, ambiguity, unfinished blocks, and a missing log

Design principles:
  - Only confirmed top-level phase evidence contributes to available totals

This module does NOT:
  - Infer solver timing from arbitrary stationary text or time training
"""

from pathlib import Path

from src.generation.runtime import generation_runtime_comsol_timing as timing

_STATIONARY_TITLE = "Stationary Solver 1 in Stationary Airflow/Stationary Airflow Solution (sol1)"
_TRANSIENT_TITLE = "Time-Dependent Solver 1 in Transient Drying/Transient Drying Solution (sol2)"


def _block(title: str, *body: str) -> str:
    return "\n".join((f"<---- {title} -", *body, f"----- {title} >"))


def test_transient_parser_selects_only_structurally_owned_top_level_timings() -> None:
    log = "\n".join(
        (
            _block("Compile Equations: Stationary Airflow Solver in Stationary Airflow/Stationary Airflow Solution (sol1)", "Solution time: 0.25 s."),
            _block(
                _STATIONARY_TITLE,
                _block("Dependent Variables 1 in Stationary Airflow/Stationary Airflow Solution (sol1)", "Solution time: 1 s."),
                "Solution time: 18 s.",
            ),
            _block("Compile Equations: Transient Drying Solver in Transient Drying/Transient Drying Solution (sol2)", "Solution time: 0.5 s."),
            _block(
                _TRANSIENT_TITLE,
                "Time-dependent solver (BDF)",
                _block(
                    "Dependent Variables 1 in Transient Drying/Transient Drying Solution (sol2)",
                    "Values of variables not solved for: Stationary Airflow Solution (sol1).",
                    "Solution time: 1 s.",
                ),
                "-----      Current Progress:  52 % - Evaluating",
                "Solution time: 523 s. (8 minutes, 43 seconds)",
            ),
        )
    )
    result = timing.parse_comsol_batch_log_text(log, simulation_profile="transient_drying")

    assert result.status == "complete"
    assert (result.stationary_airflow.seconds, result.transient_drying.seconds, result.scientific_solver_seconds) == (18.0, 523.0, 541.0)
    assert (result.solution_time_record_count, result.ignored_non_scientific_timing_count) == (6, 4)
    assert [record.block for record in result.stationary_airflow.candidates] == [_STATIONARY_TITLE]
    assert [record.block for record in result.transient_drying.candidates] == [_TRANSIENT_TITLE]
    assert result.diagnostics == ()


def test_duplicate_top_level_phase_timings_are_ambiguous() -> None:
    stationary = _block(_STATIONARY_TITLE, "Solution time: 18 s.", "Solution time: 19 s.")
    transient = _block(_TRANSIENT_TITLE, "Solution time: 523 s.")
    result = timing.parse_comsol_batch_log_text(f"{stationary}\n{transient}", simulation_profile="transient_drying")

    assert result.status == result.stationary_airflow.status == "ambiguous"
    assert result.stationary_airflow.occurrence_count == 2
    assert result.stationary_airflow.seconds is None
    assert result.scientific_solver_seconds is None


def test_failed_transient_block_retains_only_confirmed_stationary_timing() -> None:
    log = f"{_block(_STATIONARY_TITLE, 'Solution time: 18 s.')}\n<---- {_TRANSIENT_TITLE} -\nTime-dependent solver (BDF)"
    result = timing.parse_comsol_batch_log_text(log, simulation_profile="transient_drying")

    assert result.status == result.transient_drying.status == "missing"
    assert (result.stationary_airflow.seconds, result.transient_drying.seconds, result.scientific_solver_seconds) == (18.0, None, None)
    assert any("Unclosed COMSOL block" in diagnostic for diagnostic in result.diagnostics)


def test_steady_airflow_uses_confirmed_stationary_timing_without_zero_transient() -> None:
    result = timing.parse_comsol_batch_log_text(_block(_STATIONARY_TITLE, "Solution time: 18 s."), simulation_profile="steady_flow")

    assert result.status == "complete"
    assert (result.transient_drying.status, result.transient_drying.seconds) == ("not_applicable", None)
    assert result.stationary_airflow.seconds == result.scientific_solver_seconds == 18.0


def test_missing_batch_log_returns_nonfatal_missing_evidence(tmp_path: Path) -> None:
    result = timing.parse_comsol_batch_log(tmp_path / "absent.log", simulation_profile="transient_drying")

    assert result.status == "missing"
    assert result.scientific_solver_seconds is None
    assert result.diagnostics
