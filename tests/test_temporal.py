"""Temporal risk integrator tests — pure logic, no vision stack."""

from __future__ import annotations

import math

import pytest

from pydamon.analytics.contracts import StudentRiskStatus
from pydamon.analytics.temporal import PhoneSignal, RiskEngine
from pydamon.config_schema import AppConfig

FPS: float = 30.0
DT: float = 1.0 / FPS
# tolerance ±2 frames
TOL_S: float = 2.0 * DT


def _engine(cfg: AppConfig) -> RiskEngine:
    return RiskEngine(cfg.temporal, cfg.eviction, tau_prox=cfg.spatial.tau_prox)


def _run_for(
    engine: RiskEngine,
    *,
    seconds: float,
    signal: PhoneSignal | None,
    track_id: int = 1,
    wrists_observed: bool = True,
    t0: float = 0.0,
) -> list[StudentRiskStatus]:
    """Advance the engine in 1/30 s ticks for ``seconds`` and return snapshots."""
    n = int(round(seconds / DT))
    snapshots: list[StudentRiskStatus] = []
    for i in range(n):
        t = t0 + (i + 1) * DT
        assignments = {track_id: signal} if signal is not None else {}
        snap = engine.update(
            now_t=t,
            dt=DT,
            assignments=assignments,
            present_track_ids={track_id},
            wrists_observed={track_id: wrists_observed},
        )
        snapshots.append(snap[track_id])
    return snapshots


# -------------------------------------------- accumulation timing


def test_accumulation_at_full_signal_crosses_thresholds_on_schedule(cfg: AppConfig) -> None:
    # I = 1.0 (d_norm = 0), alpha_gain = 28 → 1.25s to REVIEW, 2.68s to CHEATING.
    engine = _engine(cfg)
    snaps = _run_for(engine, seconds=3.5, signal=PhoneSignal(d_norm=0.0, c_phone=1.0))
    first_review = next(i for i, s in enumerate(snaps) if s.state == "REVIEW")
    first_cheat = next(i for i, s in enumerate(snaps) if s.state == "CHEATING_RISK")
    assert math.isclose((first_review + 1) * DT, 35.0 / 28.0, abs_tol=TOL_S)
    assert math.isclose((first_cheat + 1) * DT, 75.0 / 28.0, abs_tol=TOL_S)


def test_accumulation_at_moderate_signal_crosses_thresholds_on_schedule(cfg: AppConfig) -> None:
    # I ≈ 0.85 → alpha*I = 23.8. REVIEW at 35/23.8 ≈ 1.47s, CHEATING at 75/23.8 ≈ 3.15s.
    # Invert I = 1 - 0.5*d/tau_prox for I=0.85, using the engine's actual
    # tau_prox so this stays correct whatever the calibration value is.
    target_i = 0.85
    d_for_target = 2.0 * cfg.spatial.tau_prox * (1.0 - target_i)
    engine = _engine(cfg)
    snaps = _run_for(
        engine, seconds=4.0, signal=PhoneSignal(d_norm=d_for_target, c_phone=1.0)
    )
    first_review = next(i for i, s in enumerate(snaps) if s.state == "REVIEW")
    first_cheat = next(i for i, s in enumerate(snaps) if s.state == "CHEATING_RISK")
    assert math.isclose((first_review + 1) * DT, 35.0 / 23.8, abs_tol=TOL_S)
    assert math.isclose((first_cheat + 1) * DT, 75.0 / 23.8, abs_tol=TOL_S)


# -------------------------------------------- decay: full vs occluded


def _warm_to(engine: RiskEngine, target_risk: float, *, track_id: int = 1) -> float:
    """Drive the engine's risk up to ``target_risk`` and return the clock."""
    sig = PhoneSignal(d_norm=0.0, c_phone=1.0)
    t = 0.0
    while True:
        t += DT
        snap = engine.update(
            now_t=t,
            dt=DT,
            assignments={track_id: sig},
            present_track_ids={track_id},
            wrists_observed={track_id: True},
        )
        if snap[track_id].risk >= target_risk:
            return t


def test_full_decay_drops_risk_from_90_below_58_in_about_267s(cfg: AppConfig) -> None:
    engine = _engine(cfg)
    t = _warm_to(engine, 90.0)
    # Now decay with wrists observed, no phone.
    decay_seconds = 2.8  # 32 / 12 = 2.667 + margin
    snaps = _run_for(
        engine,
        seconds=decay_seconds,
        signal=None,
        wrists_observed=True,
        t0=t,
    )
    assert snaps[-1].risk < 58.0


def test_occluded_decay_is_roughly_four_times_slower_than_full_decay(cfg: AppConfig) -> None:
    def time_to_drop(*, occluded: bool) -> float:
        engine = _engine(cfg)
        t0 = _warm_to(engine, 90.0)
        n = 0
        t = t0
        while True:
            n += 1
            t += DT
            snap = engine.update(
                now_t=t,
                dt=DT,
                assignments={},
                present_track_ids={1},
                wrists_observed={1: not occluded},
            )
            if snap[1].risk < 58.0:
                return n * DT

    full = time_to_drop(occluded=False)
    occ = time_to_drop(occluded=True)
    ratio = occ / full
    # beta_decay / beta_occ_decay = 12 / 3 = 4. Allow ±5% for 1-frame rounding.
    assert ratio == pytest.approx(4.0, rel=0.05)


# -------------------------------------------- hysteresis one-level-per-tick


def test_single_update_cannot_jump_from_normal_to_cheating_risk(cfg: AppConfig) -> None:
    engine = _engine(cfg)
    # One giant tick that would push raw R far past 75. State may only advance
    # to REVIEW on this tick; CHEATING_RISK must wait at least one more tick.
    snap = engine.update(
        now_t=10.0,
        dt=10.0,
        assignments={1: PhoneSignal(d_norm=0.0, c_phone=1.0)},
        present_track_ids={1},
        wrists_observed={1: True},
    )
    assert snap[1].risk >= 75.0
    assert snap[1].state == "REVIEW"

    # A second tick at zero change promotes REVIEW → CHEATING_RISK.
    snap2 = engine.update(
        now_t=10.0,
        dt=0.0,
        assignments={1: PhoneSignal(d_norm=0.0, c_phone=1.0)},
        present_track_ids={1},
        wrists_observed={1: True},
    )
    assert snap2[1].state == "CHEATING_RISK"


def test_all_hysteresis_transitions_fire(cfg: AppConfig) -> None:
    engine = _engine(cfg)
    sig = PhoneSignal(d_norm=0.0, c_phone=1.0)

    # NORMAL → REVIEW: R=40, dt=10 forces state NORMAL→REVIEW (one level).
    snap = engine.update(
        now_t=1.0, dt=10.0, assignments={1: sig},
        present_track_ids={1}, wrists_observed={1: True},
    )
    assert snap[1].state == "REVIEW"

    # REVIEW → CHEATING_RISK: second tick, risk now well above 75.
    snap = engine.update(
        now_t=1.5, dt=0.5, assignments={1: sig},
        present_track_ids={1}, wrists_observed={1: True},
    )
    assert snap[1].state == "CHEATING_RISK"

    # CHEATING_RISK → REVIEW: strong decay drops R below exit_cheating (58).
    snap = engine.update(
        now_t=5.0, dt=3.5, assignments={}, present_track_ids={1}, wrists_observed={1: True},
    )
    assert snap[1].risk <= 58.0
    assert snap[1].state == "REVIEW"

    # REVIEW → NORMAL: more decay drops R to <=22.
    snap = engine.update(
        now_t=10.0, dt=5.0, assignments={}, present_track_ids={1}, wrists_observed={1: True},
    )
    assert snap[1].risk <= 22.0
    assert snap[1].state == "NORMAL"


# -------------------------------------------- stale eviction


def test_track_unseen_longer_than_stale_track_seconds_is_dropped(cfg: AppConfig) -> None:
    engine = _engine(cfg)
    engine.update(
        now_t=0.0, dt=0.0, assignments={},
        present_track_ids={1}, wrists_observed={1: True},
    )
    # Next tick 31s later with no sightings of track 1.
    snap = engine.update(
        now_t=31.0, dt=31.0, assignments={},
        present_track_ids=set(), wrists_observed={},
    )
    # Snapshot is pre-eviction — the dying track is still reported this tick.
    assert 1 in snap
    # After the tick, the engine must have evicted track 1.
    further = engine.update(
        now_t=31.1, dt=0.1, assignments={},
        present_track_ids=set(), wrists_observed={},
    )
    assert 1 not in further
