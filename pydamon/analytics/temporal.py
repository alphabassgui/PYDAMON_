"""Pure temporal risk integrator with hysteresis.

Zero OpenCV / UI / IO imports. Given per-frame assignments produced by
:mod:`.spatial`, this engine integrates a per-track risk score ``R in [0, 100]``
and projects it onto a hysteretic state machine with three states
(``NORMAL`` / ``REVIEW`` / ``CHEATING_RISK``).

Key invariants:

* Instantaneous signal: ``I = c_phone * (1 - 0.5 * d_norm / tau_prox)``.
* Accumulation when assigned: ``R += alpha_gain * I * dt``.
* Decay when **fully observed** (wrists visible, no phone):
  ``R -= beta_decay * dt``.
* Decay when **occluded** (track alive but wrists invisible): the slower
  ``R -= beta_occ_decay * dt``. Suspicion is never wiped on brief occlusion.
* The FSM advances at most one level per ``update()`` call — that is what
  rules out any NORMAL→CHEATING_RISK jump in a single tick.
* Tracks unseen for more than ``stale_track_seconds`` are evicted.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pydamon.analytics.contracts import State, StudentRiskStatus
from pydamon.config_schema import EvictionCfg, TemporalCfg

# Risk score is defined on a 0..100 scale.
RISK_MIN: float = 0.0
RISK_MAX: float = 100.0


@dataclass(slots=True)
class PhoneSignal:
    """Per-track input to one :meth:`RiskEngine.update` tick."""

    d_norm: float
    c_phone: float


@dataclass(slots=True)
class _TrackState:
    track_id: int
    risk: float
    state: State
    last_seen_t: float


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


class RiskEngine:
    """Per-track risk accumulator with hysteretic state machine.

    The engine is stateful but owns no I/O. Call :meth:`update` once per
    frame tick with the current time, dt, per-track strongest phone signal
    (if any), the set of currently-tracked IDs, and a map of which of those
    tracks currently have observable wrists.
    """

    def __init__(self, temporal: TemporalCfg, eviction: EvictionCfg, *, tau_prox: float) -> None:
        self._cfg = temporal
        self._ev_cfg = eviction
        self._tau_prox = tau_prox
        self._tracks: dict[int, _TrackState] = {}

    # ------------------------------------------------------------------ public

    def update(
        self,
        *,
        now_t: float,
        dt: float,
        assignments: Mapping[int, PhoneSignal],
        present_track_ids: set[int],
        wrists_observed: Mapping[int, bool],
    ) -> dict[int, StudentRiskStatus]:
        """Advance the engine one tick and return the current risk snapshot."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0, got {dt}")

        # Ensure every currently-present track has a state row.
        for tid in present_track_ids:
            if tid not in self._tracks:
                self._tracks[tid] = _TrackState(
                    track_id=tid, risk=RISK_MIN, state="NORMAL", last_seen_t=now_t
                )

        # Integrate / decay each present track.
        for tid in present_track_ids:
            track = self._tracks[tid]
            track.last_seen_t = now_t
            sig = assignments.get(tid)
            if sig is not None:
                instant = self._instantaneous(sig)
                track.risk += self._cfg.alpha_gain * instant * dt
            else:
                observed = bool(wrists_observed.get(tid, False))
                beta = self._cfg.beta_decay if observed else self._cfg.beta_occ_decay
                track.risk -= beta * dt
            track.risk = _clamp(track.risk, RISK_MIN, RISK_MAX)
            track.state = self._step_state(track.state, track.risk)

        # Build the snapshot before evicting so callers see every live track.
        snapshot: dict[int, StudentRiskStatus] = {
            tid: StudentRiskStatus(
                track_id=t.track_id,
                risk=t.risk,
                state=t.state,
                last_seen_t=t.last_seen_t,
            )
            for tid, t in self._tracks.items()
        }
        self.evict_stale(now_t)
        return snapshot

    def evict_stale(self, now_t: float) -> list[int]:
        """Drop tracks unseen for more than ``stale_track_seconds``."""
        limit = self._ev_cfg.stale_track_seconds
        dead = [tid for tid, t in self._tracks.items() if (now_t - t.last_seen_t) > limit]
        for tid in dead:
            del self._tracks[tid]
        return dead

    # ----------------------------------------------------------------- helpers

    def _instantaneous(self, sig: PhoneSignal) -> float:
        """Return ``I = c_phone * (1 - 0.5 * d_norm / tau_prox)``, floored at 0."""
        raw = sig.c_phone * (1.0 - 0.5 * sig.d_norm / self._tau_prox)
        return max(0.0, raw)

    def _step_state(self, current: State, risk: float) -> State:
        """Advance the FSM by at most one level per tick."""
        cfg = self._cfg
        if current == "NORMAL":
            if risk >= cfg.enter_review:
                return "REVIEW"
            return "NORMAL"
        if current == "REVIEW":
            if risk >= cfg.enter_cheating:
                return "CHEATING_RISK"
            if risk <= cfg.exit_review:
                return "NORMAL"
            return "REVIEW"
        # CHEATING_RISK
        if risk <= cfg.exit_cheating:
            return "REVIEW"
        return "CHEATING_RISK"
