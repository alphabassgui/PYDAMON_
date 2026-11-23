"""Pure temporal risk integrator with hysteresis.

Zero OpenCV / UI / IO imports. Given per-frame assignments produced by
:mod:`.spatial` (device presence) and optional head-turn magnitudes from
:mod:`.head`, this engine integrates a per-track risk score ``R in [0, 100]``
and projects it onto a hysteretic state machine with three states
(``NORMAL`` / ``REVIEW`` / ``CHEATING_RISK``).

Key invariants:

* Device signal: ``I_device = c_phone * (1 - 0.5 * d_norm / tau_prox)``.
* Head signal: ``I_head = head_weight * h`` where ``h in [0, 1]``.
* Combined per-frame instantaneous: ``I = max(I_device, I_head)``.
* Accumulation when driven: ``R += alpha_gain * I * dt``.
* Decay when **fully observed** (wrists visible, no phone):
  ``R -= beta_decay * dt``.
* Decay when **occluded** (track alive but wrists invisible): the slower
  ``R -= beta_occ_decay * dt``. Suspicion is never wiped on brief occlusion.
* The FSM advances at most one level per ``update()`` call — that is what
  rules out any NORMAL→CHEATING_RISK jump in a single tick.
* **REVIEW-cap policy:** the head-only path may escalate a track up to
  ``REVIEW`` but *not* to ``CHEATING_RISK``. Reaching ``CHEATING_RISK``
  requires the device signal to be the active driver this tick.
* Tracks unseen for more than ``stale_track_seconds`` are evicted.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass

from pydamon.analytics.contracts import Reason, State, StudentRiskStatus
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
    reason: Reason = "NONE"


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
    (if any), the set of currently-tracked IDs, a map of which of those
    tracks currently have observable wrists, and optionally a per-track
    head-turn magnitude in ``[0, 1]``.
    """

    def __init__(
        self,
        temporal: TemporalCfg,
        eviction: EvictionCfg,
        *,
        tau_prox: float,
        head_weight: float = 0.0,
    ) -> None:
        self._cfg = temporal
        self._ev_cfg = eviction
        # Mutable scalars seeded from config so POST /calibration can retune a
        # running engine without rebuilding it. The hot path reads these, not
        # the frozen TemporalCfg.
        self._alpha_gain = float(temporal.alpha_gain)
        self._beta_decay = float(temporal.beta_decay)
        self._beta_occ_decay = float(temporal.beta_occ_decay)
        self._tau_prox = float(tau_prox)
        self._head_weight = float(head_weight)
        self._cal_lock = threading.Lock()
        self._tracks: dict[int, _TrackState] = {}

    # --------------------------------------------------------------- calibration

    @property
    def alpha_gain(self) -> float:
        return self._alpha_gain

    @property
    def beta_decay(self) -> float:
        return self._beta_decay

    @property
    def tau_prox(self) -> float:
        return self._tau_prox

    @property
    def head_weight(self) -> float:
        return self._head_weight

    def set_calibration(
        self,
        *,
        alpha_gain: float | None = None,
        beta_decay: float | None = None,
        tau_prox: float | None = None,
        head_weight: float | None = None,
    ) -> None:
        """Update one or more live calibration scalars.

        Each supplied value must be finite and non-negative (strictly positive
        for ``alpha_gain``/``beta_decay``/``tau_prox``); invalid inputs raise
        ``ValueError`` and leave the engine unchanged.
        """
        if alpha_gain is not None and not (alpha_gain > 0.0):
            raise ValueError(f"alpha_gain must be > 0, got {alpha_gain}")
        if beta_decay is not None and not (beta_decay > 0.0):
            raise ValueError(f"beta_decay must be > 0, got {beta_decay}")
        if tau_prox is not None and not (tau_prox > 0.0):
            raise ValueError(f"tau_prox must be > 0, got {tau_prox}")
        if head_weight is not None and not (0.0 <= head_weight <= 1.0):
            raise ValueError(f"head_weight must be in [0, 1], got {head_weight}")
        with self._cal_lock:
            if alpha_gain is not None:
                self._alpha_gain = float(alpha_gain)
            if beta_decay is not None:
                self._beta_decay = float(beta_decay)
            if tau_prox is not None:
                self._tau_prox = float(tau_prox)
            if head_weight is not None:
                self._head_weight = float(head_weight)

    # ------------------------------------------------------------------ public

    def update(
        self,
        *,
        now_t: float,
        dt: float,
        assignments: Mapping[int, PhoneSignal],
        present_track_ids: set[int],
        wrists_observed: Mapping[int, bool],
        head_signals: Mapping[int, float] | None = None,
    ) -> dict[int, StudentRiskStatus]:
        """Advance the engine one tick and return the current risk snapshot."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0, got {dt}")

        heads: Mapping[int, float] = head_signals if head_signals is not None else {}

        # Ensure every currently-present track has a state row.
        for tid in present_track_ids:
            if tid not in self._tracks:
                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    risk=RISK_MIN,
                    state="NORMAL",
                    last_seen_t=now_t,
                    reason="NONE",
                )

        # Integrate / decay each present track.
        for tid in present_track_ids:
            track = self._tracks[tid]
            track.last_seen_t = now_t
            sig = assignments.get(tid)
            i_device = self._instantaneous_device(sig) if sig is not None else 0.0
            h = float(heads.get(tid, 0.0))
            i_head = self._head_weight * max(0.0, min(1.0, h))
            # Winner takes both the magnitude and the reason tag. Device wins
            # ties so ambiguous frames are the stricter case (can reach CHEATING).
            if i_device >= i_head and i_device > 0.0:
                instant = i_device
                source: Reason = "DEVICE"
            elif i_head > 0.0:
                instant = i_head
                source = "LOOKING_AROUND"
            else:
                instant = 0.0
                source = "NONE"

            if instant > 0.0:
                track.risk += self._alpha_gain * instant * dt
            else:
                observed = bool(wrists_observed.get(tid, False))
                beta = self._beta_decay if observed else self._beta_occ_decay
                track.risk -= beta * dt
            track.risk = _clamp(track.risk, RISK_MIN, RISK_MAX)
            track.state = self._step_state(track.state, track.risk, source)
            track.reason = self._update_reason(track.state, track.reason, source)

        # Build the snapshot before evicting so callers see every live track.
        snapshot: dict[int, StudentRiskStatus] = {
            tid: StudentRiskStatus(
                track_id=t.track_id,
                risk=t.risk,
                state=t.state,
                last_seen_t=t.last_seen_t,
                reason=t.reason,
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

    def _instantaneous_device(self, sig: PhoneSignal) -> float:
        """Return ``I_device = c_phone * (1 - 0.5 * d_norm / tau_prox)``, floored at 0."""
        raw = sig.c_phone * (1.0 - 0.5 * sig.d_norm / self._tau_prox)
        return max(0.0, raw)

    def _step_state(self, current: State, risk: float, source: Reason) -> State:
        """Advance the FSM by at most one level per tick.

        ``source`` is the active driver this tick (``DEVICE``,
        ``LOOKING_AROUND`` or ``NONE``). The REVIEW→CHEATING_RISK promotion
        requires ``source == "DEVICE"``: a head turn alone never promotes
        past REVIEW. Demotions and NORMAL→REVIEW do not depend on source.
        """
        cfg = self._cfg
        if current == "NORMAL":
            if risk >= cfg.enter_review:
                return "REVIEW"
            return "NORMAL"
        if current == "REVIEW":
            if risk >= cfg.enter_cheating and source == "DEVICE":
                return "CHEATING_RISK"
            if risk <= cfg.exit_review:
                return "NORMAL"
            return "REVIEW"
        # CHEATING_RISK — exit depends only on risk level, not on source.
        if risk <= cfg.exit_cheating:
            return "REVIEW"
        return "CHEATING_RISK"

    @staticmethod
    def _update_reason(state: State, previous: Reason, source: Reason) -> Reason:
        """Pick the reason surfaced in the snapshot.

        * NORMAL → always ``NONE`` (clear the slate).
        * Active source this tick → use it.
        * No active source (decaying) → keep whatever drove us up.
        """
        if state == "NORMAL":
            return "NONE"
        if source != "NONE":
            return source
        if previous != "NONE":
            return previous
        # Rare: state is non-NORMAL with no prior reason (e.g. constructed
        # mid-stream). Default to DEVICE — the historical driver.
        return "DEVICE"
