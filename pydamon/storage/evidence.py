"""Pure evidence policy — decides what to log and what to clip.

Zero I/O. Each tick, :meth:`EvidencePolicy.update` is handed the current risk
snapshot; it detects which tracks just **entered** a state that config marks for
logging (``log_on``) or clip capture (``clip_on``), applies a per-track clip
cooldown, and returns records for the I/O layer (:mod:`.database`,
:mod:`.clip_recorder`) to execute. Being pure, it is fully unit-testable without
a database or a video file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydamon.analytics.contracts import State, StudentRiskStatus


@dataclass(slots=True)
class EventRecord:
    """One state-entry event to persist (and maybe attach a clip to)."""

    ts: float
    track_id: int
    state: State
    risk: float
    needs_clip: bool = False
    clip_path: str | None = None


class EvidencePolicy:
    """Stateful-but-pure detector of loggable / clippable state entries."""

    def __init__(
        self,
        *,
        log_on: Sequence[State],
        clip_on: Sequence[State],
        clip_cooldown_s: float,
    ) -> None:
        self._log_on: set[State] = set(log_on)
        self._clip_on: set[State] = set(clip_on)
        self._cooldown = clip_cooldown_s
        self._prev_state: dict[int, State] = {}
        self._last_clip_t: dict[int, float] = {}

    def update(
        self, statuses: Sequence[StudentRiskStatus], now: float
    ) -> list[EventRecord]:
        """Return the events triggered by state entries on this tick."""
        events: list[EventRecord] = []
        seen: set[int] = set()
        for s in statuses:
            seen.add(s.track_id)
            prev = self._prev_state.get(s.track_id, "NORMAL")
            self._prev_state[s.track_id] = s.state
            if s.state == prev or s.state not in self._log_on:
                continue
            rec = EventRecord(ts=now, track_id=s.track_id, state=s.state, risk=s.risk)
            if s.state in self._clip_on and self._cooldown_ok(s.track_id, now):
                rec.needs_clip = True
                self._last_clip_t[s.track_id] = now
            events.append(rec)

        # Forget tracks that have gone so a later re-entry logs afresh.
        for tid in list(self._prev_state):
            if tid not in seen:
                del self._prev_state[tid]
                self._last_clip_t.pop(tid, None)
        return events

    def _cooldown_ok(self, track_id: int, now: float) -> bool:
        last = self._last_clip_t.get(track_id)
        return last is None or (now - last) >= self._cooldown
