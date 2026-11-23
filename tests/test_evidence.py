"""Tests for the pure evidence policy (no DB, no video)."""

from __future__ import annotations

from pydamon.analytics.contracts import State, StudentRiskStatus
from pydamon.storage.evidence import EvidencePolicy

LOG_ON: list[State] = ["REVIEW", "CHEATING_RISK"]
CLIP_ON: list[State] = ["CHEATING_RISK"]


def _status(state: State, risk: float, track_id: int = 1) -> StudentRiskStatus:
    return StudentRiskStatus(track_id=track_id, risk=risk, state=state, last_seen_t=0.0)


def _policy(cooldown: float = 30.0) -> EvidencePolicy:
    return EvidencePolicy(log_on=LOG_ON, clip_on=CLIP_ON, clip_cooldown_s=cooldown)


def test_no_event_on_normal() -> None:
    p = _policy()
    assert p.update([_status("NORMAL", 0.0)], now=0.0) == []


def test_logs_on_review_entry_only_once() -> None:
    p = _policy()
    first = p.update([_status("REVIEW", 40.0)], now=1.0)
    assert len(first) == 1
    assert first[0].state == "REVIEW"
    assert first[0].needs_clip is False
    # Same state next tick → no new event.
    assert p.update([_status("REVIEW", 41.0)], now=1.1) == []


def test_cheating_entry_requests_clip() -> None:
    p = _policy()
    p.update([_status("REVIEW", 40.0)], now=1.0)
    events = p.update([_status("CHEATING_RISK", 80.0)], now=2.0)
    assert len(events) == 1
    assert events[0].state == "CHEATING_RISK"
    assert events[0].needs_clip is True


def test_clip_cooldown_suppresses_second_clip() -> None:
    p = _policy(cooldown=30.0)
    p.update([_status("CHEATING_RISK", 80.0)], now=0.0)  # clip
    # Drop to REVIEW then re-enter CHEATING within cooldown.
    p.update([_status("REVIEW", 60.0)], now=5.0)
    again = p.update([_status("CHEATING_RISK", 80.0)], now=10.0)
    assert len(again) == 1
    assert again[0].needs_clip is False  # within cooldown
    # After cooldown, a fresh entry clips again.
    p.update([_status("REVIEW", 60.0)], now=45.0)
    after = p.update([_status("CHEATING_RISK", 80.0)], now=50.0)
    assert after[0].needs_clip is True


def test_reentry_after_track_disappears_logs_again() -> None:
    p = _policy()
    p.update([_status("REVIEW", 40.0)], now=1.0)  # logs
    p.update([], now=2.0)  # track gone → state forgotten
    again = p.update([_status("REVIEW", 40.0)], now=3.0)
    assert len(again) == 1  # treated as a fresh entry
