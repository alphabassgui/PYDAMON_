"""Evidence storage: non-blocking SQLite event log + MP4 clip recorder.

The pure decision logic lives in :mod:`.evidence`; the two I/O sinks
(:mod:`.database`, :mod:`.clip_recorder`) each own a background thread so that
disk work never runs inside the frame loop (architectural invariant #5).
"""
