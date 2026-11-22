"""Vision boundary — YOLO inference and ByteTrack person tracking.

Only this subpackage touches ``ultralytics``, ``torch`` or ``cv2``. The
matching + assembly helpers in :mod:`.tracker` are kept pure (NumPy only)
so they can be unit-tested without model weights.
"""
