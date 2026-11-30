"""Frame filters (feature-spec §2). Thresholds are contract values; do not tune them here."""

from __future__ import annotations

from dataclasses import dataclass

MIN_DET_SCORE = 0.6
MAX_ABS_PITCH = 25.0
MAX_ABS_YAW = 20.0
MAX_ABS_ROLL = 20.0
MIN_VALID_FRAMES = 50

NO_FACE = "no_face"
LOW_SCORE = "low_score"
POSE = "pose"
DROP_REASONS: tuple[str, ...] = (NO_FACE, LOW_SCORE, POSE)
"""Reason codes in check order; also the order of ``drop_counts`` in the cache (§4)."""


@dataclass(frozen=True)
class FaceObservation:
    """The chosen (largest) face of one frame, as the filters see it.

    ``pitch``, ``yaw`` and ``roll`` are degrees from InsightFace ``face.pose``.
    """

    det_score: float
    pitch: float
    yaw: float
    roll: float


def drop_reason(face: FaceObservation | None) -> str | None:
    """Return the first failing reason code from ``DROP_REASONS``, or ``None`` to keep the frame.

    ``face`` is ``None`` when no face was detected in the frame.
    """
    if face is None:
        return NO_FACE
    if face.det_score < MIN_DET_SCORE:
        return LOW_SCORE
    if (
        abs(face.pitch) > MAX_ABS_PITCH
        or abs(face.yaw) > MAX_ABS_YAW
        or abs(face.roll) > MAX_ABS_ROLL
    ):
        return POSE
    return None
