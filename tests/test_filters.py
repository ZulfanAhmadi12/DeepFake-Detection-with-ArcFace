"""drop_reason() against feature-spec §2: thresholds, boundaries and reason order.

drop_reason() is written by the implementer (R13 as changed 2026-11-30); it is on the user's
"Study later" list.
"""

from __future__ import annotations

import pytest

from deepfake_detector.filters import (
    DROP_REASONS,
    LOW_SCORE,
    MAX_ABS_PITCH,
    MAX_ABS_ROLL,
    MAX_ABS_YAW,
    MIN_DET_SCORE,
    NO_FACE,
    POSE,
    FaceObservation,
    drop_reason,
)


def face(det_score: float = 0.9, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0):
    return FaceObservation(det_score=det_score, pitch=pitch, yaw=yaw, roll=roll)


def test_contract_constants() -> None:
    assert MIN_DET_SCORE == 0.6
    assert (MAX_ABS_PITCH, MAX_ABS_YAW, MAX_ABS_ROLL) == (25.0, 20.0, 20.0)
    assert DROP_REASONS == ("no_face", "low_score", "pose")


def test_no_face() -> None:
    assert drop_reason(None) == NO_FACE


def test_frontal_face_is_kept() -> None:
    assert drop_reason(face()) is None


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.0, LOW_SCORE), (0.5999, LOW_SCORE), (0.6, None), (0.6001, None), (1.0, None)],
)
def test_score_boundary(score: float, expected: str | None) -> None:
    assert drop_reason(face(det_score=score)) == expected


@pytest.mark.parametrize("axis", ["pitch", "yaw", "roll"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pose_boundaries(axis: str, sign: float) -> None:
    limit = {"pitch": MAX_ABS_PITCH, "yaw": MAX_ABS_YAW, "roll": MAX_ABS_ROLL}[axis]
    assert drop_reason(face(**{axis: sign * limit})) is None, "the limit itself is kept"
    assert drop_reason(face(**{axis: sign * (limit + 0.01)})) == POSE


def test_pitch_between_yaw_and_pitch_limits_is_kept() -> None:
    # 22 degrees is over the yaw/roll limit but under the pitch limit.
    assert drop_reason(face(pitch=22.0)) is None
    assert drop_reason(face(yaw=22.0)) == POSE
    assert drop_reason(face(roll=-22.0)) == POSE


def test_low_score_is_reported_before_pose() -> None:
    assert drop_reason(face(det_score=0.3, yaw=60.0)) == LOW_SCORE


def test_result_is_a_known_reason_or_none() -> None:
    for candidate in (None, face(), face(det_score=0.1), face(pitch=90.0)):
        result = drop_reason(candidate)
        assert result is None or result in DROP_REASONS
