"""Identity groups (plan 003 AC 1): videos sharing a face, even through a chain, group together."""

from __future__ import annotations

import pytest

from deepfake_detector.grouping import identity_groups, parse_identities


def test_chain_of_shared_identities_forms_one_group() -> None:
    # 006;002 links 006 and 002; 002;114 links 002 and 114: one component of five videos.
    ids = ["006", "006;002", "002", "002;114", "114", "025", "025;067"]
    assert identity_groups(ids) == [0, 0, 0, 0, 0, 1, 1]


def test_chain_linked_late_still_merges_earlier_groups() -> None:
    # 006 and 114 look separate until the last video links them through 002.
    ids = ["006", "114", "006;002", "114;002"]
    assert identity_groups(ids) == [0, 0, 0, 0]


def test_unrelated_videos_are_numbered_by_first_appearance() -> None:
    ids = ["025", "006", "025;067", "006;002", "300"]
    assert identity_groups(ids) == [0, 1, 0, 1, 2]


def test_source_only_identity_links_two_fakes() -> None:
    # Two fakes with the same (absent) source share a face, so they must be grouped.
    assert identity_groups(["006;999", "025;999", "040;041"]) == [0, 0, 1]


def test_empty_input() -> None:
    assert identity_groups([]) == []


@pytest.mark.parametrize("bad", ["", "006;", ";002", "006;;002"])
def test_empty_identity_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="identities"):
        parse_identities(bad)


def test_parse_strips_spaces() -> None:
    assert parse_identities("006; 002") == ["006", "002"]
