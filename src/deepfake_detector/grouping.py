"""Identity groups for leak-free cross-validation (plan 003, R6; feature-spec §7).

An original ``006`` and its fake ``006_002`` show the same target person and background; the fake
also carries the face of source ``002``. If ``002`` has its own original in the dataset, all of
these videos must sit on the same side of every train/test split, or the classifier could score
well by recognising a person instead of spotting a deepfake. Videos are linked through the
identity IDs they contain; a group is one connected component of that graph.
"""

from __future__ import annotations

from collections.abc import Sequence

ID_SEPARATOR = ";"


def parse_identities(text: str) -> list[str]:
    """``"006;002"`` → ``["006", "002"]``. Empty parts are an error: every video shows someone."""
    ids = [part.strip() for part in text.split(ID_SEPARATOR)]
    if not ids or any(not i for i in ids):
        raise ValueError(f"identities {text!r}: expected IDs separated by {ID_SEPARATOR!r}")
    return ids


def identity_groups(identities: Sequence[str]) -> list[int]:
    """Group number per video: videos that share an identity, directly or through a chain of
    other videos, get the same number.

    ``identities[i]`` is video i's ``identities`` cell (feature-spec §7). Groups are numbered
    0, 1, 2, … in order of each group's first video, so the result depends only on the input
    order (deterministic). Union-find with path halving: near-linear in the number of IDs.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving: point to the grandparent
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    per_video = [parse_identities(text) for text in identities]
    for ids in per_video:
        for other in ids[1:]:
            union(ids[0], other)  # one video links all the identities it shows

    numbers: dict[str, int] = {}
    groups: list[int] = []
    for ids in per_video:
        root = find(ids[0])
        groups.append(numbers.setdefault(root, len(numbers)))
    return groups
