"""Small, shared helpers for the fixed four-vertex modality lattice.

The training lattice is deliberately fixed to ``S, S+i, S+j, S+i+j``.  A
single validator lives in this module so that dataset, model and loss code do
not each re-derive the edge identities slightly differently.
"""

from __future__ import annotations

import torch

LATTICE_NODE_COUNT = 4

EDGE_QUERY_ORDER: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
)


def _as_batch_masks(lattice_masks: torch.Tensor) -> torch.Tensor:
    if not isinstance(lattice_masks, torch.Tensor):
        raise TypeError("lattice_masks must be a torch.Tensor")
    if lattice_masks.ndim != 3:
        raise ValueError("lattice_masks must have shape [B,4,M]")
    if lattice_masks.shape[1] != LATTICE_NODE_COUNT:
        raise ValueError(
            "the conditional impact lattice must contain exactly four nodes "
            "in order S, S+i, S+j, S+i+j"
        )
    if lattice_masks.shape[2] < 2:
        raise ValueError("at least two modalities are required for a lattice edge")
    return lattice_masks.bool()


def _unique_added_bit(
    before: torch.Tensor, after: torch.Tensor, name: str
) -> torch.Tensor:
    """Return the one bit added by every batch element, rejecting removals."""

    removed = before & ~after
    added = after & ~before
    if bool(removed.any()):
        raise ValueError(f"{name} must differ from S only by adding one modality")
    counts = added.sum(dim=1)
    if bool((counts != 1).any()):
        raise ValueError(f"{name} must differ from S by exactly one modality")
    return added.to(dtype=torch.long).argmax(dim=1)


def derive_lattice_additions(
    lattice_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive ``(i, j)`` from a validated ``[B,4,M]`` mask tensor.

    This is the one canonical mask-only derivation used as a fallback when a
    caller did not carry the explicit dataset fields.  The returned tensors
    are ``long [B]`` on the same device as ``lattice_masks``.
    """

    masks = _as_batch_masks(lattice_masks)
    add_i = _unique_added_bit(masks[:, 0], masks[:, 1], "S+i")
    add_j = _unique_added_bit(masks[:, 0], masks[:, 2], "S+j")
    if bool((add_i == add_j).any()):
        raise ValueError("lattice additions i and j must be distinct")
    expected_last = masks[:, 1] | masks[:, 2]
    if not bool(torch.equal(masks[:, 3], expected_last)):
        raise ValueError("S+i+j must equal (S+i) | (S+j)")

    return add_i, add_j


def validate_lattice_masks(
    lattice_masks: torch.Tensor,
    lattice_add_i: torch.Tensor | int | None = None,
    lattice_add_j: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and return the explicit edge identities for a batch.

    ``lattice_add_i`` and ``lattice_add_j`` are optional for compatibility with
    older callers.  When omitted they are derived by
    :func:`derive_lattice_additions`; when supplied they are checked against
    the masks immediately.  No caller should silently accept an inconsistent
    identity.
    """

    masks = _as_batch_masks(lattice_masks)
    derived_i, derived_j = derive_lattice_additions(masks)
    batch, modalities = masks.shape[0], masks.shape[2]

    def normalize(
        value: torch.Tensor | int | None, name: str, fallback: torch.Tensor
    ) -> torch.Tensor:
        if value is None:
            return fallback
        if isinstance(value, int):
            value = torch.full((batch,), value, dtype=torch.long, device=masks.device)
        elif not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, dtype=torch.long, device=masks.device)
        else:
            value = value.to(device=masks.device, dtype=torch.long)
        if value.ndim == 0:
            value = value.expand(batch)
        if value.ndim != 1 or value.shape[0] != batch:
            raise ValueError(f"{name} must have shape [B]")
        if bool(((value < 0) | (value >= modalities)).any()):
            raise ValueError(f"{name} contains an invalid modality index")
        if not bool(torch.equal(value, fallback)):
            raise ValueError(f"{name} is inconsistent with lattice_masks")
        return value

    add_i = normalize(lattice_add_i, "lattice_add_i", derived_i)
    add_j = normalize(lattice_add_j, "lattice_add_j", derived_j)
    if bool((add_i == add_j).any()):
        raise ValueError("lattice additions i and j must be distinct")
    return add_i, add_j


__all__ = [
    "EDGE_QUERY_ORDER",
    "LATTICE_NODE_COUNT",
    "derive_lattice_additions",
    "validate_lattice_masks",
]
