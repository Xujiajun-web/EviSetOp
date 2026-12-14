from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import group_count

Evidence = dict[str, torch.Tensor]


@dataclass
class ScaleEvidenceAtomCache:
    """Reusable unary/pair atoms for one encoder scale."""

    unary_value: torch.Tensor
    unary_strength: torch.Tensor
    unary_numerator: torch.Tensor
    pair_value: torch.Tensor | None
    pair_strength: torch.Tensor | None
    pair_numerator: torch.Tensor | None
    pair_indices: torch.Tensor
    modality_embeddings: torch.Tensor

    unary_quality: torch.Tensor | None = None
    pair_quality: torch.Tensor | None = None

    def __getitem__(self, key: str) -> torch.Tensor:
        return {
            "value": self.unary_value,
            "precision": self.unary_strength,
            "numerator": self.unary_numerator,
        }[key]

    def items(self):
        return {
            "value": self.unary_value,
            "precision": self.unary_strength,
            "numerator": self.unary_numerator,
        }.items()

    def pair_slot(self, first: int, second: int) -> int:
        """Return the shared unordered cache slot for ``(first, second)``."""

        low, high = sorted((int(first), int(second)))
        match = (self.pair_indices[:, 0] == low) & (self.pair_indices[:, 1] == high)
        slots = torch.where(match)[0]
        if slots.numel() != 1:
            raise KeyError(f"No unique cached unordered pair for ({first}, {second})")
        return int(slots.item())


@dataclass
class MultiScaleEvidenceAtomCache:
    """Evidence atoms cached once per scale for a single encoded patch."""

    scales: list[ScaleEvidenceAtomCache]

    def __getitem__(self, index: int) -> ScaleEvidenceAtomCache:
        return self.scales[index]

    def __len__(self) -> int:
        return len(self.scales)


@dataclass(init=False)
class RegionalAggregateState:
    """Composable aggregate state for a currently present modality set.

    ``numerator`` is ``[B,R,Cr,D,H,W]``, ``strength`` is
    ``[B,R,1,D,H,W]``, and ``present_mask`` is ``[B,M]``. The reusable
    evidence atom cache is deliberately separate: this aggregate state alone
    does not contain the pair atoms needed by arbitrary future additions.
    """

    numerator: torch.Tensor
    strength: torch.Tensor
    present_mask: torch.Tensor
    subset_quality: torch.Tensor | None

    def __init__(
        self,
        numerator: torch.Tensor,
        strength: torch.Tensor | None = None,
        present_mask: torch.Tensor | None = None,
        *,
        precision: torch.Tensor | None = None,
        subset_quality: torch.Tensor | None = None,
    ) -> None:

        if strength is None:
            strength = precision
        elif precision is not None:
            raise TypeError("Pass strength or precision, not both")
        if strength is None or present_mask is None:
            raise TypeError("strength and present_mask are required")
        self.numerator = numerator
        self.strength = strength
        self.present_mask = present_mask
        self.subset_quality = subset_quality

    @property
    def precision(self) -> torch.Tensor:
        """Legacy-compatible alias for :attr:`strength`."""

        return self.strength

    @property
    def region_state(self) -> torch.Tensor:
        value = self.numerator.float() / self.strength.float().clamp_min(1e-8)
        return value


RegionalEvidenceState = RegionalAggregateState


def mean_brain_relative_precision_contribution(
    contribution: torch.Tensor,
    brain_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Spatially average a contribution map ``[B,R,1,D,H,W]`` to ``[B,R]``."""

    values = contribution.float()
    if brain_mask is None:
        return values.mean(dim=(-4, -3, -2, -1))
    mask = F.interpolate(
        brain_mask[:, None].float(), size=values.shape[-3:], mode="nearest"
    )[:, None]
    denominator = mask.sum(dim=(-4, -3, -2, -1)).clamp_min(1.0)
    return (values * mask).sum(dim=(-4, -3, -2, -1)) / denominator


mean_brain_utility = mean_brain_relative_precision_contribution


class ComposableRegionalEvidenceLattice(nn.Module):
    """Composable unary and unordered-pair regional evidence lattice."""

    def __init__(
        self,
        channels: int,
        embedding_dim: int,
        num_modalities: int = 4,
        region_slots: int = 3,
        pair_evidence_enabled: bool = True,
        pair_evidence_scale: float = 0.5,
        pair_chunk_size: int = 2,
        precision_floor: float = 1e-4,
        region_auxiliary: bool = True,
    ) -> None:
        super().__init__()
        if pair_evidence_scale < 0:
            raise ValueError("pair_evidence_scale must be non-negative")
        if pair_chunk_size < 1:
            raise ValueError("pair_chunk_size must be positive")
        if precision_floor <= 0:
            raise ValueError("precision_floor must be positive")
        self.channels = int(channels)
        self.embedding_dim = int(embedding_dim)
        self.num_modalities = int(num_modalities)
        self.region_slots = int(region_slots)
        self.region_channels = max(1, (channels + region_slots - 1) // region_slots)
        self.internal_channels = self.region_slots * self.region_channels
        self.pair_evidence_enabled = bool(pair_evidence_enabled)
        self.pair_evidence_scale = float(pair_evidence_scale)
        self.pair_chunk_size = int(pair_chunk_size)
        self.precision_floor = float(precision_floor)
        self.pair_atoms_computed = 0
        self.unary_atoms_computed = 0
        self.register_buffer(
            "pair_indices",
            torch.tensor(
                [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
                dtype=torch.long,
            ),
            persistent=False,
        )

        self.unary_projection = nn.Conv3d(
            channels, self.internal_channels, kernel_size=1, bias=False
        )
        self.unary_norm = nn.GroupNorm(
            group_count(self.internal_channels), self.internal_channels
        )
        self.unary_affine = nn.Linear(embedding_dim, self.internal_channels * 2)
        self.unary_precision = nn.Conv3d(
            self.internal_channels, self.region_slots, kernel_size=1
        )
        nn.init.xavier_uniform_(self.unary_affine.weight, gain=0.1)
        nn.init.zeros_(self.unary_affine.bias)

        pair_hidden = max(8, self.region_channels * 2)
        self.pair_input = nn.Conv3d(
            self.region_channels * 5, pair_hidden, kernel_size=1
        )
        self.pair_embedding = nn.Linear(
            embedding_dim * 2, self.region_slots * pair_hidden
        )
        self.pair_value = nn.Conv3d(
            pair_hidden, self.region_channels, kernel_size=3, padding=1
        )
        self.pair_precision = nn.Conv3d(pair_hidden, 1, kernel_size=1)

        self.prior_value = nn.Parameter(
            torch.zeros(1, self.region_slots, self.region_channels, 1, 1, 1)
        )
        self.raw_prior_precision = nn.Parameter(
            torch.zeros(1, self.region_slots, 1, 1, 1, 1)
        )
        self.state_projection = nn.Sequential(
            nn.Conv3d(self.internal_channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(group_count(channels), channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        self.residual_projection = nn.Conv3d(
            channels, channels, kernel_size=1, bias=False
        )
        self.region_aux_heads = nn.ModuleList(
            [
                nn.Conv3d(self.region_channels, 1, kernel_size=1)
                for _ in range(region_slots)
            ]
            if region_auxiliary
            else []
        )

    def encode_modality_evidence(
        self,
        feature: torch.Tensor,
        modality_embedding: torch.Tensor,
    ) -> Evidence:
        """Return value/precision/numerator for ``feature [B,C,D,H,W]``."""

        batch, _, depth, height, width = feature.shape
        value = self.unary_norm(self.unary_projection(feature))
        gamma, beta = self.unary_affine(modality_embedding).chunk(2, dim=-1)
        value = F.gelu(
            value * (1.0 + gamma[..., None, None, None]) + beta[..., None, None, None]
        ).reshape(
            batch,
            self.region_slots,
            self.region_channels,
            depth,
            height,
            width,
        )
        raw_precision = self.unary_precision(value.flatten(1, 2))
        precision = (F.softplus(raw_precision.float()) + self.precision_floor)[
            :, :, None
        ]
        numerator = precision * value.float()
        return {
            "value": value,
            "precision": precision,
            "numerator": numerator,
        }

    def encode_all_modalities(
        self,
        features: torch.Tensor,
        modality_embeddings: torch.Tensor,
    ) -> ScaleEvidenceAtomCache:
        """Compatibility alias for :meth:`precompute_evidence_atoms`."""

        return self.precompute_evidence_atoms(features, modality_embeddings)

    def precompute_evidence_atoms(
        self,
        features: torch.Tensor,
        modality_embeddings: torch.Tensor,
        pair_indices: torch.Tensor | None = None,
        retain_pair_value: bool = True,
        retain_quality_diagnostics: bool = True,
        unary_quality: torch.Tensor | None = None,
    ) -> ScaleEvidenceAtomCache:
        """Encode all unary atoms and each unordered pair exactly once.

        ``features`` is ``[B,M,C,D,H,W]``. Pair tensors are ``[B,P,R,...]``;
        disabled pair scales return ``None`` atoms and zero pair call count.
        ``pair_indices`` can restrict production training to atoms referenced by
        the current lattice queries. ``retain_pair_value=False`` keeps only the
        sufficient statistics consumed by subset construction, while
        ``retain_quality_diagnostics=False`` applies the same gate without
        retaining its full spatial diagnostic map.
        """

        batch, count = features.shape[:2]
        self.unary_atoms_computed = count
        self.pair_atoms_computed = 0
        flat = self.encode_modality_evidence(
            features.reshape(batch * count, *features.shape[2:]),
            modality_embeddings.reshape(batch * count, -1),
        )
        unary = {
            key: value.reshape(batch, count, *value.shape[1:])
            for key, value in flat.items()
        }
        quality = None
        if unary_quality is not None:
            if unary_quality.shape[:2] != (batch, count) or unary_quality.ndim != 7:
                raise ValueError("unary_quality must have shape [B,M,1,1,D,H,W]")
            if tuple(unary_quality.shape[-3:]) not in {
                tuple(features.shape[-3:]),
                (1, 1, 1),
            }:
                raise ValueError("unary_quality has an incompatible spatial shape")
            quality = unary_quality.float().clamp(0.0, 1.0)
        if pair_indices is None:
            pair_indices = torch.tensor(
                [
                    (first, second)
                    for first in range(count)
                    for second in range(first + 1, count)
                ],
                dtype=torch.long,
                device=features.device,
            ).reshape(-1, 2)
        else:
            pair_indices = pair_indices.to(device=features.device, dtype=torch.long)
            if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
                raise ValueError("pair_indices must have shape [P,2]")
        pair_value = None
        pair_strength = None
        pair_numerator = None
        pair_quality = None
        if self.pair_evidence_enabled and pair_indices.shape[0] > 0:
            pair_count = pair_indices.shape[0]
            value_chunks: list[torch.Tensor] | None = [] if retain_pair_value else None
            strength_chunks: list[torch.Tensor] = []
            numerator_chunks: list[torch.Tensor] = []
            quality_chunks: list[torch.Tensor] | None = (
                [] if quality is not None and retain_quality_diagnostics else None
            )
            for start in range(0, pair_count, self.pair_chunk_size):
                chunk_indices = pair_indices[start : start + self.pair_chunk_size]
                chunk_count = chunk_indices.shape[0]
                left = chunk_indices[:, 0]
                right = chunk_indices[:, 1]

                def flatten_pairs(
                    value: torch.Tensor,
                    indices: torch.Tensor,
                    chunk_count: int = chunk_count,
                ) -> torch.Tensor:
                    selected = value.index_select(1, indices)
                    return selected.reshape(batch * chunk_count, *selected.shape[2:])

                pair = self.encode_pair_evidence(
                    {
                        "value": flatten_pairs(unary["value"], left),
                        "precision": flatten_pairs(unary["precision"], left),
                    },
                    {
                        "value": flatten_pairs(unary["value"], right),
                        "precision": flatten_pairs(unary["precision"], right),
                    },
                    flatten_pairs(modality_embeddings, left),
                    flatten_pairs(modality_embeddings, right),
                )
                chunk_quality = None
                if quality is not None:
                    left_q = quality.index_select(1, left)
                    right_q = quality.index_select(1, right)
                    chunk_quality = torch.sqrt(
                        (left_q * right_q).clamp(min=1e-8, max=1.0)
                    )
                    flat_quality = chunk_quality.reshape(
                        batch * chunk_count, *chunk_quality.shape[2:]
                    )
                    pair["precision"] = pair["precision"] * flat_quality
                    pair["numerator"] = pair["numerator"] * flat_quality
                    if quality_chunks is not None:
                        quality_chunks.append(chunk_quality)
                if value_chunks is not None:
                    value_chunks.append(
                        pair["value"].reshape(
                            batch, chunk_count, *pair["value"].shape[1:]
                        )
                    )
                strength_chunks.append(
                    pair["precision"].reshape(
                        batch, chunk_count, *pair["precision"].shape[1:]
                    )
                )
                numerator_chunks.append(
                    pair["numerator"].reshape(
                        batch, chunk_count, *pair["numerator"].shape[1:]
                    )
                )
            if value_chunks is not None:
                pair_value = torch.cat(value_chunks, dim=1)
            pair_strength = torch.cat(strength_chunks, dim=1)
            pair_numerator = torch.cat(numerator_chunks, dim=1)
            if quality_chunks is not None:
                pair_quality = torch.cat(quality_chunks, dim=1)
            self.pair_atoms_computed = pair_count
        if quality is not None:
            unary["precision"] = unary["precision"] * quality
            unary["numerator"] = unary["numerator"] * quality
        return ScaleEvidenceAtomCache(
            unary_value=unary["value"],
            unary_strength=unary["precision"],
            unary_numerator=unary["numerator"],
            pair_value=pair_value,
            pair_strength=pair_strength,
            pair_numerator=pair_numerator,
            pair_indices=pair_indices,
            modality_embeddings=modality_embeddings,
            unary_quality=unary_quality,
            pair_quality=pair_quality,
        )

    def encode_pair_evidence(
        self,
        evidence_a: Mapping[str, torch.Tensor],
        evidence_b: Mapping[str, torch.Tensor],
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor,
    ) -> Evidence:
        """Encode an unordered pair; swapping a and b gives equal outputs."""

        value_a = evidence_a["value"].float()
        value_b = evidence_b["value"].float()
        precision_a = evidence_a["precision"].float()
        precision_b = evidence_b["precision"].float()
        batch, regions, channels, depth, height, width = value_a.shape

        symmetric = torch.cat(
            (
                value_a + value_b,
                (value_a - value_b).abs(),
                value_a * value_b,
                precision_a + precision_b,
                (precision_a - precision_b).abs(),
            ),
            dim=2,
        ).reshape(batch * regions, channels * 3 + 2, depth, height, width)
        pair_weight = self.pair_input.weight
        compressed_weight = torch.cat(
            (
                pair_weight[:, : channels * 3],
                pair_weight[:, channels * 3 : channels * 4].sum(dim=1, keepdim=True),
                pair_weight[:, channels * 4 : channels * 5].sum(dim=1, keepdim=True),
            ),
            dim=1,
        )
        embedding = torch.cat(
            (
                embedding_a + embedding_b,
                (embedding_a - embedding_b).abs(),
            ),
            dim=-1,
        )
        bias = self.pair_embedding(embedding).reshape(batch * regions, -1)
        hidden = F.gelu(
            F.conv3d(
                symmetric,
                compressed_weight,
                self.pair_input.bias,
                stride=self.pair_input.stride,
                padding=self.pair_input.padding,
                dilation=self.pair_input.dilation,
                groups=self.pair_input.groups,
            )
            + bias[..., None, None, None]
        )
        value = self.pair_value(hidden).reshape(
            batch, regions, channels, depth, height, width
        )
        precision = F.softplus(self.pair_precision(hidden).float()).reshape(
            batch, regions, 1, depth, height, width
        )
        return {
            "value": value,
            "precision": precision,
            "numerator": precision * value.float(),
        }

    def init_state(
        self,
        batch_size: int,
        spatial_shape: tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype,
        num_modalities: int | None = None,
    ) -> RegionalEvidenceState:
        """Create the learned-prior state for an empty modality set."""

        del dtype
        depth, height, width = spatial_shape
        precision = (
            F.softplus(self.raw_prior_precision.float()) + self.precision_floor
        ).expand(batch_size, -1, -1, depth, height, width)
        value = self.prior_value.float().expand(
            batch_size, -1, -1, depth, height, width
        )
        return RegionalEvidenceState(
            numerator=precision * value,
            precision=precision,
            present_mask=torch.zeros(
                batch_size,
                self.num_modalities if num_modalities is None else num_modalities,
                dtype=torch.bool,
                device=device,
            ),
        )

    @staticmethod
    def _select_evidence(
        all_evidence: Mapping[str, torch.Tensor],
        modality_index: torch.Tensor,
    ) -> Evidence:
        batch_index = torch.arange(
            modality_index.shape[0], device=modality_index.device
        )
        return {
            key: value[batch_index, modality_index]
            for key, value in all_evidence.items()
        }

    def add_modality(
        self,
        state: RegionalEvidenceState,
        modality_index: torch.Tensor | int,
        modality_evidence: Mapping[str, torch.Tensor],
        all_encoded_evidence: ScaleEvidenceAtomCache | Mapping[str, torch.Tensor],
        modality_embeddings: torch.Tensor,
    ) -> tuple[RegionalEvidenceState, dict[str, torch.Tensor]]:
        """Add unary and all newly completed unordered-pair statistics."""

        batch = state.present_mask.shape[0]
        if isinstance(modality_index, int):
            modality_index = torch.full(
                (batch,),
                modality_index,
                dtype=torch.long,
                device=state.present_mask.device,
            )
        if bool(state.present_mask.gather(1, modality_index[:, None]).any()):
            raise ValueError("Cannot add a modality already present in the state")
        batch_index = torch.arange(batch, device=state.present_mask.device)

        _ = modality_embeddings[batch_index, modality_index]

        added_unary_numerator = modality_evidence["numerator"].float()
        added_unary_strength = modality_evidence["precision"].float()
        if (
            self.pair_evidence_enabled
            and self.pair_evidence_scale > 0
            and isinstance(all_encoded_evidence, ScaleEvidenceAtomCache)
            and all_encoded_evidence.pair_numerator is not None
        ):
            pair_indices = all_encoded_evidence.pair_indices
            other = torch.where(
                pair_indices[None, :, 0] == modality_index[:, None],
                pair_indices[None, :, 1],
                pair_indices[None, :, 0],
            )
            incident = (pair_indices[None, :, 0] == modality_index[:, None]) | (
                pair_indices[None, :, 1] == modality_index[:, None]
            )
            present_other = state.present_mask.gather(1, other)
            pair_mask = (incident & present_other).float()
            pair_numerator = all_encoded_evidence.pair_numerator[batch_index]
            pair_strength = all_encoded_evidence.pair_strength[batch_index]
            pair_mask_n = pair_mask[:, :, None, None, None, None, None]
            completed_pair_numerator = (pair_mask_n * pair_numerator).sum(dim=1)
            completed_pair_strength = (pair_mask_n * pair_strength).sum(dim=1)
            added_numerator = (
                added_unary_numerator
                + self.pair_evidence_scale * completed_pair_numerator
            )
            added_strength = (
                added_unary_strength
                + self.pair_evidence_scale * completed_pair_strength
            )
        else:
            added_numerator = added_unary_numerator
            added_strength = added_unary_strength
        numerator = state.numerator.float() + added_numerator
        precision = state.strength.float() + added_strength
        present = state.present_mask.clone()
        present.scatter_(1, modality_index[:, None], True)
        subset_quality = state.subset_quality
        if (
            isinstance(all_encoded_evidence, ScaleEvidenceAtomCache)
            and all_encoded_evidence.unary_quality is not None
        ):
            added_quality = all_encoded_evidence.unary_quality[
                batch_index, modality_index
            ]
            subset_quality = (
                added_quality
                if subset_quality is None
                else torch.maximum(subset_quality, added_quality)
            )
        updated = RegionalEvidenceState(
            numerator, precision, present, subset_quality=subset_quality
        )
        relative_precision_contribution = added_strength / precision.clamp_min(1e-8)
        before = state.region_state
        after = updated.region_state
        diagnostics: dict[str, torch.Tensor] = {
            "relative_precision_contribution": relative_precision_contribution,
            "state_before": before,
            "state_after": after,
            "state_delta": after - before,
        }

        diagnostics["marginal_utility"] = relative_precision_contribution
        diagnostics["marginal_precision"] = added_strength
        diagnostics["destination_precision"] = precision
        diagnostics["marginal_numerator"] = added_numerator
        return updated, diagnostics

    def build_subset_state(
        self,
        all_encoded_evidence: ScaleEvidenceAtomCache | Mapping[str, torch.Tensor],
        modality_embeddings: torch.Tensor,
        subset_mask: torch.Tensor,
    ) -> tuple[RegionalEvidenceState, dict[str, torch.Tensor]]:
        """Build one subset, or ``[B,Q,M]`` subsets, from cached atoms."""

        if subset_mask.ndim == 2:
            state, diagnostics = self.build_subset_states(
                all_encoded_evidence, modality_embeddings, subset_mask[:, None]
            )
            return RegionalEvidenceState(
                state.numerator[:, 0],
                state.precision[:, 0],
                state.present_mask[:, 0],
                subset_quality=None
                if state.subset_quality is None
                else state.subset_quality[:, 0],
            ), diagnostics
        state, diagnostics = self.build_subset_states(
            all_encoded_evidence, modality_embeddings, subset_mask
        )
        return state, diagnostics

    @staticmethod
    def _as_cache(
        evidence: ScaleEvidenceAtomCache | Mapping[str, torch.Tensor],
    ) -> ScaleEvidenceAtomCache:
        if isinstance(evidence, ScaleEvidenceAtomCache):
            return evidence
        value = evidence["value"]
        count = value.shape[1]
        pairs = torch.tensor(
            [(i, j) for i in range(count) for j in range(i + 1, count)],
            dtype=torch.long,
            device=value.device,
        )
        return ScaleEvidenceAtomCache(
            value,
            evidence["precision"],
            evidence["numerator"],
            None,
            None,
            None,
            pairs,
            torch.zeros(
                value.shape[0], count, 1, device=value.device, dtype=value.dtype
            ),
        )

    def build_subset_states(
        self,
        all_encoded_evidence: ScaleEvidenceAtomCache | Mapping[str, torch.Tensor],
        modality_embeddings: torch.Tensor,
        subset_masks: torch.Tensor,
        return_diagnostics: bool = True,
    ) -> tuple[RegionalEvidenceState, dict[str, torch.Tensor]]:
        """Vectorized construction of all ``[B,Q,M]`` subset states."""

        del modality_embeddings
        cache = self._as_cache(all_encoded_evidence)
        if subset_masks.ndim != 3:
            raise ValueError("subset_masks must have shape [B,Q,M]")
        if subset_masks.shape[0] != cache.unary_numerator.shape[0]:
            raise ValueError("subset mask and evidence cache batch sizes differ")
        if subset_masks.shape[2] != cache.unary_numerator.shape[1]:
            raise ValueError("subset mask and evidence cache modality counts differ")
        mask = subset_masks.to(cache.unary_numerator.dtype)
        batch, queries = mask.shape[:2]
        unary_numerator = torch.einsum(
            "bqm,bmk->bqk",
            mask,
            cache.unary_numerator.reshape(
                cache.unary_numerator.shape[0], cache.unary_numerator.shape[1], -1
            ),
        ).reshape(batch, queries, *cache.unary_numerator.shape[2:])
        unary_strength = torch.einsum(
            "bqm,bmk->bqk",
            mask,
            cache.unary_strength.reshape(
                cache.unary_strength.shape[0], cache.unary_strength.shape[1], -1
            ),
        ).reshape(batch, queries, *cache.unary_strength.shape[2:])
        prior_precision = (
            F.softplus(self.raw_prior_precision.float()) + self.precision_floor
        ).expand(batch, -1, -1, *cache.unary_strength.shape[-3:])
        prior_value = self.prior_value.float().expand(
            batch, -1, -1, *cache.unary_numerator.shape[-3:]
        )
        prior_numerator = (prior_precision * prior_value)[:, None]
        if return_diagnostics:
            numerator = prior_numerator + unary_numerator
            strength = prior_precision[:, None] + unary_strength
        else:
            numerator = unary_numerator
            numerator.add_(prior_numerator)
            strength = unary_strength
            strength.add_(prior_precision[:, None])
        if cache.pair_numerator is not None and self.pair_evidence_enabled:
            pair_mask = (
                mask[:, :, cache.pair_indices[:, 0]]
                * mask[:, :, cache.pair_indices[:, 1]]
            )
            pair_numerator = torch.einsum(
                "bqp,bpk->bqk",
                pair_mask,
                cache.pair_numerator.reshape(
                    cache.pair_numerator.shape[0], cache.pair_numerator.shape[1], -1
                ),
            ).reshape(batch, queries, *cache.pair_numerator.shape[2:])
            pair_strength = torch.einsum(
                "bqp,bpk->bqk",
                pair_mask,
                cache.pair_strength.reshape(
                    cache.pair_strength.shape[0], cache.pair_strength.shape[1], -1
                ),
            ).reshape(batch, queries, *cache.pair_strength.shape[2:])
            numerator.add_(pair_numerator, alpha=self.pair_evidence_scale)
            strength.add_(pair_strength, alpha=self.pair_evidence_scale)
        if return_diagnostics:
            if cache.pair_numerator is None or not self.pair_evidence_enabled:
                pair_numerator = torch.zeros_like(unary_numerator)
                pair_strength = torch.zeros_like(unary_strength)
            diagnostics = {
                "subset_unary_numerator": unary_numerator,
                "subset_unary_strength": unary_strength,
                "subset_pair_numerator": pair_numerator,
                "subset_pair_strength": pair_strength,
            }
        else:
            diagnostics = {}
        subset_quality = None
        if cache.unary_quality is not None:
            q = cache.unary_quality[:, None]
            q_mask = subset_masks[:, :, :, None, None, None, None, None].bool()
            subset_quality = q.expand(-1, subset_masks.shape[1], -1, -1, -1, -1, -1, -1)
            subset_quality = subset_quality.masked_fill(~q_mask, 0.0).amax(dim=2)
        return RegionalEvidenceState(
            numerator, strength, subset_masks, subset_quality=subset_quality
        ), diagnostics

    def build_subset_state_reference_loop(
        self,
        cache: ScaleEvidenceAtomCache,
        subset_masks: torch.Tensor,
    ) -> RegionalEvidenceState:
        """Reference subset builder used only by numerical equivalence tests."""

        states: list[RegionalEvidenceState] = []
        for query in range(subset_masks.shape[1]):
            per_sample: list[RegionalEvidenceState] = []
            for batch_index in range(subset_masks.shape[0]):
                local = ScaleEvidenceAtomCache(
                    cache.unary_value[batch_index : batch_index + 1],
                    cache.unary_strength[batch_index : batch_index + 1],
                    cache.unary_numerator[batch_index : batch_index + 1],
                    None
                    if cache.pair_value is None
                    else cache.pair_value[batch_index : batch_index + 1],
                    None
                    if cache.pair_strength is None
                    else cache.pair_strength[batch_index : batch_index + 1],
                    None
                    if cache.pair_numerator is None
                    else cache.pair_numerator[batch_index : batch_index + 1],
                    cache.pair_indices,
                    cache.modality_embeddings[batch_index : batch_index + 1],
                    None
                    if cache.unary_quality is None
                    else cache.unary_quality[batch_index : batch_index + 1],
                )
                state = self.init_state(
                    1,
                    tuple(cache.unary_value.shape[-3:]),
                    cache.unary_value.device,
                    cache.unary_value.dtype,
                    cache.unary_value.shape[1],
                )
                for modality in torch.where(subset_masks[batch_index, query])[
                    0
                ].tolist():
                    selected = self._select_evidence(
                        local,
                        torch.tensor(
                            [modality],
                            dtype=torch.long,
                            device=cache.unary_value.device,
                        ),
                    )
                    state, _ = self.add_modality(
                        state,
                        modality,
                        selected,
                        local,
                        local.modality_embeddings,
                    )
                per_sample.append(state)
            states.append(
                RegionalEvidenceState(
                    torch.cat([state.numerator for state in per_sample]),
                    torch.cat([state.precision for state in per_sample]),
                    torch.cat([state.present_mask for state in per_sample]),
                    subset_quality=(
                        None
                        if per_sample[0].subset_quality is None
                        else torch.cat([state.subset_quality for state in per_sample])
                    ),
                )
            )
        return RegionalEvidenceState(
            torch.stack([state.numerator for state in states], dim=1),
            torch.stack([state.precision for state in states], dim=1),
            subset_masks,
            subset_quality=(
                None
                if states[0].subset_quality is None
                else torch.stack([state.subset_quality for state in states], dim=1)
            ),
        )

    def build_unary_only_states(
        self,
        all_encoded_evidence: ScaleEvidenceAtomCache | Mapping[str, torch.Tensor],
    ) -> RegionalEvidenceState:
        """Build one independent unary-only state per encoded modality.

        The returned tensors have a modality axis ``[B,M,R,...]`` and contain
        only the learned prior plus the selected unary atom. Pair sufficient
        statistics are deliberately not read, even when they are present in
        the shared cache.
        """

        cache = self._as_cache(all_encoded_evidence)
        batch, modalities = cache.unary_numerator.shape[:2]
        prior_strength = (
            F.softplus(self.raw_prior_precision.float()) + self.precision_floor
        ).expand(batch, -1, -1, *cache.unary_strength.shape[-3:])
        prior_value = self.prior_value.float().expand(
            batch, -1, -1, *cache.unary_numerator.shape[-3:]
        )
        numerator = prior_strength[:, None] * prior_value[:, None]
        numerator = numerator + cache.unary_numerator
        strength = prior_strength[:, None] + cache.unary_strength
        present_mask = torch.eye(
            modalities,
            dtype=torch.bool,
            device=cache.unary_numerator.device,
        )[None].expand(batch, -1, -1)
        return RegionalEvidenceState(
            numerator,
            strength,
            present_mask,
            subset_quality=cache.unary_quality,
        )

    def render_state(
        self,
        state: RegionalEvidenceState,
        features: torch.Tensor | None = None,
        *,
        mean_feature: torch.Tensor | None = None,
        modality_quality: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Project a state to a decoder skip."""

        region_state = state.region_state
        if state.subset_quality is not None:
            prior = self.prior_value.float().expand_as(region_state)
            interpolated = prior + state.subset_quality * (region_state - prior)

            region_state = torch.where(
                state.subset_quality == 1, region_state, interpolated
            )
        state_branch = self.state_projection(region_state.flatten(1, 2))
        if mean_feature is None:
            if features is None:
                raise ValueError("features or mean_feature must be provided")
            mask = state.present_mask[:, :, None, None, None, None].to(features.dtype)
            weighted = features * mask
            if modality_quality is not None:
                if modality_quality.ndim == 7:
                    modality_quality = modality_quality.squeeze(3)
                weighted = weighted * modality_quality.to(features.dtype)
            mean_feature = weighted.sum(dim=1)
            mean_feature = mean_feature / mask.sum(dim=1).clamp_min(1.0)
        elif features is not None:
            raise ValueError("Pass features or mean_feature, not both")
        residual_branch = self.residual_projection(mean_feature)

        fused = state_branch.add_(residual_branch)
        return {
            "fused": fused,
            "region_state": region_state,
            "precision": state.precision,
            "numerator": state.numerator,
        }

    def region_auxiliary_logits(self, region_state: torch.Tensor) -> torch.Tensor:
        """Predict each region only from its matching slot, yielding ``[B,R,D,H,W]``."""

        if not self.region_aux_heads:
            raise RuntimeError("Region auxiliary heads are disabled at this scale")
        return torch.cat(
            [
                head(region_state[:, index])
                for index, head in enumerate(self.region_aux_heads)
            ],
            dim=1,
        )

    def forward(
        self,
        features: torch.Tensor,
        modality_embeddings: torch.Tensor,
        subset_mask: torch.Tensor,
        all_encoded_evidence: Evidence | None = None,
    ) -> dict[str, torch.Tensor | RegionalEvidenceState]:
        evidence = (
            self.encode_all_modalities(features, modality_embeddings)
            if all_encoded_evidence is None
            else all_encoded_evidence
        )
        state, _ = self.build_subset_state(evidence, modality_embeddings, subset_mask)
        rendered = self.render_state(
            state,
            features,
            modality_quality=(
                evidence.unary_quality
                if isinstance(evidence, ScaleEvidenceAtomCache)
                else None
            ),
        )
        return {**rendered, "evidence_state": state}
