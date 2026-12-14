from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from ..lattice import EDGE_QUERY_ORDER, validate_lattice_masks
from ..losses import predicted_conditional_synergy_from_signed_impact
from .blocks import UpBlock, group_count
from .composable import (
    ComposableRegionalEvidenceLattice,
    MultiScaleEvidenceAtomCache,
    RegionalEvidenceState,
    ScaleEvidenceAtomCache,
)
from .encoder import SharedModalityEncoder
from .operator import ResidualBottleneck


class SharedEdgeImpactHead(nn.Sequential):
    """One lightweight, linear-output head shared by every lattice edge.

    The last layer intentionally has no sigmoid/softplus/ReLU: a conditional
    risk gain may be positive, negative, or close to zero.  The class is a
    ``Sequential`` so callers can inspect or initialise the final linear layer
    directly in small diagnostic tests.
    """

    def __init__(self, input_dim: int, output_dim: int = 3) -> None:
        hidden = max(32, min(256, int(input_dim)))
        super().__init__(
            nn.Linear(int(input_dim), hidden),
            nn.GELU(),
            nn.Linear(hidden, int(output_dim)),
        )


class UnaryAcquisitionQualityHead(nn.Module):
    """Predict acquisition quality from one modality feature and its identity."""

    def __init__(self, channels: int, embedding_dim: int, spatial: bool) -> None:
        super().__init__()
        hidden = max(8, channels // 4)
        self.spatial = bool(spatial)
        self.feature = nn.Sequential(
            nn.Conv3d(channels, hidden, 1, bias=False),
            nn.GroupNorm(group_count(hidden), hidden),
            nn.GELU(),
        )
        self.embedding = nn.Linear(embedding_dim, hidden)
        self.output = nn.Conv3d(hidden, 1, 1)

    def forward(self, feature: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if not self.spatial:
            feature = torch.nn.functional.adaptive_avg_pool3d(feature, 1)
        hidden = self.feature(feature)
        hidden = hidden + self.embedding(embedding)[..., None, None, None]
        return torch.sigmoid(self.output(torch.nn.functional.gelu(hidden)).float())


class PrecisionConfidenceHead(nn.Module):
    """Monotone case-region confidence calibrator."""

    def __init__(self, num_regions: int) -> None:
        super().__init__()
        self.raw_a = nn.Parameter(torch.zeros(num_regions))
        self.bias = nn.Parameter(torch.zeros(num_regions))

    @property
    def positive_slope(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_a)

    def forward(self, log_precision_summary: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            self.positive_slope * log_precision_summary.float() + self.bias
        )


class EviSetOp(nn.Module):
    """Region-aware composable evidence segmenter.

    The streamlined model intentionally exposes one architecture only. Every
    modality is encoded once, unary and unordered-pair evidence atoms are
    cached, and arbitrary modality subsets are assembled by additive
    sufficient statistics before a shared 3D decoder.
    """

    architecture_version = "composable_regional_v2"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = SharedModalityEncoder(
            len(config.modalities),
            config.base_channels,
            config.embedding_dim,
            config.encoder_blocks,
            config.dropout,
            config.gradient_checkpointing,
        )
        channels = self.encoder.channels
        self.fusions = nn.ModuleList(
            [
                ComposableRegionalEvidenceLattice(
                    channel,
                    config.embedding_dim,
                    len(config.modalities),
                    config.region_slots,
                    scale in config.pair_evidence_scales,
                    config.pair_evidence_scale,
                    config.pair_chunk_size,
                    config.precision_floor,
                    scale >= 2,
                )
                for scale, channel in enumerate(channels)
            ]
        )
        self.bottleneck_input = nn.Sequential(
            nn.GroupNorm(group_count(channels[3]), channels[3]),
            nn.GELU(),
            nn.Conv3d(channels[3], config.bottleneck_channels, 1, bias=False),
        )
        self.bottleneck = ResidualBottleneck(
            config.bottleneck_channels, config.bottleneck_blocks, config.dropout
        )
        self.up3 = UpBlock(
            config.bottleneck_channels, channels[2], channels[2], config.dropout
        )
        self.up2 = UpBlock(channels[2], channels[1], channels[1], config.dropout)
        self.up1 = UpBlock(channels[1], channels[0], channels[0], config.dropout)
        self.segmentation_head = nn.Conv3d(channels[0], config.num_regions, 1)

        self._impact_scales = tuple(int(scale) for scale in config.impact_scales)
        self._impact_summary_dim = (
            sum(
                3
                * self.fusions[scale].region_slots
                * self.fusions[scale].region_channels
                + self.fusions[scale].region_slots
                for scale in self._impact_scales
            )
            + config.embedding_dim
            + 1
        )
        if config.signed_impact_head:
            self.shared_edge_impact_head = SharedEdgeImpactHead(
                self._impact_summary_dim, config.num_regions
            )
        if config.quality_reliability_gate:
            self.quality_heads = nn.ModuleDict(
                {
                    str(scale): UnaryAcquisitionQualityHead(
                        channels[scale],
                        config.embedding_dim,
                        config.spatial_reliability_gate,
                    )
                    for scale in config.quality_gate_scales
                }
            )
        if config.precision_calibration:
            self.precision_confidence_head = PrecisionConfidenceHead(config.num_regions)

    @property
    def confidence_head(self) -> PrecisionConfidenceHead | None:
        return getattr(self, "precision_confidence_head", None)

    @staticmethod
    def _log_precision_summary(
        strength: torch.Tensor,
        maximum: float,
        precision_backprop: bool = False,
    ) -> torch.Tensor:
        if maximum <= 0:
            raise ValueError("calibration_log_precision_max must be positive")

        source = strength if precision_backprop else strength.detach()

        return (
            torch.log1p(source.float().clamp_min(0.0))
            .clamp_max(float(maximum))
            .mean(dim=(-3, -2, -1))
            .squeeze(-1)
        )

    def _confidence_from_summaries(
        self,
        summaries: list[torch.Tensor],
        precision_backprop: bool,
    ) -> torch.Tensor | None:
        head = self.confidence_head
        if head is None:
            return None
        if not summaries:
            raise ValueError("no configured precision scale was summarized")
        summary = torch.stack(summaries, dim=0).mean(dim=0)
        if not precision_backprop:
            summary = summary.detach()
        return head(summary)

    def _quality_for_scale(
        self, scale: int, feature: torch.Tensor, embedding: torch.Tensor
    ) -> torch.Tensor | None:
        heads = getattr(self, "quality_heads", None)
        if heads is None or str(scale) not in heads:
            return None
        batch, modalities = feature.shape[:2]
        quality = heads[str(scale)](
            feature.reshape(batch * modalities, *feature.shape[2:]),
            embedding.reshape(batch * modalities, -1),
        )
        return quality.reshape(batch, modalities, 1, *quality.shape[-3:])

    @property
    def signed_impact_head(self) -> SharedEdgeImpactHead | None:
        """Compatibility/discovery alias for the optional shared head."""

        return getattr(self, "shared_edge_impact_head", None)

    @staticmethod
    def _pooled_summary(value: torch.Tensor) -> torch.Tensor:
        """Pool all spatial dimensions, retaining only leading feature axes."""

        if value.ndim < 4:
            raise ValueError(
                "an evidence summary tensor must have 3 spatial dimensions"
            )
        pooled = value.float().mean(dim=tuple(range(value.ndim - 3, value.ndim)))
        return torch.nan_to_num(pooled).flatten(start_dim=1)

    @staticmethod
    def _pooled_completed_pair_atoms(
        fusion: ComposableRegionalEvidenceLattice,
        cache: ScaleEvidenceAtomCache,
        source_mask: torch.Tensor,
        added: torch.Tensor,
        pooled_pair_atoms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool pair atoms completed by ``added`` without retaining maps."""

        pair_numerator = getattr(cache, "pair_numerator", None)
        pair_strength = getattr(cache, "pair_strength", None)
        batch, regions, channels = (
            cache.unary_numerator.shape[0],
            cache.unary_numerator.shape[2],
            cache.unary_numerator.shape[3],
        )
        if pair_numerator is None or pair_strength is None:
            return cache.unary_numerator.new_zeros(
                batch, regions * channels, dtype=torch.float32
            )

        pair_indices = cache.pair_indices
        incident = (pair_indices[None, :, 0] == added[:, None]) | (
            pair_indices[None, :, 1] == added[:, None]
        )
        other = torch.where(
            pair_indices[None, :, 0] == added[:, None],
            pair_indices[None, :, 1],
            pair_indices[None, :, 0],
        )
        present_other = source_mask.gather(1, other)
        selected = (incident & present_other).to(dtype=torch.float32)

        pooled_atoms = (
            pair_numerator.float().mean(dim=(-3, -2, -1))
            if pooled_pair_atoms is None
            else pooled_pair_atoms
        )
        completed = (selected[:, :, None, None] * pooled_atoms).sum(
            dim=1
        ) * fusion.pair_evidence_scale
        return torch.nan_to_num(completed).flatten(start_dim=1)

    def build_edge_summary(
        self,
        encoded: dict[str, Any],
        lattice_masks: torch.Tensor,
        lattice_add_i: torch.Tensor | int | None = None,
        lattice_add_j: torch.Tensor | int | None = None,
        states_by_scale: Sequence[RegionalEvidenceState]
        | Mapping[int, RegionalEvidenceState]
        | None = None,
    ) -> torch.Tensor:
        """Construct compact ``[B,4,D]`` summaries for conditional edges.

        Across each selected scale the concatenated fields are, in order:
        pooled source region state, pooled ``log1p`` source strength, pooled
        added unary atom, and pooled newly completed pair atoms.  The added
        modality embedding and source subset cardinality are appended once per
        edge.  No spatial tensor is returned or cached by this method.
        """

        if self.signed_impact_head is None:
            raise RuntimeError("signed impact head is disabled in ModelConfig")
        add_i, add_j = validate_lattice_masks(
            lattice_masks, lattice_add_i, lattice_add_j
        )
        masks = lattice_masks.bool()
        batch = masks.shape[0]
        if states_by_scale is None:
            impact_states: dict[int, RegionalEvidenceState] = {}

            for scale in self._impact_scales:
                fusion = self.fusions[scale]
                assert isinstance(fusion, ComposableRegionalEvidenceLattice)
                state, _ = fusion.build_subset_states(
                    encoded["evidence"][scale],
                    encoded["modality_embedding"],
                    masks,
                    return_diagnostics=False,
                )
                impact_states[scale] = state
            states_by_scale = impact_states
        elif not isinstance(states_by_scale, Mapping) and len(states_by_scale) != len(
            self.fusions
        ):
            raise ValueError("states_by_scale must contain one state per encoder scale")

        per_edge_parts: list[list[torch.Tensor]] = [[] for _ in EDGE_QUERY_ORDER]
        batch_index = torch.arange(batch, device=masks.device)
        for scale in self._impact_scales:
            fusion = self.fusions[scale]
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            cache = encoded["evidence"][scale]
            state = states_by_scale[scale]
            all_region_states = state.region_state
            pooled_pair_atoms = (
                None
                if cache.pair_numerator is None
                else cache.pair_numerator.float().mean(dim=(-3, -2, -1))
            )
            for edge_index, (source_query, _destination_query) in enumerate(
                EDGE_QUERY_ORDER
            ):
                added = add_i if edge_index in (0, 3) else add_j
                source_mask = masks[:, source_query]
                source_state = all_region_states[:, source_query]
                source_strength = state.strength[:, source_query]
                unary_value = cache.unary_value[batch_index, added]
                pair_atoms = self._pooled_completed_pair_atoms(
                    fusion, cache, source_mask, added, pooled_pair_atoms
                )
                per_edge_parts[edge_index].extend(
                    (
                        self._pooled_summary(source_state),
                        self._pooled_summary(
                            torch.log1p(source_strength.float().clamp_min(0.0))
                        ),
                        self._pooled_summary(unary_value),
                        pair_atoms,
                    )
                )
        edge_summaries: list[torch.Tensor] = []
        embeddings = encoded["modality_embedding"]
        for edge_index, (source_query, _destination_query) in enumerate(
            EDGE_QUERY_ORDER
        ):
            added = add_i if edge_index in (0, 3) else add_j
            embedding = embeddings[batch_index, added].float()
            cardinality = masks[:, source_query].sum(dim=1, keepdim=True).float()
            edge_summaries.append(
                torch.cat((*per_edge_parts[edge_index], embedding, cardinality), dim=1)
            )
        summary = torch.stack(edge_summaries, dim=1)
        if summary.shape != (batch, len(EDGE_QUERY_ORDER), self._impact_summary_dim):
            raise RuntimeError(
                "constructed edge summary has unexpected shape "
                f"{tuple(summary.shape)} != {(batch, len(EDGE_QUERY_ORDER), self._impact_summary_dim)}"
            )
        return torch.nan_to_num(summary)

    def compute_signed_impact(
        self,
        encoded: dict[str, Any],
        lattice_masks: torch.Tensor,
        lattice_add_i: torch.Tensor | int | None = None,
        lattice_add_j: torch.Tensor | int | None = None,
        states_by_scale: Sequence[RegionalEvidenceState]
        | Mapping[int, RegionalEvidenceState]
        | None = None,
    ) -> torch.Tensor:
        """Predict conditional signed risk impact for the four lattice edges."""

        head = self.signed_impact_head
        if head is None:
            raise RuntimeError("signed impact head is disabled in ModelConfig")
        if self.config.impact_backprop_to_evidence:
            summary = self.build_edge_summary(
                encoded,
                lattice_masks,
                lattice_add_i,
                lattice_add_j,
                states_by_scale,
            )
        else:
            with torch.no_grad():
                summary = self.build_edge_summary(
                    encoded,
                    lattice_masks,
                    lattice_add_i,
                    lattice_add_j,
                    states_by_scale,
                )

        prediction = torch.stack(
            [head(summary[:, edge]) for edge in range(len(EDGE_QUERY_ORDER))],
            dim=1,
        )
        return prediction.float()

    def build_single_edge_summary(
        self,
        encoded: dict[str, Any],
        source_mask: torch.Tensor,
        added_modality: torch.Tensor | int,
    ) -> torch.Tensor:
        """Build the same compact summary for one arbitrary directed edge."""

        if self.signed_impact_head is None:
            raise RuntimeError("signed impact head is disabled in ModelConfig")
        if source_mask.ndim != 2:
            raise ValueError("source_mask must have shape [B,M]")
        batch, modalities = source_mask.shape
        if isinstance(added_modality, int):
            added = torch.full(
                (batch,),
                added_modality,
                dtype=torch.long,
                device=source_mask.device,
            )
        else:
            added = added_modality.to(device=source_mask.device, dtype=torch.long)
        if added.ndim == 0:
            added = added.expand(batch)
        if added.shape != (batch,):
            raise ValueError("added_modality must be scalar or long [B]")
        if bool(((added < 0) | (added >= modalities)).any()):
            raise ValueError("added_modality contains an invalid index")
        if bool(source_mask.bool().gather(1, added[:, None]).any()):
            raise ValueError("cannot add a modality already present in source_mask")

        parts: list[torch.Tensor] = []
        batch_index = torch.arange(batch, device=source_mask.device)
        for scale in self._impact_scales:
            fusion = self.fusions[scale]
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            cache = encoded["evidence"][scale]
            source_state, _ = fusion.build_subset_state(
                cache,
                encoded["modality_embedding"],
                source_mask.bool(),
            )
            parts.extend(
                (
                    self._pooled_summary(source_state.region_state),
                    self._pooled_summary(
                        torch.log1p(source_state.strength.float().clamp_min(0.0))
                    ),
                    self._pooled_summary(cache.unary_value[batch_index, added]),
                    self._pooled_completed_pair_atoms(
                        fusion, cache, source_mask.bool(), added
                    ),
                )
            )
        parts.extend(
            (
                encoded["modality_embedding"][batch_index, added].float(),
                source_mask.sum(dim=1, keepdim=True).float(),
            )
        )
        summary = torch.nan_to_num(torch.cat(parts, dim=1))
        if summary.shape != (batch, self._impact_summary_dim):
            raise RuntimeError("single-edge summary has an unexpected shape")
        return summary

    def compute_single_edge_signed_impact(
        self,
        encoded: dict[str, Any],
        source_mask: torch.Tensor,
        added_modality: torch.Tensor | int,
    ) -> torch.Tensor:
        """Return conditional signed impact ``[B,3]`` for one edge."""

        head = self.signed_impact_head
        if head is None:
            raise RuntimeError("signed impact head is disabled in ModelConfig")
        summary = self.build_single_edge_summary(encoded, source_mask, added_modality)
        if not self.config.impact_backprop_to_evidence:
            summary = summary.detach()
        return head(summary).float()

    def _region_output(
        self, raw_logits: torch.Tensor, channel_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.hierarchical_head:
            return raw_logits, torch.sigmoid(raw_logits.float())
        wt_raw, tc_raw, et_raw = raw_logits.float().unbind(dim=channel_dim)
        wt = torch.sigmoid(wt_raw)
        tc = wt * torch.sigmoid(tc_raw)
        et = tc * torch.sigmoid(et_raw)
        probability = torch.stack((wt, tc, et), dim=channel_dim)
        return torch.logit(probability.clamp(1e-6, 1 - 1e-6)), probability

    def _run_checkpointed(
        self, module: nn.Module, *inputs: torch.Tensor
    ) -> torch.Tensor:
        if self.config.gradient_checkpointing and self.training:
            return checkpoint(
                module,
                *inputs,
                use_reentrant=True,
                preserve_rng_state=self.config.dropout > 0,
            )
        return module(*inputs)

    def _decode_fused(self, fused: list[torch.Tensor]) -> torch.Tensor:
        x = self.bottleneck_input(fused[3])
        x = self._run_checkpointed(self.bottleneck, x)
        x = self._run_checkpointed(self.up3, x, fused[2])
        x = self._run_checkpointed(self.up2, x, fused[1])
        return self._run_checkpointed(self.up1, x, fused[0])

    def encode_modalities(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        pair_indices: torch.Tensor | None = None,
        retain_pair_value: bool = True,
    ) -> dict[str, Any]:
        """Encode supplied modalities and cache all evidence atoms once."""

        features, embedding = self.encoder(images, modality_ids)
        evidence = []
        quality_predictions: dict[int, torch.Tensor] = {}
        for scale, (fusion, feature) in enumerate(zip(self.fusions, features)):
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            quality = self._quality_for_scale(scale, feature, embedding)
            if quality is not None:
                quality_predictions[scale] = quality
            evidence.append(
                fusion.precompute_evidence_atoms(
                    feature,
                    embedding,
                    pair_indices=pair_indices,
                    retain_pair_value=retain_pair_value,
                    retain_quality_diagnostics=retain_pair_value,
                    unary_quality=None if quality is None else quality[:, :, :, None],
                )
            )
        return {
            "features": features,
            "modality_embedding": embedding,
            "modality_ids": modality_ids,
            "evidence": MultiScaleEvidenceAtomCache(evidence),
            "quality_predictions": quality_predictions,
        }

    def encode_modalities_for_impact(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        pair_indices: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Encode only scale-2/3 evidence required by the diagnostic head."""

        if self.signed_impact_head is None:
            raise RuntimeError("signed impact head is disabled in ModelConfig")
        features, embedding = self.encoder(images, modality_ids)
        evidence: dict[int, ScaleEvidenceAtomCache] = {}
        for scale in self._impact_scales:
            fusion = self.fusions[scale]
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            quality = self._quality_for_scale(scale, features[scale], embedding)
            evidence[scale] = fusion.precompute_evidence_atoms(
                features[scale],
                embedding,
                pair_indices=pair_indices,
                retain_pair_value=False,
                retain_quality_diagnostics=False,
                unary_quality=None if quality is None else quality[:, :, :, None],
            )
        return {
            "features": features,
            "modality_embedding": embedding,
            "modality_ids": modality_ids,
            "evidence": evidence,
        }

    def decode_subset(
        self,
        encoded: dict[str, Any],
        subset_mask: torch.Tensor,
        *,
        calibration_scales: Sequence[int] = (2, 3),
        calibration_log_precision_max: float = 12.0,
        calibration_precision_backprop: bool = False,
    ) -> dict[str, Any]:
        """Fuse and decode one arbitrary subset without rerunning the encoder."""

        rendered = []
        states = []
        confidence_summaries: list[torch.Tensor] = []
        for scale, (fusion, features) in enumerate(
            zip(self.fusions, encoded["features"])
        ):
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            state, _ = fusion.build_subset_state(
                encoded["evidence"][scale],
                encoded["modality_embedding"],
                subset_mask,
            )
            states.append(state)
            if self.confidence_head is not None and scale in calibration_scales:
                confidence_summaries.append(
                    self._log_precision_summary(
                        state.strength,
                        calibration_log_precision_max,
                        calibration_precision_backprop,
                    )
                )
            rendered.append(
                fusion.render_state(
                    state,
                    features,
                    modality_quality=encoded["evidence"][scale].unary_quality,
                )
            )
        decoded = self._decode_fused([item["fused"] for item in rendered])
        raw = self.segmentation_head(decoded)
        logits, probabilities = self._region_output(raw, 1)
        result = {
            "logits": logits,
            "probabilities": probabilities,
            "region_states": [item["region_state"] for item in rendered],
            "evidence_states": states,
        }
        if encoded.get("quality_predictions"):
            result["quality_predictions"] = encoded["quality_predictions"]
        confidence = (
            self._confidence_from_summaries(
                confidence_summaries, calibration_precision_backprop
            )
            if self.confidence_head is not None
            else None
        )
        if confidence is not None:
            result["confidence"] = confidence
        return result

    def forward(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        set_mask: torch.Tensor,
    ) -> dict[str, Any]:
        if bool((set_mask.sum(1) == 0).any()):
            raise ValueError("Every sample must contain at least one modality")
        return self.decode_subset(
            self.encode_modalities(images, modality_ids), set_mask
        )

    @staticmethod
    def _state_error(
        first: RegionalEvidenceState, second: RegionalEvidenceState
    ) -> torch.Tensor:
        return torch.stack(
            (
                (first.numerator - second.numerator).abs().max(),
                (first.precision - second.precision).abs().max(),
                (first.region_state - second.region_state).abs().max(),
            )
        ).max()

    def add_modality_to_subset(
        self,
        encoded: dict[str, Any],
        source_mask: torch.Tensor,
        added_modality: torch.Tensor | int,
    ) -> dict[str, Any]:
        """Increment one cached subset and verify it against direct assembly."""

        batch = source_mask.shape[0]
        if isinstance(added_modality, int):
            added = torch.full(
                (batch,),
                added_modality,
                dtype=torch.long,
                device=source_mask.device,
            )
        else:
            added = added_modality
        destination_mask = source_mask.clone()
        destination_mask.scatter_(1, added[:, None], True)
        rendered = []
        diagnostics = []
        errors = []
        confidence_summaries: list[torch.Tensor] = []
        for scale, fusion in enumerate(self.fusions):
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            evidence = encoded["evidence"][scale]
            source, _ = fusion.build_subset_state(
                evidence, encoded["modality_embedding"], source_mask
            )
            selected = fusion._select_evidence(evidence, added)
            incremental, diagnostic = fusion.add_modality(
                source,
                added,
                selected,
                evidence,
                encoded["modality_embedding"],
            )
            direct, _ = fusion.build_subset_state(
                evidence, encoded["modality_embedding"], destination_mask
            )
            if self.confidence_head is not None and scale in (2, 3):
                confidence_summaries.append(
                    self._log_precision_summary(incremental.strength, 12.0, False)
                )
            rendered.append(
                fusion.render_state(
                    incremental,
                    encoded["features"][scale],
                    modality_quality=evidence.unary_quality,
                )
            )
            diagnostics.append(diagnostic)
            errors.append(self._state_error(incremental, direct))
        decoded = self._decode_fused([item["fused"] for item in rendered])
        raw = self.segmentation_head(decoded)
        logits, probabilities = self._region_output(raw, 1)
        relative_precision_contribution = [
            item["relative_precision_contribution"] for item in diagnostics
        ]
        result = {
            "logits": logits,
            "probabilities": probabilities,
            "region_states": [item["region_state"] for item in rendered],
            "edge_diagnostics": diagnostics,
            "relative_precision_contribution": relative_precision_contribution,
            "direct_incremental_errors": torch.stack(errors),
            "destination_mask": destination_mask,
        }

        result["marginal_utility"] = relative_precision_contribution
        confidence = (
            self._confidence_from_summaries(confidence_summaries, False)
            if self.confidence_head is not None
            else None
        )
        if confidence is not None:
            result["confidence"] = confidence
        return result

    def decode_subsets(
        self,
        encoded: dict[str, Any],
        lattice_masks: torch.Tensor,
        include_region_aux: bool = True,
        include_unary_aux: bool = False,
        retain_diagnostics: bool = True,
        return_probabilities: bool = True,
        *,
        include_signed_impact: bool | None = None,
        lattice_add_i: torch.Tensor | int | None = None,
        lattice_add_j: torch.Tensor | int | None = None,
        calibration_scales: Sequence[int] = (2, 3),
        calibration_log_precision_max: float = 12.0,
        calibration_precision_backprop: bool = False,
    ) -> dict[str, Any]:
        """Decode several subset queries from one shared evidence cache."""

        batch, queries, _ = lattice_masks.shape
        if include_signed_impact is None:
            include_signed_impact = bool(
                self.config.signed_impact_head
                and (lattice_add_i is not None or lattice_add_j is not None)
            )
        if include_signed_impact and not self.config.signed_impact_head:
            raise ValueError(
                "include_signed_impact=True requires ModelConfig.signed_impact_head"
            )
        need_states_for_impact = bool(include_signed_impact)
        if need_states_for_impact:
            lattice_add_i, lattice_add_j = validate_lattice_masks(
                lattice_masks, lattice_add_i, lattice_add_j
            )
        fused_by_scale: list[torch.Tensor] = []
        states_by_scale: list[RegionalEvidenceState] = []
        impact_states: dict[int, RegionalEvidenceState] = {}
        region_aux_logits: dict[int, torch.Tensor] = {}
        unary_aux_logits: dict[int, torch.Tensor] = {}
        confidence_summaries: list[torch.Tensor] = []
        for scale, fusion in enumerate(self.fusions):
            assert isinstance(fusion, ComposableRegionalEvidenceLattice)
            state, _ = fusion.build_subset_states(
                encoded["evidence"][scale],
                encoded["modality_embedding"],
                lattice_masks,
                return_diagnostics=retain_diagnostics,
            )
            if retain_diagnostics:
                states_by_scale.append(state)
            if need_states_for_impact and scale in self._impact_scales:
                impact_states[scale] = state
            if self.confidence_head is not None and scale in calibration_scales:
                confidence_summaries.append(
                    self._log_precision_summary(
                        state.strength,
                        calibration_log_precision_max,
                        calibration_precision_backprop,
                    )
                )
            flat_state = RegionalEvidenceState(
                state.numerator.reshape(batch * queries, *state.numerator.shape[2:]),
                state.precision.reshape(batch * queries, *state.precision.shape[2:]),
                state.present_mask.reshape(batch * queries, -1),
                subset_quality=(
                    None
                    if state.subset_quality is None
                    else state.subset_quality.reshape(
                        batch * queries, *state.subset_quality.shape[2:]
                    )
                ),
            )
            mean_features = self._mean_subset_features(
                encoded["features"][scale],
                lattice_masks,
                encoded["evidence"][scale].unary_quality,
            ).reshape(
                batch * queries,
                *encoded["features"][scale].shape[2:],
            )
            rendered = fusion.render_state(flat_state, mean_feature=mean_features)
            fused_by_scale.append(rendered["fused"])
            if include_region_aux and scale in (2, 3):
                auxiliary = fusion.region_auxiliary_logits(rendered["region_state"])
                region_aux_logits[scale] = auxiliary.reshape(
                    batch, queries, *auxiliary.shape[1:]
                )
            if (
                include_unary_aux
                and self.config.unary_functional_anchoring
                and scale in (2, 3)
            ):
                unary_state = fusion.build_unary_only_states(encoded["evidence"][scale])
                modalities = unary_state.numerator.shape[1]
                unary_region_state = unary_state.region_state
                unary_region_state = unary_region_state.reshape(
                    batch * modalities, *unary_region_state.shape[2:]
                )
                unary_auxiliary = fusion.region_auxiliary_logits(unary_region_state)
                unary_aux_logits[scale] = unary_auxiliary.reshape(
                    batch, modalities, *unary_auxiliary.shape[1:]
                )
                del unary_state, unary_region_state, unary_auxiliary

            del rendered, flat_state, mean_features

        decoded = self._decode_fused(fused_by_scale)
        raw = self.segmentation_head(decoded)
        logits, probabilities = self._region_output(raw, 1)

        result: dict[str, Any] = {
            "lattice_logits": logits.reshape(batch, queries, *logits.shape[1:]),
            "region_aux_logits": region_aux_logits,
        }
        quality_predictions = {
            scale: value
            for scale, value in encoded.get("quality_predictions", {}).items()
            if scale in self.config.quality_supervision_scales
        }
        if quality_predictions:
            result["quality_predictions"] = quality_predictions
        confidence = (
            self._confidence_from_summaries(
                confidence_summaries, calibration_precision_backprop
            )
            if self.confidence_head is not None
            else None
        )
        if confidence is not None:
            result["confidence"] = confidence
        if unary_aux_logits:
            result["unary_aux_logits"] = unary_aux_logits
        if return_probabilities:
            result["lattice_probabilities"] = probabilities.reshape(
                batch, queries, *probabilities.shape[1:]
            )
        if retain_diagnostics:
            result["lattice_states"] = states_by_scale
            result["lattice_metadata"] = {"masks": lattice_masks}
        if need_states_for_impact:
            result["signed_impact"] = self.compute_signed_impact(
                encoded,
                lattice_masks,
                lattice_add_i,
                lattice_add_j,
                states_by_scale if retain_diagnostics else impact_states,
            )
            if self.config.pair_synergy_calibration:
                result["predicted_conditional_synergy"] = (
                    predicted_conditional_synergy_from_signed_impact(
                        result["signed_impact"]
                    )
                )
            if not retain_diagnostics:
                impact_states.clear()
        return result

    @staticmethod
    def _mean_subset_features(
        features: torch.Tensor,
        subset_masks: torch.Tensor,
        modality_quality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Directly reduce ``[B,M,C,D,H,W]`` to ``[B,Q,C,D,H,W]``.

        Batched matrix multiplication avoids materializing the former
        ``[B,Q,M,C,D,H,W]`` masked product.
        """

        if features.ndim != 6:
            raise ValueError("features must have shape [B,M,C,D,H,W]")
        if subset_masks.ndim != 3:
            raise ValueError("subset_masks must have shape [B,Q,M]")
        if features.shape[:2] != (
            subset_masks.shape[0],
            subset_masks.shape[2],
        ):
            raise ValueError("subset masks and features have incompatible shapes")
        batch, modalities, channels, depth, height, width = features.shape
        mask = subset_masks.to(dtype=features.dtype)
        weighted = features
        if modality_quality is not None:
            if modality_quality.ndim == 7:
                modality_quality = modality_quality.squeeze(3)
            weighted = weighted * modality_quality.to(features.dtype)
        summed = torch.bmm(mask, weighted.reshape(batch, modalities, -1))
        denominator = mask.sum(dim=2).clamp_min(1.0)
        return (
            summed.reshape(batch, -1, channels, depth, height, width)
            / denominator[:, :, None, None, None, None]
        )

    @staticmethod
    def _active_pair_indices(lattice_masks: torch.Tensor) -> torch.Tensor:
        """Return pair atoms referenced by any query in the current batch."""

        if lattice_masks.ndim != 3:
            raise ValueError("lattice_masks must have shape [B,Q,M]")
        modality_count = lattice_masks.shape[2]
        all_pairs = torch.tensor(
            [
                (first, second)
                for first in range(modality_count)
                for second in range(first + 1, modality_count)
            ],
            dtype=torch.long,
            device=lattice_masks.device,
        ).reshape(-1, 2)
        if all_pairs.shape[0] == 0:
            return all_pairs
        masks = lattice_masks.bool()
        used = (masks[:, :, all_pairs[:, 0]] & masks[:, :, all_pairs[:, 1]]).any(
            dim=(0, 1)
        )
        return all_pairs[used]

    def forward_lattice(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        lattice_masks: torch.Tensor,
        *,
        compact_training_output: bool = False,
        include_unary_aux: bool = False,
        include_signed_impact: bool | None = None,
        lattice_add_i: torch.Tensor | int | None = None,
        lattice_add_j: torch.Tensor | int | None = None,
        calibration_scales: Sequence[int] = (2, 3),
        calibration_log_precision_max: float = 12.0,
        calibration_precision_backprop: bool = False,
    ) -> dict[str, Any]:
        """Encode once and jointly decode the sampled subset vertices."""

        if include_signed_impact is None:
            include_signed_impact = bool(
                self.config.signed_impact_head
                and lattice_masks.ndim == 3
                and lattice_masks.shape[1] == len(EDGE_QUERY_ORDER)
            )
        if include_signed_impact:
            lattice_add_i, lattice_add_j = validate_lattice_masks(
                lattice_masks, lattice_add_i, lattice_add_j
            )
        pair_indices = (
            self._active_pair_indices(lattice_masks)
            if compact_training_output
            else None
        )
        return self.decode_subsets(
            self.encode_modalities(
                images,
                modality_ids,
                pair_indices=pair_indices,
                retain_pair_value=not compact_training_output,
            ),
            lattice_masks,
            include_unary_aux=include_unary_aux,
            retain_diagnostics=not compact_training_output,
            return_probabilities=not compact_training_output,
            include_signed_impact=include_signed_impact,
            lattice_add_i=lattice_add_i,
            lattice_add_j=lattice_add_j,
            calibration_scales=calibration_scales,
            calibration_log_precision_max=calibration_log_precision_max,
            calibration_precision_backprop=calibration_precision_backprop,
        )

    def forward_signed_impact(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        lattice_masks: torch.Tensor,
        lattice_add_i: torch.Tensor | int | None = None,
        lattice_add_j: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Encode images once and return only the compact edge diagnostic.

        This convenience path has no label/corruption arguments and never
        changes the segmentation probability path.
        """

        lattice_add_i, lattice_add_j = validate_lattice_masks(
            lattice_masks, lattice_add_i, lattice_add_j
        )
        encoded = self.encode_modalities_for_impact(
            images,
            modality_ids,
            pair_indices=self._active_pair_indices(lattice_masks),
        )
        return self.compute_signed_impact(
            encoded,
            lattice_masks,
            lattice_add_i,
            lattice_add_j,
        )

    def forward_edge_signed_impact(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
        source_mask: torch.Tensor,
        added_modality: torch.Tensor | int,
    ) -> torch.Tensor:
        """Return ``impact(added|source) [B,3]`` without decoding a segment."""

        batch = source_mask.shape[0]
        if isinstance(added_modality, int):
            added = torch.full(
                (batch,),
                added_modality,
                dtype=torch.long,
                device=source_mask.device,
            )
        else:
            added = added_modality.to(device=source_mask.device, dtype=torch.long)
        if added.ndim == 0:
            added = added.expand(batch)
        destination = source_mask.clone()
        destination.scatter_(1, added[:, None], True)
        pair_indices = self._active_pair_indices(
            torch.stack((source_mask, destination), dim=1)
        )
        encoded = self.encode_modalities_for_impact(
            images, modality_ids, pair_indices=pair_indices
        )
        return self.compute_single_edge_signed_impact(encoded, source_mask, added)
