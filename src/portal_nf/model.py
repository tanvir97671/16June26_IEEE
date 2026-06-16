from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd import Function


class GradientReversal(Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = coefficient
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradients: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.coefficient * gradients, None


def reverse_gradient(inputs: torch.Tensor, coefficient: float) -> torch.Tensor:
    return GradientReversal.apply(inputs, coefficient)


class FeatureTokenizer(nn.Module):
    def __init__(
        self,
        num_numeric: int,
        categorical_cardinalities: list[int],
        token_dim: int,
    ) -> None:
        super().__init__()
        self.numeric_weight = nn.Parameter(
            torch.empty(num_numeric, token_dim)
        )
        self.numeric_bias = nn.Parameter(torch.empty(num_numeric, token_dim))
        self.numeric_missing = nn.Parameter(torch.empty(num_numeric, token_dim))
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, token_dim)
            for cardinality in categorical_cardinalities
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.numeric_weight, std=0.02)
        nn.init.normal_(self.numeric_bias, std=0.02)
        nn.init.normal_(self.numeric_missing, std=0.02)
        for embedding in self.categorical_embeddings:
            nn.init.normal_(embedding.weight, std=0.02)

    def forward(
        self,
        numeric: torch.Tensor,
        numeric_missing: torch.Tensor,
        categorical: torch.Tensor,
    ) -> torch.Tensor:
        numeric_tokens = (
            numeric.unsqueeze(-1) * self.numeric_weight.unsqueeze(0)
            + self.numeric_bias.unsqueeze(0)
        )
        numeric_tokens = numeric_tokens + (
            numeric_missing.unsqueeze(-1).to(numeric.dtype)
            * self.numeric_missing.unsqueeze(0)
        )
        categorical_tokens = [
            embedding(categorical[:, index])
            for index, embedding in enumerate(self.categorical_embeddings)
        ]
        return torch.cat(
            [numeric_tokens, torch.stack(categorical_tokens, dim=1)], dim=1
        )


@dataclass
class PortalOutput:
    binary_logits: torch.Tensor
    family_logits: torch.Tensor
    domain_logits: torch.Tensor
    reconstructed_tokens: torch.Tensor
    target_tokens: torch.Tensor
    mask: torch.Tensor
    representation: torch.Tensor


class PortalNet(nn.Module):
    def __init__(
        self,
        *,
        num_numeric: int,
        categorical_cardinalities: list[int],
        num_domains: int,
        token_dim: int,
        num_heads: int,
        num_layers: int,
        feedforward_multiplier: int,
        dropout: float,
        num_families: int = 7,
    ) -> None:
        super().__init__()
        self.tokenizer = FeatureTokenizer(
            num_numeric, categorical_cardinalities, token_dim
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, token_dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(token_dim)
        self.binary_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 1),
        )
        self.family_head = nn.Linear(token_dim, num_families)
        self.domain_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, max(1, num_domains)),
        )
        self.reconstruction_head = nn.Linear(token_dim, token_dim)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        numeric: torch.Tensor,
        numeric_missing: torch.Tensor,
        categorical: torch.Tensor,
        *,
        mask_probability: float,
        domain_coefficient: float,
    ) -> PortalOutput:
        tokens = self.tokenizer(numeric, numeric_missing, categorical)
        target_tokens = tokens.detach()
        mask = torch.zeros(
            tokens.shape[:2], dtype=torch.bool, device=tokens.device
        )
        if mask_probability > 0:
            mask = torch.rand(tokens.shape[:2], device=tokens.device) < mask_probability
            rows_without_mask = ~mask.any(dim=1)
            if rows_without_mask.any():
                row_indices = rows_without_mask.nonzero(as_tuple=False).squeeze(1)
                forced = torch.randint(
                    0,
                    tokens.shape[1],
                    (len(row_indices),),
                    device=tokens.device,
                )
                mask[row_indices, forced] = True
            tokens = torch.where(
                mask.unsqueeze(-1), self.mask_token.expand_as(tokens), tokens
            )

        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        representation = self.norm(encoded[:, 0])
        feature_states = self.norm(encoded[:, 1:])
        domain_input = reverse_gradient(representation, domain_coefficient)
        return PortalOutput(
            binary_logits=self.binary_head(representation).squeeze(-1),
            family_logits=self.family_head(representation),
            domain_logits=self.domain_head(domain_input),
            reconstructed_tokens=self.reconstruction_head(feature_states),
            target_tokens=target_tokens,
            mask=mask,
            representation=representation,
        )


class MLPNet(nn.Module):
    def __init__(
        self,
        *,
        num_numeric: int,
        categorical_cardinalities: list[int],
        num_domains: int,
        token_dim: int,
        dropout: float,
        num_families: int = 7,
    ) -> None:
        super().__init__()
        embedding_dim = max(4, min(16, token_dim // 16))
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, embedding_dim)
            for cardinality in categorical_cardinalities
        )
        input_dim = num_numeric * 2 + embedding_dim * len(categorical_cardinalities)
        hidden = max(128, token_dim * 2)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, token_dim),
            nn.GELU(),
        )
        self.binary_head = nn.Linear(token_dim, 1)
        self.family_head = nn.Linear(token_dim, num_families)
        self.domain_head = nn.Linear(token_dim, max(1, num_domains))

    def forward(
        self,
        numeric: torch.Tensor,
        numeric_missing: torch.Tensor,
        categorical: torch.Tensor,
        *,
        mask_probability: float,
        domain_coefficient: float,
    ) -> PortalOutput:
        embedded = [
            embedding(categorical[:, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        inputs = torch.cat(
            [
                numeric,
                numeric_missing.to(numeric.dtype),
                *embedded,
            ],
            dim=-1,
        )
        representation = self.backbone(inputs)
        domain_input = reverse_gradient(representation, domain_coefficient)
        dummy_tokens = representation[:, None, :]
        dummy_mask = torch.zeros(
            representation.shape[0],
            1,
            dtype=torch.bool,
            device=representation.device,
        )
        return PortalOutput(
            binary_logits=self.binary_head(representation).squeeze(-1),
            family_logits=self.family_head(representation),
            domain_logits=self.domain_head(domain_input),
            reconstructed_tokens=dummy_tokens,
            target_tokens=dummy_tokens.detach(),
            mask=dummy_mask,
            representation=representation,
        )
