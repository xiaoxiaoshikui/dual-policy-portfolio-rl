"""
Literature-style feature extractors for market-level portfolio baselines.

These modules are not intended to be paper-exact reproductions. They are
core-idea implementations that preserve the main inductive biases of common
portfolio architectures while remaining compatible with the current flat-vector
PortfolioMarketEnv observation.
"""

from __future__ import annotations

import torch
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class _PortfolioExtractorBase(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        features_dim: int,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)
        self.num_assets = int(num_assets)
        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.weight_dim = self.num_assets + 1
        self.state_dim = 2
        self.window_flat_dim = self.window_size * self.num_assets * self.num_features

    def _split_obs(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = observations.shape[0]
        window_flat = observations[:, : self.window_flat_dim]
        weights = observations[:, self.window_flat_dim : self.window_flat_dim + self.weight_dim]
        state = observations[:, self.window_flat_dim + self.weight_dim :]
        window = window_flat.view(batch, self.window_size, self.num_assets, self.num_features)
        return window, weights, state


class EIIEStyleExtractor(_PortfolioExtractorBase):
    """
    Core-idea approximation of EIIE:
    - per-asset temporal encoder over rolling features
    - previous portfolio weights are injected as portfolio-vector memory
    - concatenated asset embeddings are passed to the policy head
    """

    def __init__(
        self,
        observation_space,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        temporal_channels: int = 32,
        asset_embed_dim: int = 16,
    ) -> None:
        features_dim = num_assets * asset_embed_dim + (num_assets + 1) + 2
        super().__init__(
            observation_space,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
            features_dim=features_dim,
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.asset_projector = nn.Sequential(
            nn.Linear(temporal_channels + 1, asset_embed_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        window, weights, state = self._split_obs(observations)
        batch = window.shape[0]
        risky_weights = weights[:, : self.num_assets]

        per_asset = window.permute(0, 2, 3, 1).contiguous()
        per_asset = per_asset.view(batch * self.num_assets, self.num_features, self.window_size)
        encoded = self.temporal_encoder(per_asset).squeeze(-1)
        encoded = encoded.view(batch, self.num_assets, -1)

        enriched = torch.cat([encoded, risky_weights.unsqueeze(-1)], dim=-1)
        enriched = self.asset_projector(enriched)
        return torch.cat([enriched.flatten(start_dim=1), weights, state], dim=1)


class RATStyleExtractor(_PortfolioExtractorBase):
    """
    Relational-attention approximation:
    - per-asset temporal encoding
    - multi-head self-attention across assets
    - global context pooling for market-level relational reasoning
    """

    def __init__(
        self,
        observation_space,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        temporal_channels: int = 32,
        asset_embed_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        if asset_embed_dim % num_heads != 0:
            raise ValueError("asset_embed_dim must be divisible by num_heads for RATStyleExtractor.")
        features_dim = num_assets * asset_embed_dim + asset_embed_dim + (num_assets + 1) + 2
        super().__init__(
            observation_space,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
            features_dim=features_dim,
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.asset_projector = nn.Sequential(
            nn.Linear(temporal_channels + 1, asset_embed_dim),
            nn.ReLU(),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=asset_embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(asset_embed_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        window, weights, state = self._split_obs(observations)
        batch = window.shape[0]
        risky_weights = weights[:, : self.num_assets]

        per_asset = window.permute(0, 2, 3, 1).contiguous()
        per_asset = per_asset.view(batch * self.num_assets, self.num_features, self.window_size)
        encoded = self.temporal_encoder(per_asset).squeeze(-1)
        encoded = encoded.view(batch, self.num_assets, -1)

        tokens = torch.cat([encoded, risky_weights.unsqueeze(-1)], dim=-1)
        tokens = self.asset_projector(tokens)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        attended = self.norm(attended + tokens)
        context = attended.mean(dim=1)
        return torch.cat([attended.flatten(start_dim=1), context, weights, state], dim=1)


class SARLStyleExtractor(_PortfolioExtractorBase):
    """
    Self-attention relation-learning approximation:
    - per-asset temporal encoding
    - transformer-style cross-asset interaction
    - learned attention pooling to summarize market context
    """

    def __init__(
        self,
        observation_space,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        temporal_channels: int = 32,
        asset_embed_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        if asset_embed_dim % num_heads != 0:
            raise ValueError("asset_embed_dim must be divisible by num_heads for SARLStyleExtractor.")
        features_dim = num_assets * asset_embed_dim + asset_embed_dim + (num_assets + 1) + 2
        super().__init__(
            observation_space,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
            features_dim=features_dim,
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.asset_projector = nn.Sequential(
            nn.Linear(temporal_channels + 1, asset_embed_dim),
            nn.ReLU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=asset_embed_dim,
            nhead=num_heads,
            dim_feedforward=asset_embed_dim * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.attn_pool = nn.Sequential(
            nn.Linear(asset_embed_dim, asset_embed_dim),
            nn.Tanh(),
            nn.Linear(asset_embed_dim, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        window, weights, state = self._split_obs(observations)
        batch = window.shape[0]
        risky_weights = weights[:, : self.num_assets]

        per_asset = window.permute(0, 2, 3, 1).contiguous()
        per_asset = per_asset.view(batch * self.num_assets, self.num_features, self.window_size)
        encoded = self.temporal_encoder(per_asset).squeeze(-1)
        encoded = encoded.view(batch, self.num_assets, -1)

        tokens = torch.cat([encoded, risky_weights.unsqueeze(-1)], dim=-1)
        tokens = self.asset_projector(tokens)
        contextual = self.encoder(tokens)
        scores = self.attn_pool(contextual)
        weights_attn = torch.softmax(scores, dim=1)
        context = (contextual * weights_attn).sum(dim=1)
        return torch.cat([contextual.flatten(start_dim=1), context, weights, state], dim=1)
