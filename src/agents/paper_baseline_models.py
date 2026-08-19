from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


@dataclass
class PortfolioTensorLayout:
    num_assets: int
    window_size: int
    num_features: int

    @property
    def weight_dim(self) -> int:
        return self.num_assets + 1

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def window_flat_dim(self) -> int:
        return self.window_size * self.num_assets * self.num_features


class _PortfolioTensorMixin:
    def __init__(self, *, num_assets: int, window_size: int, num_features: int) -> None:
        self.layout = PortfolioTensorLayout(
            num_assets=int(num_assets),
            window_size=int(window_size),
            num_features=int(num_features),
        )

    def _split_obs(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = observations.shape[0]
        window_flat = observations[:, : self.layout.window_flat_dim]
        weights = observations[:, self.layout.window_flat_dim : self.layout.window_flat_dim + self.layout.weight_dim]
        state = observations[:, self.layout.window_flat_dim + self.layout.weight_dim :]
        window = window_flat.view(batch, self.layout.window_size, self.layout.num_assets, self.layout.num_features)
        return window, weights, state


class EIIEPaperPolicy(nn.Module, _PortfolioTensorMixin):
    """
    Paper-closer EIIE actor:
    - shared per-asset temporal evaluator
    - previous risky weights injected as Portfolio-Vector Memory
    - direct softmax portfolio output over risky assets + cash bias
    """

    def __init__(
        self,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        temporal_channels: int = 32,
    ) -> None:
        nn.Module.__init__(self)
        _PortfolioTensorMixin.__init__(
            self,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.layout.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.asset_scorer = nn.Sequential(
            nn.Linear(temporal_channels + 1, temporal_channels),
            nn.ReLU(),
            nn.Linear(temporal_channels, 1),
        )
        self.cash_bias = nn.Parameter(torch.zeros(1))

    def forward_from_parts(
        self,
        window: torch.Tensor,
        prev_weights: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = window.shape[0]
        risky_prev = prev_weights[:, : self.layout.num_assets]

        per_asset = window.permute(0, 2, 3, 1).contiguous()
        per_asset = per_asset.view(batch * self.layout.num_assets, self.layout.num_features, self.layout.window_size)
        encoded = self.temporal_encoder(per_asset).squeeze(-1)
        encoded = encoded.view(batch, self.layout.num_assets, -1)

        features = torch.cat([encoded, risky_prev.unsqueeze(-1)], dim=-1)
        risky_scores = self.asset_scorer(features).squeeze(-1)
        cash_score = self.cash_bias.expand(batch, 1)
        logits = torch.cat([risky_scores, cash_score], dim=1)
        return torch.softmax(logits, dim=1)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        window, weights, state = self._split_obs(observations)
        return self.forward_from_parts(window, weights, state)


class RATPaperPolicy(nn.Module, _PortfolioTensorMixin):
    """
    Paper-closer RAT actor:
    - temporal encoding per asset
    - relation-aware self-attention over assets
    - previous action injected to discourage aggressive rebalancing
    - direct softmax portfolio output
    """

    def __init__(
        self,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        temporal_channels: int = 32,
        asset_embed_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        if asset_embed_dim % num_heads != 0:
            raise ValueError("asset_embed_dim must be divisible by num_heads for RATPaperPolicy.")
        nn.Module.__init__(self)
        _PortfolioTensorMixin.__init__(
            self,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.layout.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.token_projector = nn.Sequential(
            nn.Linear(temporal_channels + 1, asset_embed_dim),
            nn.ReLU(),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=asset_embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(asset_embed_dim)
        self.asset_scorer = nn.Linear(asset_embed_dim, 1)
        self.cash_bias = nn.Parameter(torch.zeros(1))

    def forward_from_parts(
        self,
        window: torch.Tensor,
        prev_weights: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = window.shape[0]
        risky_prev = prev_weights[:, : self.layout.num_assets]

        per_asset = window.permute(0, 2, 3, 1).contiguous()
        per_asset = per_asset.view(batch * self.layout.num_assets, self.layout.num_features, self.layout.window_size)
        encoded = self.temporal_encoder(per_asset).squeeze(-1)
        encoded = encoded.view(batch, self.layout.num_assets, -1)

        tokens = torch.cat([encoded, risky_prev.unsqueeze(-1)], dim=-1)
        tokens = self.token_projector(tokens)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        attended = self.norm(attended + tokens)

        risky_scores = self.asset_scorer(attended).squeeze(-1)
        cash_score = self.cash_bias.expand(batch, 1)
        logits = torch.cat([risky_scores, cash_score], dim=1)
        return torch.softmax(logits, dim=1)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        window, weights, state = self._split_obs(observations)
        return self.forward_from_parts(window, weights, state)


class MovementLSTMPredictor(nn.Module):
    """
    Internal-information predictor for SARL:
    predicts per-asset up/down movement from recent price features.
    """

    def __init__(self, *, num_features: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=int(num_features),
            hidden_size=int(hidden_size),
            batch_first=True,
        )
        self.classifier = nn.Linear(int(hidden_size), 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(sequence)
        last_hidden = output[:, -1, :]
        return self.classifier(last_hidden).squeeze(-1)


class RegimeLSTMPredictor(MovementLSTMPredictor):
    """
    Supervised gate predictor:
    predicts whether the conservative expert should be preferred over the
    aggressive expert over a short forward horizon.
    """


class SARLPaperExtractor(BaseFeaturesExtractor, _PortfolioTensorMixin):
    """
    Paper-closer SARL extractor:
    - frozen internal movement predictor based on past price features
    - predicted up/down probabilities augment the RL state
    - cross-asset attention summarizes relational context before DDPG
    """

    def __init__(
        self,
        observation_space,
        *,
        num_assets: int,
        window_size: int,
        num_features: int,
        predictor_state_dict: dict | None = None,
        predictor_hidden_size: int = 32,
        temporal_channels: int = 32,
        asset_embed_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        if asset_embed_dim % num_heads != 0:
            raise ValueError("asset_embed_dim must be divisible by num_heads for SARLPaperExtractor.")
        BaseFeaturesExtractor.__init__(
            self,
            observation_space,
            features_dim=num_assets * asset_embed_dim + asset_embed_dim + (num_assets + 1) + 2,
        )
        _PortfolioTensorMixin.__init__(
            self,
            num_assets=num_assets,
            window_size=window_size,
            num_features=num_features,
        )
        self.predictor = MovementLSTMPredictor(
            num_features=self.layout.num_features,
            hidden_size=int(predictor_hidden_size),
        )
        if predictor_state_dict:
            self.predictor.load_state_dict(predictor_state_dict)
        for param in self.predictor.parameters():
            param.requires_grad = False
        self.predictor.eval()

        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.layout.num_features, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(temporal_channels, temporal_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.asset_projector = nn.Sequential(
            nn.Linear(temporal_channels + 2, asset_embed_dim),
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
        risky_prev = weights[:, : self.layout.num_assets]

        per_asset = window.permute(0, 2, 1, 3).contiguous()
        predictor_input = per_asset.view(batch * self.layout.num_assets, self.layout.window_size, self.layout.num_features)
        with torch.no_grad():
            movement_logits = self.predictor(predictor_input)
            movement_prob = torch.sigmoid(movement_logits).view(batch, self.layout.num_assets, 1)

        conv_input = per_asset.permute(0, 1, 3, 2).contiguous()
        conv_input = conv_input.view(batch * self.layout.num_assets, self.layout.num_features, self.layout.window_size)
        encoded = self.temporal_encoder(conv_input).squeeze(-1)
        encoded = encoded.view(batch, self.layout.num_assets, -1)

        tokens = torch.cat([encoded, movement_prob, risky_prev.unsqueeze(-1)], dim=-1)
        tokens = self.asset_projector(tokens)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        attended = self.norm(attended + tokens)
        context = attended.mean(dim=1)
        return torch.cat([attended.flatten(start_dim=1), context, weights, state], dim=1)
