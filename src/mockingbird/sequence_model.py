from __future__ import annotations

import math

import torch
from torch import nn

from mockingbird.config import (
    DROPOUT,
    MODEL_DIM,
    NOTE_FEATURE_DIM,
    NOTE_MODEL_DIM,
    PHRASE_FEATURE_DIM,
    TRANSFORMER_HEADS,
    TRANSFORMER_LAYERS,
)


class PositionalEncoding(nn.Module):
    def __init__(self, dimension: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dimension, 2) * (-math.log(10_000.0) / dimension))
        pe = torch.zeros(max_len, dimension)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.pe[:, : values.size(1)]


class AttentionPool(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.score = nn.Linear(dimension, 1)

    def forward(self, values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.score(values).squeeze(-1)
        if mask is None:
            weights = torch.softmax(logits, dim=1)
            return torch.sum(values * weights.unsqueeze(-1), dim=1)

        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=1)
        weights = weights * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.sum(values * weights.unsqueeze(-1), dim=1)


class PhraseEncoder(nn.Module):
    def __init__(
        self,
        n_mels: int,
        note_feature_dim: int = NOTE_FEATURE_DIM,
        model_dim: int = MODEL_DIM,
        note_model_dim: int = NOTE_MODEL_DIM,
        heads: int = TRANSFORMER_HEADS,
        layers: int = TRANSFORMER_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.spec_projection = nn.Sequential(
            nn.Linear(n_mels, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        spec_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.spec_encoder = nn.TransformerEncoder(spec_layer, num_layers=layers, enable_nested_tensor=False)
        self.spec_position = PositionalEncoding(model_dim, max_len=1024)
        self.spec_pool = AttentionPool(model_dim)

        self.note_projection = nn.Sequential(
            nn.Linear(note_feature_dim, note_model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        note_heads = max(1, min(heads, note_model_dim // 16))
        if note_model_dim % note_heads != 0:
            note_heads = 1
        note_layer = nn.TransformerEncoderLayer(
            d_model=note_model_dim,
            nhead=note_heads,
            dim_feedforward=note_model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.note_encoder = nn.TransformerEncoder(note_layer, num_layers=layers, enable_nested_tensor=False)
        self.note_position = PositionalEncoding(note_model_dim, max_len=256)
        self.note_pool = AttentionPool(note_model_dim)

        self.output_dim = model_dim
        self.fusion = nn.Sequential(
            nn.Linear(model_dim + note_model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        phrase_mels: torch.Tensor,
        note_tokens: torch.Tensor,
        note_mask: torch.Tensor,
    ) -> torch.Tensor:
        spec = self.spec_projection(phrase_mels)
        spec = self.spec_position(spec)
        spec = self.spec_encoder(spec)
        spec_repr = self.spec_pool(spec)

        note = self.note_projection(note_tokens)
        note = self.note_position(note)
        note = self.note_encoder(note, src_key_padding_mask=~note_mask)
        note_repr = self.note_pool(note, mask=note_mask)

        return self.fusion(torch.cat([spec_repr, note_repr], dim=-1))


class MimicBirdSequenceModel(nn.Module):
    def __init__(
        self,
        n_mels: int,
        num_classes: int,
        note_feature_dim: int = NOTE_FEATURE_DIM,
        phrase_feature_dim: int = PHRASE_FEATURE_DIM,
        model_dim: int = MODEL_DIM,
        note_model_dim: int = NOTE_MODEL_DIM,
        heads: int = TRANSFORMER_HEADS,
        layers: int = TRANSFORMER_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.phrase_encoder = PhraseEncoder(
            n_mels=n_mels,
            note_feature_dim=note_feature_dim,
            model_dim=model_dim,
            note_model_dim=note_model_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )
        self.phrase_feature_projection = nn.Sequential(
            nn.Linear(phrase_feature_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        record_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.record_encoder = nn.TransformerEncoder(record_layer, num_layers=layers, enable_nested_tensor=False)
        self.record_position = PositionalEncoding(model_dim, max_len=256)
        self.record_pool = AttentionPool(model_dim)
        self.classifier = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_classes),
        )

    def forward(
        self,
        phrase_mels: torch.Tensor,
        note_tokens: torch.Tensor,
        note_mask: torch.Tensor,
        phrase_features: torch.Tensor,
        phrase_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, phrase_count, mel_frames, mel_bins = phrase_mels.shape
        _, _, note_count, note_dim = note_tokens.shape

        flat_phrase_mask = phrase_mask.reshape(batch_size * phrase_count)
        flat_phrase_mels = phrase_mels.reshape(batch_size * phrase_count, mel_frames, mel_bins)
        flat_note_tokens = note_tokens.reshape(batch_size * phrase_count, note_count, note_dim)
        flat_note_mask = note_mask.reshape(batch_size * phrase_count, note_count)
        flat_phrase_features = phrase_features.reshape(batch_size * phrase_count, phrase_features.shape[-1])
        safe_note_mask = flat_note_mask.clone()
        safe_note_mask[~flat_phrase_mask, 0] = True

        phrase_repr = self.phrase_encoder(flat_phrase_mels, flat_note_tokens, safe_note_mask)
        phrase_repr = phrase_repr + self.phrase_feature_projection(flat_phrase_features)
        phrase_repr = phrase_repr * flat_phrase_mask.unsqueeze(-1).float()
        phrase_repr = phrase_repr.reshape(batch_size, phrase_count, self.phrase_encoder.output_dim)

        record = self.record_position(phrase_repr)
        record = self.record_encoder(record, src_key_padding_mask=~phrase_mask)
        record_repr = self.record_pool(record, mask=phrase_mask)
        return self.classifier(record_repr)
