from __future__ import annotations

import sys
from pathlib import Path

import torch

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from dynamics import ActionConditionedDynamics, ActionPredictor
from latent_action import TransitionDecoder, TransitionEncoder, VectorQuantizer


def test_model_shapes_and_token_range() -> None:
    batch, state_dim = 4, 131
    past = torch.randn(batch, 30, state_dim)
    future = torch.randn(batch, 15, state_dim)
    encoder = TransitionEncoder(state_dim)
    quantizer = VectorQuantizer(16, 16)
    decoder = TransitionDecoder(64, 16, 15, state_dim)
    predictor = ActionPredictor(state_dim)
    dynamics = ActionConditionedDynamics(state_dim)
    latent, summary = encoder(past, future)
    quantized = quantizer(latent)
    assert latent.shape == (batch, 16)
    assert quantized["indices"].min() >= 0 and quantized["indices"].max() < 16
    assert decoder(summary, quantized["quantized"]).shape == (batch, 15, state_dim)
    token = predictor(past).argmax(dim=1)
    assert dynamics(past, token).shape == (batch, 15, state_dim)
