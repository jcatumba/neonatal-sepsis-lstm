import numpy as np
import torch

from src.mortality_encoder_mlp import (
    compare_encoder_mlp, encoder_representations, fit_head,
)
from src.mortality_model import MortalityAutoencoder


def test_head_uses_frozen_pretrained_encoder_without_decoder():
    torch.manual_seed(7)
    encoder = MortalityAutoencoder(5)
    inputs = np.random.default_rng(42).normal(size=(8, 10, 10)).astype(np.float32)
    inputs[:, :, 5:] = 1
    before = {name: value.clone() for name, value in encoder.state_dict().items()}
    embeddings = encoder_representations(encoder, inputs)
    with torch.no_grad():
        intermediate, _ = encoder.encoder_1(torch.from_numpy(inputs))
        _, (hidden, _) = encoder.encoder_2(intermediate)
    torch.testing.assert_close(embeddings, hidden[-1])
    assert embeddings.shape == (8, 32) and not embeddings.requires_grad
    head, losses = fit_head(encoder, inputs, np.tile([0, 1], 4), seed=42, epochs=2)
    assert head(embeddings).shape == (8, 1)
    assert len(losses) == 2 and np.isfinite(losses).all()
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    for name, original in before.items():
        torch.testing.assert_close(encoder.state_dict()[name], original, rtol=0, atol=0)


def test_pretraining_and_supervised_head_use_only_grouped_fit_rows(monkeypatch):
    from src import mortality_encoder_mlp as study

    n = 20
    values = np.ones((n, 10, 7), dtype=float)
    values[:, :, 0] = np.arange(n)[:, None] + 1
    values[0, :-1, :3] = np.nan
    labels = np.tile([0, 1], n // 2)
    groups = np.arange(n)
    seen = []

    def preprocess(train, held):
        assert not set(train[np.isfinite(train[:, 0, 0]), 0, 0]) & set(
            held[np.isfinite(held[:, 0, 0]), 0, 0])
        seen.append((train.copy(), held.copy()))
        def encode(raw):
            return np.concatenate((np.nan_to_num(raw, nan=0), np.isfinite(raw)), axis=2).astype(np.float32)
        return encode(train), encode(held)

    def pretrain(train, validation, config):
        assert validation is None
        np.testing.assert_array_equal(train[:, :, :5], np.nan_to_num(seen[-1][0], nan=0))
        return MortalityAutoencoder(5), {"train_loss": [0]}

    def fit(encoder, train, targets, **kwargs):
        np.testing.assert_array_equal(train[:, :, :5], np.nan_to_num(seen[-1][0], nan=0))
        assert len(targets) == len(train)
        return torch.nn.Linear(32, 1), [0.]

    monkeypatch.setattr(study, "fold_sequences", preprocess)
    monkeypatch.setattr(study, "train_autoencoder", pretrain)
    monkeypatch.setattr(study, "fit_head", fit)
    monkeypatch.setattr(study, "reconstruction_scores", lambda model, x: np.arange(len(x), dtype=float))
    report = compare_encoder_mlp(
        {"observed": values, "labels": labels, "groups": groups},
        n_splits=2, pretrain_epochs=1, head_epochs=1,
    )
    assert report["test_accessed"] is False
    assert report["results"]["sensitivity_21_6h"]["excluded_admissions"] == 1
    assert len(seen) == 4
    assert all(np.isnan(train[:, -1]).all() and np.isnan(held[:, -1]).all()
               for train, held in seen[2:])
