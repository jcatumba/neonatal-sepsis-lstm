import numpy as np
import torch

from src import mortality_supervised_study as study
from src.mortality_model import MortalityAutoencoder


def test_supervised_lstm_updates_encoder_and_not_decoder():
    model = MortalityAutoencoder(5)
    predictor = study.SupervisedLSTM(model)
    x = torch.randn(4, 10, 10)
    predictor(x).sum().backward()
    assert model.encoder_1.weight_ih_l0.grad is not None
    assert model.encoder_2.weight_ih_l0.grad is not None
    assert model.decoder_1.weight_ih_l0.grad is None


def test_lstm_pretraining_uses_fit_only_and_head_is_trainable(monkeypatch):
    observed = np.random.default_rng(42).normal(size=(8, 10, 5))
    held = np.random.default_rng(43).normal(size=(3, 10, 5))
    labels = np.tile([0, 1], 4)
    original = study.train_autoencoder
    calls = []

    def pretrain(train, valid, config):
        assert len(train) == len(observed)
        assert valid is None
        calls.append(True)
        return original(train, valid, study.MortalityConfig(
            seed=config.seed, epochs=1, device_preference="cpu"))

    monkeypatch.setattr(study, "train_autoencoder", pretrain)
    for pretrained in (True, False):
        scores = study.lstm_scores(observed, labels, held, pretrained=pretrained,
                                   seed=42, supervised_epochs=1)
        assert scores.shape == (3,) and np.isfinite(scores).all()
    assert calls == [True]


def test_nested_selection_excludes_held_patients_and_masks_sensitivity(monkeypatch):
    count = 30
    data = np.ones((count, 10, 7))
    data[:, :, 0] = np.arange(count)[:, None] + 1
    data[0, :-1, :3] = np.nan
    data[:, -1, 1:] = 999
    labels = np.tile([0, 1], count // 2)
    groups = np.arange(count)
    calls = []

    def check(train, y, held):
        fitting = set(train[np.isfinite(train[:, 0, 0]), 0, 0])
        validation = set(held[np.isfinite(held[:, 0, 0]), 0, 0])
        assert not fitting & validation
        calls.append((train.copy(), held.copy()))
        return np.arange(len(held), dtype=float)

    monkeypatch.setattr(study, "gru_scores", lambda x, y, z, candidate, seed: check(x, y, z))
    monkeypatch.setattr(study, "lstm_scores",
                        lambda x, y, z, pretrained, seed: check(x, y, z))
    report = study.compare_supervised(
        {"observed": data, "labels": labels, "groups": groups}, outer_splits=2, inner_splits=2,
    )
    assert report["test_accessed"] is False
    assert report["results"]["sensitivity_21_6h"]["excluded_admissions"] == 1
    assert all(r["selected_gru"] == "reference" for r in report["results"]["main_24h"]["folds"])
    split = len(calls) // 2
    assert all(np.isnan(x[:, -1]).all() and np.isnan(y[:, -1]).all() for x, y in calls[split:])
