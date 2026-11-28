import joblib
import numpy as np
import pytest
import torch

from src.mortality_autoencoder_study import AutoencoderCandidate, candidate_scores
from src.mortality_final_fit import fit_models, model_scores
from src.mortality_grud import supervised_scores
from src.mortality_supervised_study import lstm_scores


def test_persisted_models_match_existing_scoring(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    observed = rng.uniform(0.1, 2, (20, 10, 7))
    observed[rng.random(observed.shape) < 0.4] = np.nan
    labels = np.tile([0, 1], 10)
    arrays = {"observed": observed, "labels": labels, "groups": np.arange(20)}
    models = fit_models(arrays)
    path = tmp_path / "synthetic.joblib"
    joblib.dump(models, path)
    loaded = joblib.load(path)
    held = observed[:4, :, :5]
    reference = {
        "ae_3": candidate_scores(observed[:, :, :3], labels, held[:, :, :3],
                                 AutoencoderCandidate("fixed"), seed=42, device="cpu"),
        "gru": supervised_scores(observed[:, :, :5], labels, held, decay=False, seed=42, epochs=20),
        "lstm_pretrained": lstm_scores(observed[:, :, :5], labels, held, pretrained=True, seed=42),
        "lstm_scratch": lstm_scores(observed[:, :, :5], labels, held, pretrained=False, seed=42),
    }
    for name in models:
        before = model_scores(name, models[name], held)
        np.testing.assert_allclose(model_scores(name, loaded[name], held), before, rtol=0, atol=0)
        if name in reference:
            np.testing.assert_allclose(before, reference[name], rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError):
        model_scores("unknown", models["gru"], held)
