import json

import joblib
import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from src import mortality_demo
from src.mortality_demo import (
    gaussian_copula, generate_cases, generate_high_coverage_cases, load_models, predict,
)
from src.mortality_final_fit import fit_models, model_scores


def fake_development():
    rng = np.random.default_rng(42)
    observed = rng.lognormal(1, 0.4, (100, 10, 7))
    observed[rng.random(observed.shape) < 0.25] = np.nan
    observed[:, 0, 0] = 1.0
    return {"observed": observed, "labels": np.tile([0, 1], 50), "groups": np.arange(100)}


def test_copula_deterministic_shape_and_nonidentical_sequences():
    values = fake_development()["observed"][:, :, :5]
    one = gaussian_copula(values, 30, 42)
    two = gaussian_copula(values, 30, 42)
    np.testing.assert_array_equal(one, two)
    assert one.shape == (30, 10, 5)
    assert np.isnan(one).any()
    assert not np.array_equal(one[0], values[0], equal_nan=True)


def test_generated_cases_preserve_masks_and_use_no_outcomes():
    arrays = fake_development()
    cases, report = generate_cases(arrays, samples=250)
    assert cases.shape == (2, 10, 5)
    assert report["test_accessed"] is False
    assert report["labels_used"] is False
    assert np.isfinite(cases[1]).sum() < np.isfinite(cases[0]).sum()
    assert np.isfinite(cases[1, :, :3]).any()
    np.testing.assert_array_equal(cases[0][np.isfinite(cases[1])], cases[1][np.isfinite(cases[1])])
    arrays["labels"] = 1 - arrays["labels"]
    repeated, _ = generate_cases(arrays, samples=250)
    np.testing.assert_array_equal(cases, repeated)


def test_high_coverage_cases_are_reproducible_and_independent_of_labels():
    arrays = fake_development()
    cases, report = generate_high_coverage_cases(arrays, samples=250)
    assert cases.shape == (3, 10, 5)
    assert np.isfinite(cases).sum(axis=(1, 2)).tolist() == [35, 38, 40]
    assert np.isfinite(cases).any(axis=1).all()
    assert report["test_accessed"] is False
    assert report["labels_used"] is False
    assert all(
        distance > report["distance_check"]["reference_fifth_percentile"]
        for distance in report["distance_check"]["selected_nearest_development_distances"]
    )
    arrays["labels"] = 1 - arrays["labels"]
    repeated, _ = generate_high_coverage_cases(arrays, samples=250)
    np.testing.assert_array_equal(cases, repeated)


def test_predict_uses_each_original_fitted_model_and_threshold():
    torch.set_num_threads(2)
    arrays = fake_development()
    models = fit_models({key: value[:20] for key, value in arrays.items()})
    sample = arrays["observed"][22, :, :5]
    thresholds = {"grud": -2, "lstm_pretrained": -3}
    result = predict(sample, models, thresholds)
    for name in thresholds:
        expected = float(model_scores(name, models[name], sample[None])[0])
        assert result[name]["score"] == expected
        assert result[name]["above"] == (expected >= thresholds[name])
    with pytest.raises(ValueError, match="10x5"):
        predict(np.full((10, 5), np.nan), models, thresholds)


def test_rejects_tampered_frozen_model_before_loading(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model_file_sha256": "wrong", "test_accessed": False,
    }))
    (tmp_path / "models.joblib").write_bytes(b"not-a-model")
    monkeypatch.setattr(joblib, "load", lambda *_: pytest.fail("untrusted artifact loaded"))
    with pytest.raises(ValueError, match="does not match"):
        load_models(tmp_path)


def test_streamlit_compares_both_models_for_selected_case(tmp_path, monkeypatch):
    a = [[float(i + j + 1) for j in range(5)] for i in range(10)]
    b = [row.copy() for row in a]
    for row in b:
        row[0] = None
    b[0][1] = None
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [a, b]}))
    high_dir = tmp_path / "high"
    high_dir.mkdir()
    (high_dir / "cases.json").write_text(json.dumps({"cases": [a, a, a]}))
    monkeypatch.setattr(mortality_demo, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(mortality_demo, "HIGH_COVERAGE_DIR", high_dir)
    monkeypatch.setattr(mortality_demo, "load_models", lambda: ({}, {}))
    seen = []

    def fake_predict(values, models, thresholds):
        seen.append(values.copy())
        return {
            "grud": {"score": 1.0, "threshold": 0.0, "above": True},
            "lstm_pretrained": {"score": -1.0, "threshold": 0.0, "above": False},
        }

    monkeypatch.setattr(mortality_demo, "predict", fake_predict)
    app = AppTest.from_file("demo/app.py", default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 50
    assert any("50 de 50 mediciones disponibles" in item.value for item in app.markdown)
    app.radio[0].set_value("Caso A: secuencia generada").run()
    app.button[2].click().run()
    assert not app.exception
    assert any("igual o superior" in item.value for item in app.markdown)
    assert any("inferior a su punto" in item.value for item in app.markdown)
    assert any("señal positiva para mortalidad hospitalaria" in item.value for item in app.markdown)
    assert any("señal no positiva para mortalidad hospitalaria" in item.value for item in app.markdown)
    assert any("tampoco la descarta" in item.value for item in app.warning)
    app.selectbox[1].set_value(mortality_demo.MARKERS[1]).run()
    assert any("igual o superior" in item.value for item in app.markdown)
    app.number_input[0].set_value(7.5).run()
    assert not any("igual o superior" in item.value for item in app.markdown)
    app.selectbox[0].set_value("2.4–4.8").run()
    app.selectbox[0].set_value("0.0–2.4").run()
    assert app.number_input[0].value == 7.5
    app.button[2].click().run()
    assert seen[-1][0, 0] == 7.5
    app.radio[0].set_value("Caso B: más datos faltantes").run()
    assert len(app.dataframe[0].value) == 39
    assert any("39 de 50 mediciones disponibles" in item.value for item in app.markdown)
    assert not any("igual o superior" in item.value for item in app.markdown)
    app.selectbox[1].set_value(mortality_demo.MARKERS[0]).run()
    assert any("no tiene mediciones disponibles" in item.value for item in app.info)
    app.button[2].click().run()
    assert not app.exception
    assert np.isfinite(seen[0][0, 1]) and np.isnan(seen[-1][0, 1])
    app.button[1].click().run()
    assert any("0 de 50 mediciones disponibles" in item.value for item in app.markdown)
    assert not any("igual o superior" in item.value for item in app.markdown)
    app.button[2].click().run()
    assert any("agrega al menos una medición" in item.value for item in app.error)
    app.button[0].click().run()
    assert any("39 de 50 mediciones disponibles" in item.value for item in app.markdown)
