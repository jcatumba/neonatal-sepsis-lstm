"""Fit and persist the seven fixed research models without loading test."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import joblib
import numpy as np
import torch

from .mortality_comparison import (
    biomarker_features, fit_sequence_preprocessor, make_logistic_classifier, transform_sequences,
)
from .mortality_final_thresholds import MODELS
from .mortality_eval import reconstruction_scores
from .mortality_grud import encode_recurrent, train_supervised_gru
from .mortality_model import MortalityConfig, train_autoencoder
from .mortality_panel_study import KEYS, OUTPUT_ROOT, ROOT, load_panel_input
from .mortality_supervised_study import train_supervised_lstm
from .utils import save_json


def development_digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(KEYS):
        digest.update(arrays[key].tobytes())
    return digest.hexdigest()


def fit_models(arrays: dict[str, np.ndarray]) -> dict:
    observed, labels = arrays["observed"][:, :, :5], arrays["labels"]
    models = {}
    for markers in (3, 5):
        values = observed[:, :, :markers]
        medians, scaler = fit_sequence_preprocessor(values)
        sequences = transform_sequences(values, medians, scaler)
        autoencoder, _ = train_autoencoder(
            sequences, None, MortalityConfig(seed=42, epochs=10, device_preference="cpu"))
        models[f"ae_{markers}"] = {"model": autoencoder, "medians": medians, "scaler": scaler}
        if markers == 5:
            for name, pretrained in (("lstm_pretrained", True), ("lstm_scratch", False)):
                model = train_supervised_lstm(sequences, labels, pretrained=pretrained, seed=42)
                models[name] = {"model": model, "medians": medians, "scaler": scaler}
    for name, decay in (("gru", False), ("grud", True)):
        model, mean, spread = train_supervised_gru(
            observed, labels, decay=decay, seed=42, epochs=20)
        models[name] = {"model": model, "mean": mean, "spread": spread}
    logistic = make_logistic_classifier()
    logistic.fit(biomarker_features(observed), labels)
    models["logistic"] = {"model": logistic}
    if set(models) != set(MODELS):
        raise RuntimeError("The fixed set of seven fitted models is required.")
    return models


def model_scores(name: str, bundle: dict, observed: np.ndarray) -> np.ndarray:
    if name not in MODELS or observed.ndim != 3 or observed.shape[1:] != (10, 5):
        raise ValueError("A fixed model and five-marker ten-bin inputs are required.")
    model = bundle["model"]
    if name in ("ae_3", "ae_5", "lstm_pretrained", "lstm_scratch"):
        markers = 3 if name == "ae_3" else 5
        x = transform_sequences(observed[:, :, :markers], bundle["medians"], bundle["scaler"])
        if name.startswith("ae_"):
            return reconstruction_scores(model, x, 32)
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()
    if name in ("gru", "grud"):
        with torch.no_grad():
            return model(*encode_recurrent(observed, bundle["mean"], bundle["spread"])).numpy()
    return model.predict_proba(biomarker_features(observed))[:, 1]


def freeze_models(input_file: Path, thresholds_file: Path, output_dir: Path) -> None:
    destination = output_dir.resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Repository outputs must be under ignored outputs/.")
    if destination.exists():
        raise FileExistsError("Choose a new final model output directory.")
    arrays = load_panel_input(input_file)
    threshold_bytes = thresholds_file.read_bytes()
    thresholds = json.loads(threshold_bytes)
    if (thresholds["development_arrays_sha256"] != development_digest(arrays)
            or thresholds["test_accessed"] is not False
            or set(thresholds["thresholds"]) != set(MODELS)
            or not np.isfinite(list(thresholds["thresholds"].values())).all()):
        raise ValueError("Thresholds do not match the fixed development dataset and models.")
    torch.set_num_threads(2)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (destination / "training.log").open("x") as stream, redirect_stdout(stream):
        (destination / "training.log").chmod(0o600)
        models = fit_models(arrays)
    artifact = destination / "models.joblib"
    descriptor = os.open(artifact, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        joblib.dump(models, stream)
    manifest = {
        "test_accessed": False, "models": list(MODELS), "seed": 42,
        "configuration": {
            "device": "cpu", "batch_size": 32, "gradient_clip_norm": 1.0,
            "autoencoder": {"epochs": 10, "learning_rate": 0.0001, "loss": "observed_mse",
                            "score": "observed_mae"},
            "gru_and_grud": {"epochs": 20, "hidden_size": 16, "learning_rate": 0.001,
                             "loss": "unweighted_bce_logits", "score": "logit"},
            "supervised_lstm": {"pretraining_epochs": 10, "epochs": 20, "learning_rate": 0.001,
                                "loss": "unweighted_bce_logits", "score": "logit"},
            "logistic": {"C": 1.0, "score": "probability"},
        },
        "versions": {"python": platform.python_version(),
                     **{name: version(name) for name in ("numpy", "torch", "scikit-learn", "joblib")}},
        "development_arrays_sha256": development_digest(arrays),
        "threshold_file_sha256": hashlib.sha256(threshold_bytes).hexdigest(),
        "model_file_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "thresholds": thresholds["thresholds"],
        "warning": "Private research models; untrusted joblib files must never be loaded.",
    }
    target = destination / "manifest.json"
    save_json(target, manifest)
    target.chmod(0o600)
    print(f"Development-only frozen models saved to {destination}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=OUTPUT_ROOT / "panel-export/development.npz")
    parser.add_argument("--thresholds-file", type=Path, default=OUTPUT_ROOT / "final-thresholds/thresholds.json")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "final-models")
    args = parser.parse_args()
    freeze_models(args.input_file, args.thresholds_file, args.output_dir)


if __name__ == "__main__":
    main()
