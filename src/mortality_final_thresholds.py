"""Freeze development-only Youden thresholds before the historical test evaluation."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .mortality_autoencoder_study import AutoencoderCandidate, candidate_scores
from .mortality_comparison import biomarker_features, make_logistic_classifier, patient_folds
from .mortality_eval import youden_threshold
from .mortality_grud import supervised_scores
from .mortality_panel_study import KEYS, OUTPUT_ROOT, ROOT, load_panel_input, validate_panel_input
from .mortality_supervised_study import lstm_scores
from .utils import save_json


MODELS = ("ae_3", "ae_5", "gru", "logistic", "grud", "lstm_pretrained", "lstm_scratch")


def fold_scores(train: np.ndarray, labels: np.ndarray, held: np.ndarray, *, seed: int) -> dict:
    config = AutoencoderCandidate("fixed", epochs=10)
    logistic = make_logistic_classifier()
    logistic.fit(biomarker_features(train), labels)
    return {
        "ae_3": candidate_scores(train[:, :, :3], labels, held[:, :, :3], config, seed=seed, device="cpu"),
        "ae_5": candidate_scores(train, labels, held, config, seed=seed, device="cpu"),
        "gru": supervised_scores(train, labels, held, decay=False, seed=seed, epochs=20),
        "logistic": logistic.predict_proba(biomarker_features(held))[:, 1],
        "grud": supervised_scores(train, labels, held, decay=True, seed=seed, epochs=20),
        "lstm_pretrained": lstm_scores(train, labels, held, pretrained=True, seed=seed),
        "lstm_scratch": lstm_scores(train, labels, held, pretrained=False, seed=seed),
    }


def development_thresholds(arrays: dict[str, np.ndarray]) -> dict:
    validate_panel_input(arrays)
    observed, labels, groups = (arrays[key] for key in ("observed", "labels", "groups"))
    observed = observed[:, :, :5]
    oof = {name: np.full(len(labels), np.nan) for name in MODELS}
    coverage = np.zeros(len(labels), dtype=int)
    for fold, (train, held) in enumerate(patient_folds(labels, groups, 5, 42), 1):
        if np.intersect1d(groups[train], groups[held]).size:
            raise ValueError("A patient cannot occur in both fitting and held folds.")
        print(f"Development fold {fold}/5", flush=True)
        predictions = fold_scores(observed[train], labels[train], observed[held], seed=42 + fold)
        if set(predictions) != set(MODELS):
            raise ValueError("All seven fixed models must produce scores.")
        for name, scores in predictions.items():
            if scores.shape != (len(held),) or not np.isfinite(scores).all():
                raise ValueError("Invalid held-fold scores.")
            oof[name][held] = scores
        coverage[held] += 1
    if not np.all(coverage == 1):
        raise RuntimeError("Every development admission must be scored exactly once.")
    return {
        "test_accessed": False, "admissions": len(labels), "patients": int(np.unique(groups).size),
        "deaths": int(labels.sum()), "thresholds": {
            name: youden_threshold(labels, oof[name]) for name in MODELS
        },
        "protocol": {
            "models": list(MODELS), "window": "first 24 hours after hospital admission",
            "selection": "Youden using five patient-grouped development OOF scores, >= threshold",
            "ties": "highest finite threshold",
            "warning": "OOF cutoff is transferred to a full-development model; model/score scale "
                       "can differ across fits, especially autoencoder reconstruction errors.",
            "evaluation": "historical previously inspected test; not independent confirmation",
            "test_rule": "do not select models or alter thresholds using test outcomes",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=OUTPUT_ROOT / "panel-export/development.npz")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "final-thresholds")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Repository outputs must be under ignored outputs/.")
    if destination.exists():
        raise FileExistsError("Choose a new threshold output directory.")
    arrays = load_panel_input(args.input_file)
    torch.set_num_threads(2)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    log = destination / "training.log"
    with log.open("x") as stream, redirect_stdout(stream):
        log.chmod(0o600)
        report = development_thresholds(arrays)
    digest = hashlib.sha256()
    for key in sorted(KEYS):
        digest.update(arrays[key].tobytes())
    report["development_arrays_sha256"] = digest.hexdigest()
    report["versions"] = {name: version(name) for name in ("numpy", "torch", "scikit-learn")}
    target = destination / "thresholds.json"
    save_json(target, report)
    target.chmod(0o600)
    print(f"Development-only thresholds saved to {target}.")


if __name__ == "__main__":
    main()
