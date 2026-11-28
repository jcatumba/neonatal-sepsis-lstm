"""Development-only mortality prediction using a frozen pretrained LSTM encoder."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .mortality_autoencoder_study import ranking_metrics
from .mortality_comparison import fold_sequences, patient_folds
from .mortality_eval import reconstruction_scores
from .mortality_grud import summarize
from .mortality_model import MortalityAutoencoder, MortalityConfig, train_autoencoder
from .mortality_panel_study import KEYS, OUTPUT_ROOT, PANELS, ROOT, load_panel_input
from .mortality_panel_study import timing_sensitivity, validate_panel_input
from .utils import save_json, set_seed


SEED = 42
MLP_EPOCHS = 20
MLP_BATCH_SIZE = 32
MLP_LEARNING_RATE = 0.001


def encoder_representations(model: MortalityAutoencoder, inputs: np.ndarray) -> torch.Tensor:
    """Return the trained encoder's final hidden state, with no decoder or gradients."""
    model.eval()
    with torch.no_grad():
        encoded, _ = model.encoder_1(torch.from_numpy(inputs))
        _, (hidden, _) = model.encoder_2(encoded)
    return hidden[-1].detach()


def fit_head(encoder: MortalityAutoencoder, training_x: np.ndarray, labels: np.ndarray,
             *, seed: int, epochs: int = MLP_EPOCHS) -> tuple[nn.Module, list[float]]:
    if epochs < 1 or labels.shape != (len(training_x),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Head needs positive epochs and aligned binary labels.")
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    embeddings = encoder_representations(encoder, training_x)
    set_seed(seed)
    head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8),
                         nn.ReLU(), nn.Linear(8, 1))
    loader = DataLoader(
        TensorDataset(embeddings, torch.as_tensor(labels, dtype=torch.float32)),
        batch_size=MLP_BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(head.parameters(), lr=MLP_LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    head.train()
    history = []
    for _ in range(epochs):
        total_loss = 0.0
        for values, targets in loader:
            optimizer.zero_grad()
            loss = criterion(head(values).squeeze(-1), targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite supervised head loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(targets)
        history.append(total_loss / len(training_x))
    head.eval()
    return head, history


def compare_encoder_mlp(arrays: dict[str, np.ndarray], *, n_splits: int = 5,
                        pretrain_epochs: int = 10, head_epochs: int = MLP_EPOCHS) -> dict:
    validate_panel_input(arrays)
    observed, labels, groups = (arrays[key] for key in ("observed", "labels", "groups"))
    early, eligible = timing_sensitivity(observed)
    folds = list(patient_folds(labels, groups, n_splits, SEED))
    results = {}
    for window, data, keep in (
        ("main_24h", observed, np.ones(len(labels), dtype=bool)),
        ("sensitivity_21_6h", early, eligible),
    ):
        panel = data[:, :, PANELS["glucose_ph"]]
        coverage = np.zeros(len(labels), dtype=int)
        records = []
        for fold, (train, held) in enumerate(folds, 1):
            train, held = train[keep[train]], held[keep[held]]
            if (np.intersect1d(groups[train], groups[held]).size
                    or set(labels[train]) != {0, 1} or set(labels[held]) != {0, 1}):
                raise ValueError("Folds must be patient-disjoint with both outcomes.")
            print(f"{window}: fold {fold}/{n_splits}", flush=True)
            train_x, held_x = fold_sequences(panel[train], panel[held])
            seed = SEED + fold
            config = MortalityConfig(seed=seed, epochs=pretrain_epochs, device_preference="cpu")
            model, history = train_autoencoder(train_x, None, config)
            if len(history["train_loss"]) != pretrain_epochs:
                raise RuntimeError("Autoencoder did not complete its fixed pretraining epochs.")
            autoencoder_scores = reconstruction_scores(model, held_x)
            head, head_history = fit_head(model, train_x, labels[train], seed=seed, epochs=head_epochs)
            with torch.no_grad():
                supervised_scores = head(encoder_representations(model, held_x)).squeeze(-1).numpy()
            records.append({
                "fold": fold, "fit_admissions": len(train), "held_admissions": len(held),
                "held_deaths": int(labels[held].sum()),
                "head_training_loss": head_history,
                "metrics": {
                    "autoencoder": ranking_metrics(labels[held], autoencoder_scores),
                    "encoder_mlp": ranking_metrics(labels[held], supervised_scores),
                },
            })
            coverage[held] += 1
        if not np.array_equal(coverage, keep.astype(int)):
            raise RuntimeError("Each eligible admission must be evaluated exactly once.")
        contrasts = {}
        for metric in ("average_precision", "auroc"):
            deltas = np.array([record["metrics"]["encoder_mlp"][metric]
                               - record["metrics"]["autoencoder"][metric] for record in records])
            contrasts[metric] = {
                "mean_delta": float(deltas.mean()), "folds_above_autoencoder": int((deltas > 0).sum()),
            }
        results[window] = {
            "admissions": int(keep.sum()), "patients": int(np.unique(groups[keep]).size),
            "deaths": int(labels[keep].sum()), "excluded_admissions": int((~keep).sum()),
            "excluded_deaths": int(labels[~keep].sum()), "folds": records,
            "summary": summarize(records), "paired_contrasts": contrasts,
        }
    return {
        "test_accessed": False, "results": results,
        "protocol": {
            "endpoint": "same-hospitalization mortality at the 24-hour landmark",
            "markers": ["lactate", "total bilirubin", "creatinine", "glucose", "pH"],
            "folds": n_splits, "fold_seed": SEED, "training_seed": "42 plus 1-based fold",
            "preprocessing": "past-only fill and training-fold median and MinMax; masks retained",
            "pretraining": f"each fitting fold only; autoencoder observed MSE, {pretrain_epochs} fixed epochs",
            "encoder": "frozen final 32-dimensional hidden state; no decoder in supervised model",
            "head": {
                "layers": [32, 16, 8, 1], "activation": "ReLU", "loss": "unweighted BCEWithLogits",
                "epochs": head_epochs, "batch_size": MLP_BATCH_SIZE,
                "adam_lr": MLP_LEARNING_RATE, "gradient_clip": 1.0,
            },
            "sensitivity": "mask final lab bin before all fitting; common earlier-baseline subset",
            "metrics": "fold mean AP primary; AUROC secondary; paired differences descriptive",
            "selection": "fixed configuration, no tuning, threshold, checkpoint selection or final fit",
            "availability": "laboratory event time proxy, not verified result availability",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=OUTPUT_ROOT / "panel-export/development.npz")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "encoder-mlp-study")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Repository outputs must be under ignored outputs/.")
    if destination.exists():
        raise FileExistsError("Choose a new encoder-MLP study output directory.")
    arrays = load_panel_input(args.input_file)
    torch.set_num_threads(2)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    log = destination / "training.log"
    with log.open("x") as stream, redirect_stdout(stream):
        log.chmod(0o600)
        report = compare_encoder_mlp(arrays)
    digest = hashlib.sha256()
    for key in sorted(KEYS):
        digest.update(arrays[key].tobytes())
    report["development_arrays_sha256"] = digest.hexdigest()
    report["versions"] = {name: version(name) for name in ("numpy", "torch", "scikit-learn")}
    target = destination / "study.json"
    save_json(target, report)
    target.chmod(0o600)
    print(f"Development-only encoder-MLP comparison saved to {target}.")


if __name__ == "__main__":
    main()
