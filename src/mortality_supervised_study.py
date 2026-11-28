"""Compare LSTM supervised initialization and nested, bounded GRU tuning."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .mortality_autoencoder_study import ranking_metrics
from .mortality_comparison import fold_sequences, patient_folds
from .mortality_grud import supervised_scores, summarize
from .mortality_model import MortalityAutoencoder, MortalityConfig, train_autoencoder
from .mortality_panel_study import KEYS, OUTPUT_ROOT, PANELS, ROOT, load_panel_input
from .mortality_panel_study import timing_sensitivity, validate_panel_input
from .utils import save_json, set_seed


@dataclass(frozen=True)
class GRUCandidate:
    name: str
    hidden: int
    epochs: int


GRU_CANDIDATES = (
    GRUCandidate("reference", 16, 20),
    GRUCandidate("smaller", 8, 20),
    GRUCandidate("shorter", 16, 10),
)


class SupervisedLSTM(nn.Module):
    def __init__(self, encoder: MortalityAutoencoder):
        super().__init__()
        self.encoder_1 = encoder.encoder_1
        self.encoder_2 = encoder.encoder_2
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8),
                                  nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder_1(x)
        _, (hidden, _) = self.encoder_2(encoded)
        return self.head(hidden[-1]).squeeze(-1)


def train_supervised_lstm(train_x: np.ndarray, labels: np.ndarray, *,
                          pretrained: bool, seed: int, supervised_epochs: int = 20) -> SupervisedLSTM:
    set_seed(seed)
    if pretrained:
        encoder, _ = train_autoencoder(
            train_x, None, MortalityConfig(seed=seed, epochs=10, device_preference="cpu"),
        )
    else:
        encoder = MortalityAutoencoder(train_x.shape[2] // 2)
    # Reset the seed so both conditions get identical head initialization and batch order.
    set_seed(seed)
    model = SupervisedLSTM(encoder)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.as_tensor(labels, dtype=torch.float32)),
        batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(supervised_epochs):
        for batch, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite supervised LSTM loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    return model


def lstm_scores(training: np.ndarray, labels: np.ndarray, held: np.ndarray, *,
                pretrained: bool, seed: int, supervised_epochs: int = 20) -> np.ndarray:
    train_x, held_x = fold_sequences(training, held)
    model = train_supervised_lstm(train_x, labels, pretrained=pretrained,
                                  seed=seed, supervised_epochs=supervised_epochs)
    with torch.no_grad():
        return model(torch.from_numpy(held_x)).numpy()


def gru_scores(training: np.ndarray, labels: np.ndarray, held: np.ndarray,
               candidate: GRUCandidate, seed: int) -> np.ndarray:
    return supervised_scores(
        training, labels, held, decay=False, seed=seed, epochs=candidate.epochs,
        hidden_size=candidate.hidden,
    )


def compare_supervised(arrays: dict[str, np.ndarray], *, outer_splits: int = 5,
                       inner_splits: int = 3) -> dict:
    validate_panel_input(arrays)
    observed, labels, groups = (arrays[key] for key in ("observed", "labels", "groups"))
    early, eligible = timing_sensitivity(observed)
    folds = list(patient_folds(labels, groups, outer_splits, 42))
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
                raise ValueError("Outer folds must be patient-disjoint with both outcomes.")
            print(f"{window}: outer fold {fold}", flush=True)
            inner_folds = list(patient_folds(labels[train], groups[train], inner_splits, 42 + fold))
            search = []
            for candidate in GRU_CANDIDATES:
                metrics = []
                for inner, (fit, valid) in enumerate(inner_folds, 1):
                    if np.intersect1d(groups[train[fit]], groups[train[valid]]).size:
                        raise ValueError("Inner folds must be patient-disjoint.")
                    prediction = gru_scores(panel[train[fit]], labels[train[fit]], panel[train[valid]],
                                            candidate, 42 + 100 * fold + inner)
                    metrics.append(ranking_metrics(labels[train[valid]], prediction))
                search.append({"candidate": candidate.name, "metrics": metrics,
                               "mean_ap": float(np.mean([m["average_precision"] for m in metrics]))})
            selected = max(range(len(search)), key=lambda index: search[index]["mean_ap"])
            chosen = GRU_CANDIDATES[selected]
            seed = 42 + fold
            predictions = {
                "lstm_pretrained": lstm_scores(panel[train], labels[train], panel[held],
                                               pretrained=True, seed=seed),
                "lstm_scratch": lstm_scores(panel[train], labels[train], panel[held],
                                            pretrained=False, seed=seed),
                "gru_reference": gru_scores(panel[train], labels[train], panel[held],
                                            GRU_CANDIDATES[0], seed),
            }
            predictions["gru_selected"] = (
                predictions["gru_reference"] if selected == 0 else
                gru_scores(panel[train], labels[train], panel[held], chosen, seed)
            )
            metrics = {name: ranking_metrics(labels[held], score) for name, score in predictions.items()}
            coverage[held] += 1
            records.append({
                "fold": fold, "fit_admissions": len(train), "held_admissions": len(held),
                "held_deaths": int(labels[held].sum()), "selected_gru": chosen.name,
                "inner_search": search, "metrics": metrics,
            })
        if not np.array_equal(coverage, keep.astype(int)):
            raise RuntimeError("Every eligible admission must appear exactly once.")
        contrasts = {}
        for left, right in (("lstm_pretrained", "lstm_scratch"), ("gru_selected", "gru_reference")):
            contrasts[f"{left}_vs_{right}"] = {}
            for metric in ("average_precision", "auroc"):
                delta = np.array([r["metrics"][left][metric] - r["metrics"][right][metric] for r in records])
                contrasts[f"{left}_vs_{right}"][metric] = {
                    "mean_delta": float(delta.mean()), "folds_above_reference": int((delta > 0).sum()),
                }
        results[window] = {
            "admissions": int(keep.sum()), "patients": int(np.unique(groups[keep]).size),
            "deaths": int(labels[keep].sum()), "excluded_admissions": int((~keep).sum()),
            "excluded_deaths": int(labels[~keep].sum()), "folds": records,
            "summary": summarize(records), "paired_contrasts": contrasts,
            "gru_selection_counts": {c.name: sum(r["selected_gru"] == c.name for r in records)
                                     for c in GRU_CANDIDATES},
        }
    return {
        "test_accessed": False, "results": results,
        "protocol": {
            "endpoint": "same-hospitalization mortality at 24h landmark",
            "panel": ["lactate", "total bilirubin", "creatinine", "glucose", "pH"],
            "outer_folds": outer_splits, "inner_folds": inner_splits,
            "fold_seeds": "outer 42; inner 42 plus outer fold",
            "training_seeds": "outer 42 plus fold; inner 42 plus 100*outer plus inner",
            "lstm": "same 64/32 encoder, 32/16/8/1 head, train all parameters 20 epochs; "
                    "pretrained alternative uses 10 autoencoder epochs on fitting fold only",
            "lstm_preprocessing": "fold-local median and MinMax, masks and past-only fill",
            "gru_candidates": [asdict(c) for c in GRU_CANDIDATES],
            "gru_selection": "inner-fold mean AP, ties favor reference then earlier candidate; "
                             "independent selection for each timing window",
            "gru_preprocessing": "per-fit observed mean/std and masks with past carry",
            "optimization": "supervised BCE, Adam 0.001, batch 32, gradient clip 1, fixed epochs",
            "sensitivity": "mask last lab bin before all fitting; common earlier-baseline subset",
            "metrics": "fold mean AP and AUROC; paired contrasts descriptive, no pooled scores",
            "limitations": "exploratory folds previously inspected, lab result time unavailable, "
                           "no calibration, threshold, model freeze or test evaluation",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=OUTPUT_ROOT / "panel-export/development.npz")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "supervised-study")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Repository outputs must be under ignored outputs/.")
    if destination.exists():
        raise FileExistsError("Choose a new supervised study output directory.")
    arrays = load_panel_input(args.input_file)
    torch.set_num_threads(2)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    log = destination / "training.log"
    with log.open("x") as stream, redirect_stdout(stream):
        log.chmod(0o600)
        report = compare_supervised(arrays)
    digest = hashlib.sha256()
    for key in sorted(KEYS):
        digest.update(arrays[key].tobytes())
    report["development_arrays_sha256"] = digest.hexdigest()
    report["versions"] = {name: version(name) for name in ("numpy", "torch", "scikit-learn")}
    target = destination / "study.json"
    save_json(target, report)
    target.chmod(0o600)
    print(f"Development-only supervised comparison saved to {target}.")


if __name__ == "__main__":
    main()
