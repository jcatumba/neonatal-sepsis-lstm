"""Local-only inference and synthetic demonstration data for mortality models."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from .mortality_comparison import complete_sequences
from .mortality_final_fit import model_scores
from .mortality_panel_study import OUTPUT_ROOT, load_panel_input


MODEL_NAMES = ("grud", "lstm_pretrained")
MARKERS = ("Lactato (mmol/L)", "Bilirrubina total (µmol/L)", "Creatinina (µmol/L)",
           "Glucosa (mmol/L)", "pH")
MODEL_DIR = OUTPUT_ROOT / "final-models"
DEMO_DIR = OUTPUT_ROOT / "presentation-demo-v3"
HIGH_COVERAGE_DIR = OUTPUT_ROOT / "presentation-demo-high-coverage"


def load_models(model_dir: Path = MODEL_DIR) -> tuple[dict, dict]:
    """Load only the trusted local artifact after verifying its recorded hash."""
    manifest = json.loads((model_dir / "manifest.json").read_text())
    model_path = model_dir / "models.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["model_file_sha256"]:
        raise ValueError("Frozen model artifact does not match its manifest.")
    if manifest["test_accessed"] is not False:
        raise ValueError("Model manifest is not development-only.")
    thresholds = {name: float(manifest["thresholds"][name]) for name in MODEL_NAMES}
    if not np.isfinite(list(thresholds.values())).all():
        raise ValueError("Frozen thresholds must be finite.")
    bundles = joblib.load(model_path)
    if not set(MODEL_NAMES).issubset(bundles):
        raise ValueError("Both frozen models must be present.")
    return {name: bundles[name] for name in MODEL_NAMES}, thresholds


def predict(observed: np.ndarray, models: dict, thresholds: dict) -> dict:
    observed = np.asarray(observed, dtype=float)
    if (observed.shape != (10, 5) or np.isinf(observed).any()
            or not np.isfinite(observed[:, :3]).any()):
        raise ValueError("Expected 10x5 observations with at least one original biomarker.")
    result = {}
    for name in MODEL_NAMES:
        score = float(model_scores(name, models[name], observed[None])[0])
        threshold = float(thresholds[name])
        if not np.isfinite(score) or not np.isfinite(threshold):
            raise ValueError("Model scores and thresholds must be finite.")
        result[name] = {"score": score, "threshold": threshold, "above": score >= threshold}
    return result


def gaussian_copula(
    fitting: np.ndarray, n: int, seed: int, *, observation_counts: tuple[int, ...] | None = None
) -> np.ndarray:
    """Generate completed sequences and masks jointly using a Gaussian copula."""
    if fitting.ndim != 3 or fitting.shape[1:] != (10, 5) or len(fitting) < 10 or n < 1:
        raise ValueError("Expected at least ten fitting sequences of shape 10x5.")
    if np.isinf(fitting).any() or not np.isfinite(fitting).any(axis=(0, 1)).all():
        raise ValueError("Each marker must have finite fitting observations.")
    medians = np.nanmedian(fitting, axis=(0, 1))
    completed = complete_sequences(fitting, medians).reshape(len(fitting), -1)
    masks = np.isfinite(fitting).reshape(len(fitting), -1).astype(float)
    data = np.column_stack((completed, masks))
    latent = np.empty_like(data)
    for column in range(data.shape[1]):
        latent[:, column] = ndtri((rankdata(data[:, column], method="average") - 0.5) / len(data))
    covariance = LedoitWolf().fit(latent).covariance_
    diagonal = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(diagonal, diagonal)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.zeros(data.shape[1]), correlation, size=n)
    probabilities = ndtr(draws)
    filled = np.empty((n, 50))
    for column in range(50):
        step, marker = divmod(column, 5)
        marginal = fitting[:, step, marker]
        marginal = marginal[np.isfinite(marginal)]
        if not len(marginal):
            raise ValueError("Every marker and bin requires fitting observations.")
        filled[:, column] = np.quantile(marginal, probabilities[:, column])
    frequencies = masks.mean(axis=0)
    if observation_counts is None:
        generated_mask = probabilities[:, 50:] > (1 - frequencies)
    else:
        if not observation_counts or any(count < 1 or count > 50 for count in observation_counts):
            raise ValueError("Observation counts must be between 1 and 50.")
        counts = np.resize(observation_counts, n)
        ranks = np.argsort(np.argsort(probabilities[:, 50:] - (1 - frequencies), axis=1), axis=1)
        generated_mask = ranks >= (50 - counts[:, None])
    return np.where(generated_mask, filled, np.nan).reshape(n, 10, 5)


def distance_features(observed: np.ndarray, means: np.ndarray, spreads: np.ndarray) -> np.ndarray:
    masks = np.isfinite(observed)
    values = np.where(masks, (observed - means) / spreads, 0)
    return np.column_stack((values.reshape(len(observed), -1), masks.reshape(len(observed), -1)))


def adjacent_correlation(data: np.ndarray, marker: int) -> float | None:
    first, second = data[:, :-1, marker].ravel(), data[:, 1:, marker].ravel()
    keep = np.isfinite(first) & np.isfinite(second)
    if keep.sum() < 3 or np.unique(first[keep]).size < 2 or np.unique(second[keep]).size < 2:
        return None
    return float(spearmanr(first[keep], second[keep]).statistic)


def quality_report(reference: np.ndarray, generated: np.ndarray) -> dict:
    markers = {}
    for marker, name in enumerate(MARKERS):
        real = reference[:, :, marker]
        synthetic = generated[:, :, marker]
        real_values = real[np.isfinite(real)]
        synthetic_values = synthetic[np.isfinite(synthetic)]
        if not len(real_values) or not len(synthetic_values):
            raise ValueError("Both datasets must contain observations for every marker.")
        markers[name] = {
            "ks": float(ks_2samp(real_values, synthetic_values).statistic),
            "observed_rate_development_holdout": float(np.isfinite(real).mean()),
            "observed_rate_synthetic": float(np.isfinite(synthetic).mean()),
            "adjacent_spearman_development_holdout": adjacent_correlation(reference, marker),
            "adjacent_spearman_synthetic": adjacent_correlation(generated, marker),
        }
    cross_marker = {}
    for first in range(5):
        for second in range(first + 1, 5):
            pair = []
            for data in (reference, generated):
                left, right = data[:, :, first].ravel(), data[:, :, second].ravel()
                keep = np.isfinite(left) & np.isfinite(right)
                correlation = None
                if keep.sum() >= 3 and np.unique(left[keep]).size > 1 and np.unique(right[keep]).size > 1:
                    correlation = float(spearmanr(left[keep], right[keep]).statistic)
                pair.append(correlation)
            cross_marker[f"{MARKERS[first]} / {MARKERS[second]}"] = {
                "development_holdout": pair[0], "synthetic": pair[1],
            }
    return {"markers": markers, "cross_marker_spearman": cross_marker}


def generate_cases(arrays: dict[str, np.ndarray], *, seed: int = 42, samples: int = 2000) -> tuple[np.ndarray, dict]:
    """Fit on grouped development subset, assess held-out development, never use outcomes."""
    observed, groups = arrays["observed"][:, :, :5], arrays["groups"]
    fitting, held = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
        observed, groups=groups))
    train, reference = observed[fitting], observed[held]
    generated = gaussian_copula(train, samples, seed)
    quality = quality_report(reference, generated)
    means = np.nanmean(train, axis=(0, 1))
    spreads = np.nanstd(train, axis=(0, 1))
    spreads = np.where(spreads > 0, spreads, 1)
    neighbors = NearestNeighbors(n_neighbors=1).fit(distance_features(train, means, spreads))
    reference_distance = neighbors.kneighbors(distance_features(reference, means, spreads))[0][:, 0]
    all_neighbors = NearestNeighbors(n_neighbors=1).fit(
        distance_features(np.concatenate((train, reference)), means, spreads))
    synthetic_distance = all_neighbors.kneighbors(distance_features(generated, means, spreads))[0][:, 0]
    floor = float(np.quantile(reference_distance, 0.05))
    eligible = ((np.isfinite(generated[:, :, :3]).sum(axis=(1, 2)) >= 4)
                & (synthetic_distance > floor))
    indices = np.flatnonzero(eligible)
    if not len(indices):
        raise ValueError("No generated case meets the prespecified observation and distance checks.")
    chosen = None
    for index in indices:
        base = generated[index].copy()
        masked = base.copy()
        positions = np.argwhere(np.isfinite(masked))
        for step, marker in positions[::2]:
            if marker >= 3 or np.isfinite(masked[:, :3]).sum() > 1:
                masked[step, marker] = np.nan
        masked_distance = float(all_neighbors.kneighbors(
            distance_features(masked[None], means, spreads))[0][0, 0])
        if masked_distance > floor:
            chosen = (index, base, masked, masked_distance)
            break
    if chosen is None:
        raise ValueError("No paired synthetic cases meet the prespecified distance checks.")
    index, base, masked, masked_distance = chosen
    report = {
        "method": "Gaussian copula with empirical marginals and Ledoit-Wolf shrinkage",
        "seed": seed, "generated_sequences": samples, "fit_admissions": len(train),
        "held_development_admissions": len(reference), "patient_disjoint": True,
        "labels_used": False, "test_accessed": False, "quality": quality,
        "distance_check": {
            "features": "zero-centered observed values and masks, standardized on fitting subset",
            "reference_fifth_percentile": floor,
            "base_case_nearest_development_distance": float(synthetic_distance[index]),
            "masked_case_nearest_development_distance": masked_distance,
            "selected_generated_index": int(index),
            "warning": "Heuristic only; no formal privacy or non-membership guarantee.",
        },
        "limitations": "Exploratory aggregate checks; no clinical validity or formal privacy guarantee.",
    }
    return np.stack((base, masked)), report


def generate_high_coverage_cases(
    arrays: dict[str, np.ndarray], *, seed: int = 42, samples: int = 2000
) -> tuple[np.ndarray, dict]:
    observed, groups = arrays["observed"][:, :, :5], arrays["groups"]
    fitting, held = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
        observed, groups=groups))
    train, reference = observed[fitting], observed[held]
    generated = gaussian_copula(train, samples, seed, observation_counts=(35, 38, 40))
    means = np.nanmean(train, axis=(0, 1))
    spreads = np.nanstd(train, axis=(0, 1))
    spreads = np.where(spreads > 0, spreads, 1)
    fitting_neighbors = NearestNeighbors(n_neighbors=1).fit(distance_features(train, means, spreads))
    reference_distance = fitting_neighbors.kneighbors(distance_features(reference, means, spreads))[0][:, 0]
    floor = float(np.quantile(reference_distance, 0.05))
    all_neighbors = NearestNeighbors(n_neighbors=1).fit(distance_features(observed, means, spreads))
    distances = all_neighbors.kneighbors(distance_features(generated, means, spreads))[0][:, 0]
    counts = np.isfinite(generated).sum(axis=(1, 2))
    selected = []
    for count in (35, 38, 40):
        eligible = np.flatnonzero(
            (counts == count) & (distances > floor)
            & np.isfinite(generated).any(axis=1).all(axis=1)
        )
        if not len(eligible):
            raise ValueError(f"No high-coverage case with {count} observations meets the checks.")
        selected.append(int(eligible[0]))
    cases = generated[selected]
    report = {
        "method": "Gaussian copula with empirical marginals; mask forced to 35, 38 or 40 cells "
                  "by ranking simulated mask scores relative to fitting frequencies",
        "seed": seed, "generated_sequences": samples, "fit_admissions": len(train),
        "held_development_admissions": len(reference), "patient_disjoint": True,
        "labels_used": False, "test_accessed": False,
        "selected_counts": counts[selected].tolist(),
        "selected_indices": selected,
        "quality": quality_report(reference, generated),
        "distance_check": {
            "reference_fifth_percentile": floor,
            "selected_nearest_development_distances": distances[selected].tolist(),
            "warning": "Heuristic only; no formal privacy or non-membership guarantee.",
        },
        "limitations": "Forced high coverage is atypical; exploratory checks do not establish "
                       "clinical realism, privacy, or model validity.",
    }
    return cases, report


def generate_to_directory(input_file: Path, output_dir: Path, *, high_coverage: bool = False) -> None:
    if output_dir.exists():
        raise FileExistsError("Choose a new private demo directory.")
    arrays = load_panel_input(input_file)
    cases, report = (generate_high_coverage_cases(arrays) if high_coverage else generate_cases(arrays))
    output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, payload in (("cases.json", {"cases": [
        [[float(value) if np.isfinite(value) else None for value in row] for row in case]
        for case in cases]}), ("quality.json", report)):
        target = output_dir / name
        descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate private synthetic demonstration cases.")
    parser.add_argument("--high-coverage", action="store_true", help="Generate three high-coverage cases.")
    args = parser.parse_args()
    destination = HIGH_COVERAGE_DIR if args.high_coverage else DEMO_DIR
    generate_to_directory(OUTPUT_ROOT / "panel-export/development.npz", destination,
                          high_coverage=args.high_coverage)
    print(f"Private illustrative cases and diagnostics saved in {destination}.")
