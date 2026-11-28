"""Evaluate the frozen models once on the previously inspected historical test."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from database.postgres.audit_candidate_variables import CANDIDATES, LAB, fetch_events, prepare_events
from database.postgres.build_mortality_dataset import COHORT_SQL, ENV_FILE, fetch_frame
from database.postgres.export_mortality_panels import extract_labs
from database.postgres.load_dataset import connect
from .mortality_development import prepare_development
from .mortality_eval import operating_metrics
from .mortality_final_fit import development_digest, model_scores
from .mortality_final_thresholds import MODELS
from .mortality_panel_study import OUTPUT_ROOT, ROOT, load_panel_input


def verify_frozen(model_dir: Path, threshold_file: Path, development_file: Path) -> tuple[dict, dict]:
    manifest = json.loads((model_dir / "manifest.json").read_text())
    model_path = model_dir / "models.joblib"
    threshold_bytes = threshold_file.read_bytes()
    thresholds = json.loads(threshold_bytes)
    if (manifest["test_accessed"] is not False or thresholds["test_accessed"] is not False
            or manifest["models"] != list(MODELS) or manifest["seed"] != 42
            or set(manifest["thresholds"]) != set(MODELS)
            or manifest["thresholds"] != thresholds["thresholds"]
            or not np.isfinite(list(manifest["thresholds"].values())).all()
            or hashlib.sha256(threshold_bytes).hexdigest() != manifest["threshold_file_sha256"]
            or hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["model_file_sha256"]):
        raise ValueError("Frozen model or threshold manifest mismatch.")
    arrays = load_panel_input(development_file)
    if (development_digest(arrays) != manifest["development_arrays_sha256"]
            or development_digest(arrays) != thresholds["development_arrays_sha256"]):
        raise ValueError("Frozen models and thresholds do not match development data.")
    models = joblib.load(model_path)
    if set(models) != set(MODELS):
        raise ValueError("Frozen artifact does not contain all seven models.")
    return manifest, models


def historical_split(archive, summary: dict, development: dict) -> tuple[pd.DataFrame, np.ndarray]:
    rebuilt = prepare_development(archive, summary)
    if not all(np.array_equal(rebuilt[key], development[key][:, :, :3] if key == "observed"
                              else development[key], equal_nan=True) for key in rebuilt):
        raise ValueError("The original development split does not match the frozen input.")
    patients = [archive[f"{split}_patient_id"] for split in ("train", "validation", "test")]
    admissions = [archive[f"{split}_admission_id"] for split in ("train", "validation", "test")]
    if any(np.intersect1d(patients[i], patients[j]).size for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Original patient splits overlap.")
    if len(np.unique(np.concatenate(admissions))) != sum(len(part) for part in admissions):
        raise ValueError("Original admission IDs are not unique.")
    x, y = archive["test_x"], archive["test_y"]
    if (x.ndim != 3 or x.shape[1:] != (10, 6) or not np.isfinite(x).all()
            or not np.isin(x[:, :, 3:], [0, 1]).all()
            or not (x[:, :, 3:].sum(axis=(1, 2)) > 0).all()
            or y.shape != (len(x),) or set(np.unique(y)) != {0, 1}
            or patients[2].shape != y.shape or admissions[2].shape != y.shape
            or np.any(patients[2] == "") or np.any(admissions[2] == "")):
        raise ValueError("Invalid aligned historical test arrays.")
    minimum = np.asarray(summary["training_scaler_data_min"], dtype=float)
    scale = np.asarray(summary["training_scaler_data_max"], dtype=float) - minimum
    scale[scale < 10 * np.finfo(scale.dtype).eps] = 1
    raw = x[:, :, :3].astype(float) * scale + minimum
    baseline = np.where(x[:, :, 3:] == 1, raw, np.nan)
    cohort = pd.DataFrame({"patient_id": patients[2].astype(str),
                           "admission_id": admissions[2].astype(str), "label": y})
    return cohort, baseline


def extract_test(connection, cohort: pd.DataFrame, baseline: np.ndarray, summary: dict) -> tuple[np.ndarray, dict]:
    admissions = cohort["admission_id"].tolist()
    patients = cohort["patient_id"].unique().tolist()
    manifest = fetch_frame(connection, """
        SELECT table_name, trim(source_sha256) AS sha256, imported_rows
        FROM picdb_v1_1_0.dataset_file_manifest
        WHERE table_name IN ('admissions', 'patients', 'labevents') ORDER BY table_name
    """)
    if manifest.to_dict(orient="records") != summary["source_manifest"]:
        raise ValueError("Database source manifest differs from the original dataset.")
    context = fetch_frame(connection, f"""
        SELECT * FROM ({COHORT_SQL}) eligible
        WHERE admission_id = ANY(%s) AND patient_id = ANY(%s)
    """, (admissions, patients))
    if context["admission_id"].duplicated().any() or len(context) != len(cohort):
        raise ValueError("Historical test admissions do not match the eligible database cohort.")
    matched = cohort.merge(context, on=["patient_id", "admission_id"], validate="one_to_one")
    if (len(matched) != len(cohort)
            or not np.array_equal(matched["label"], matched["hospital_death"])
            or matched["invalid_death_time"].any()):
        raise ValueError("Historical test patient/admission/outcome mappings changed.")
    items = [item for candidate in CANDIDATES if candidate.name in ("glucose_gas", "ph_gas")
             for item in candidate.items]
    frame, timing = fetch_events(connection, LAB, admissions, patients, items)
    events = prepare_events(frame, cohort)
    if len(events) != timing["first_24h_events"]:
        raise ValueError("Filtered laboratory event count mismatch.")
    extra, counts = extract_labs(events, cohort)
    return np.concatenate((baseline, extra[:, :, :2]), axis=2), {
        "glucose_gas": counts["glucose_gas"], "ph_gas": counts["ph_gas"],
    }


def evaluate_fixed(labels: np.ndarray, groups: np.ndarray, scores: np.ndarray, threshold: float,
                   *, samples: int = 1000, seed: int = 42) -> dict:
    if groups.shape != labels.shape or samples < 2:
        raise ValueError("Aligned patient groups and at least two bootstrap replicates are required.")
    point = operating_metrics(labels, scores, threshold)
    _, inverse = np.unique(groups, return_inverse=True)
    group_indices = [np.flatnonzero(inverse == group) for group in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    names = ("auroc", "average_precision", "sensitivity", "specificity", "precision",
             "negative_predictive_value", "accuracy", "alerts_per_100")
    values = {name: [] for name in names}
    invalid_class = 0
    for _ in range(samples):
        chosen = rng.integers(0, len(group_indices), size=len(group_indices))
        idx = np.concatenate([group_indices[group] for group in chosen])
        if len(np.unique(labels[idx])) < 2:
            invalid_class += 1
            continue
        result = operating_metrics(labels[idx], scores[idx], threshold)
        for name in names:
            if result[name] is not None:
                values[name].append(result[name])
    intervals = {}
    for name, valid in values.items():
        intervals[name] = {
            "lower": float(np.percentile(valid, 2.5)) if len(valid) >= 2 else None,
            "upper": float(np.percentile(valid, 97.5)) if len(valid) >= 2 else None,
            "valid_replicates": len(valid),
            "undefined_replicates": samples - invalid_class - len(valid),
        }
    return {
        "threshold": threshold, "threshold_source": "development_oof_youden",
        "threshold_comparison": "score >= threshold", "point_metrics": point,
        "confidence_intervals_95": intervals,
        "bootstrap": {"unit": "patient", "requested_replicates": samples, "seed": seed,
                      "single_class_replicates_skipped": invalid_class,
                      "conditioned_on_fitted_model_and_threshold": True},
    }


def run_evaluation(model_dir: Path, threshold_file: Path, development_file: Path,
                   dataset_dir: Path, env_file: Path, output_dir: Path) -> None:
    destination = output_dir.resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Repository outputs must be under ignored outputs/.")
    if destination.exists():
        raise FileExistsError("Choose a new historical evaluation output directory.")
    manifest, models = verify_frozen(model_dir, threshold_file, development_file)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    torch.set_num_threads(2)
    development = load_panel_input(development_file)
    summary = json.loads((dataset_dir / "summary.json").read_text())
    with np.load(dataset_dir / "dataset.npz", allow_pickle=False) as archive:
        cohort, baseline = historical_split(archive, summary, development)
    with connect(env_file.resolve()) as connection, connection.transaction():
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        connection.execute("SET LOCAL statement_timeout = '180s'")
        observed, counts = extract_test(connection, cohort, baseline, summary)
    labels = cohort["label"].to_numpy()
    groups = cohort["patient_id"].to_numpy()
    results = {}
    for name in MODELS:
        scores = model_scores(name, models[name], observed)
        results[name] = evaluate_fixed(labels, groups, scores, manifest["thresholds"][name])
    report = {
        "test_accessed": True, "historical_test_previously_inspected": True,
        "admissions": len(labels), "patients": int(np.unique(groups).size),
        "deaths": int(labels.sum()), "prevalence": float(labels.mean()),
        "patient_split_disjoint": True, "database_labels_and_eligibility_verified": True,
        "candidate_extraction": counts, "models": results,
        "model_file_sha256": manifest["model_file_sha256"],
        "threshold_file_sha256": manifest["threshold_file_sha256"],
        "limitations": [
            "Previously inspected historical test; not independent confirmation.",
            "OOF thresholds may not transfer to the score scale of a full-development fit.",
            "Laboratory event time is a proxy; result availability at 24h is unverified.",
            "Bootstrap intervals condition on fitted model and threshold.",
            "Research only; not for clinical use.",
        ],
    }
    target = destination / "metrics.json"
    descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Aggregate historical test evaluation saved to {target}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=OUTPUT_ROOT / "final-models")
    parser.add_argument("--threshold-file", type=Path, default=OUTPUT_ROOT / "final-thresholds/thresholds.json")
    parser.add_argument("--development-file", type=Path, default=OUTPUT_ROOT / "panel-export/development.npz")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "outputs/mortality-dataset")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "final-test")
    args = parser.parse_args()
    run_evaluation(args.model_dir, args.threshold_file, args.development_file,
                   args.dataset_dir, args.env_file, args.output_dir)


if __name__ == "__main__":
    main()
