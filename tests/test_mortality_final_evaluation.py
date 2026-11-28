import numpy as np
import pytest

from database.postgres.audit_candidate_variables import source_queries
from src.mortality_development import prepare_development
from src.mortality_final_evaluation import evaluate_fixed, historical_split, run_evaluation


def example_split():
    summary = {"training_scaler_data_min": [2, 4, 6], "training_scaler_data_max": [4, 8, 12]}
    archive = {}
    for split, ids in (("train", ["a", "b"]), ("validation", ["c", "d"]), ("test", ["e", "f"])):
        x = np.zeros((2, 10, 6), dtype=np.float32)
        x[:, 0, :3] = 0.5
        x[:, 0, 3:] = 1
        archive.update({f"{split}_x": x, f"{split}_y": np.array([0, 1]),
                        f"{split}_patient_id": np.array(ids),
                        f"{split}_admission_id": np.array(ids)})
    development = prepare_development(archive, summary)
    development["observed"] = np.concatenate((development["observed"],
                                               np.full((4, 10, 4), np.nan)), axis=2)
    return archive, summary, development


def test_test_split_reconstructs_masks_and_rejects_patient_overlap():
    archive, summary, development = example_split()
    cohort, values = historical_split(archive, summary, development)
    assert cohort["label"].tolist() == [0, 1]
    np.testing.assert_array_equal(values[0, 0], [3, 6, 9])
    assert np.isnan(values[:, 1:]).all()
    archive["test_patient_id"][0] = "a"
    with pytest.raises(ValueError, match="patient splits overlap"):
        historical_split(archive, summary, development)


def test_fixed_threshold_and_bootstrap_handle_undefined_predictive_values():
    labels = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 2])
    scores = np.array([0.1, 0.8, 0.2, 0.9])
    result = evaluate_fixed(labels, groups, scores, 2.0, samples=50, seed=42)
    assert result["threshold"] == 2.0
    assert result["point_metrics"]["confusion_matrix"] == [[2, 0], [2, 0]]
    precision = result["confidence_intervals_95"]["precision"]
    assert precision["valid_replicates"] == 0
    assert precision["undefined_replicates"] == 50 - result["bootstrap"]["single_class_replicates_skipped"]
    assert precision["lower"] is None


def test_item_filter_is_applied_to_events_and_timing():
    base, _, summary, params = source_queries("labevents", "charttime", None, ["a"], ["p"], ["5223"])
    assert "e.itemid = ANY(%s)" in base.as_string()
    assert "e.itemid = ANY(%s)" in summary.as_string()
    assert params == (["a"], ["p"], ["5223"])


def test_evaluation_checks_freeze_before_opening_dataset(tmp_path, monkeypatch):
    def reject(*args):
        raise ValueError("invalid freeze")

    monkeypatch.setattr("src.mortality_final_evaluation.verify_frozen", reject)
    with pytest.raises(ValueError, match="invalid freeze"):
        run_evaluation(tmp_path, tmp_path, tmp_path, tmp_path / "nonexistent",
                       tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
