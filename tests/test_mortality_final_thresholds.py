import numpy as np
import pytest

from src import mortality_final_thresholds as final


def test_thresholds_use_out_of_fold_scores_and_reject_missing_models(monkeypatch):
    n = 20
    observations = np.ones((n, 10, 7))
    observations[:, :, 0] = np.arange(n)[:, None]
    labels = np.tile([0, 1], n // 2)
    groups = np.arange(n)
    arrays = {"observed": observations, "labels": labels, "groups": groups}
    calls = []

    def fake_scores(train, y, held, *, seed):
        assert not set(train[:, 0, 0]) & set(held[:, 0, 0])
        calls.append(seed)
        return {name: held[:, 0, 0] for name in final.MODELS}

    monkeypatch.setattr(final, "fold_scores", fake_scores)
    result = final.development_thresholds(arrays)
    assert calls == [43, 44, 45, 46, 47]
    assert set(result["thresholds"]) == set(final.MODELS)
    assert result["test_accessed"] is False
    monkeypatch.setattr(final, "fold_scores", lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="seven fixed models"):
        final.development_thresholds(arrays)
