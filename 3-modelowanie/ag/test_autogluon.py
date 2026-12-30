import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import AutoGluonPUAdapter


def test_adapter_fit_predict_proba() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=[f"c{i}" for i in range(5)])
    y = (X["c0"] + 0.5 * X["c1"] > 0).astype(int).to_numpy()

    model = AutoGluonPUAdapter(
        presets="medium_quality",
        time_limit=15,
        num_bag_folds=0,
        verbosity=0,
        extra_fit_kwargs={"excluded_model_types": ["NN_TORCH", "FASTAI", "CAT"]},
    )
    try:
        model.fit(X.iloc[:60], y[:60])
        proba = model.predict_proba(X.iloc[60:])
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        assert np.all((proba >= 0.0) & (proba <= 1.0))
    finally:
        model.cleanup()


if __name__ == "__main__":
    test_adapter_fit_predict_proba()
    print("OK: test_autogluon")