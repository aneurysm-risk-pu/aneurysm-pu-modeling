from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor


class AutoGluonPUAdapter:
    """Adapter AutoGluon"""

    def __init__(
        self,
        label: str = "target",
        presets: str = "medium_quality",
        eval_metric: str = "roc_auc",
        time_limit: int | None = 120,
        num_bag_folds: int = 0,
        verbosity: int = 0,
        seed: int = 42,
        keep_path: str | None = None,
        extra_fit_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.label = label
        self.presets = presets
        self.eval_metric = eval_metric
        self.time_limit = time_limit
        self.num_bag_folds = num_bag_folds
        self.verbosity = verbosity
        self.seed = seed
        self.keep_path = keep_path
        self.extra_fit_kwargs = extra_fit_kwargs or {}

        self._predictor: TabularPredictor | None = None
        self._tmp_dir: str | None = None

    def _make_df(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(X.shape[1])])
        if y is not None:
            df[self.label] = np.asarray(y, dtype=int)
        return df

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series) -> "AutoGluonPUAdapter":
        train_df = self._make_df(X, y)

        if self.keep_path is not None:
            save_path = Path(self.keep_path)
            save_path.mkdir(parents=True, exist_ok=True)
            path_str = str(save_path)
        else:
            self._tmp_dir = tempfile.mkdtemp(prefix="ag_pu_")
            path_str = self._tmp_dir

        self._predictor = TabularPredictor(
            label=self.label,
            problem_type="binary",
            eval_metric=self.eval_metric,
            path=path_str,
            verbosity=self.verbosity,
        )

        fit_kwargs: dict[str, Any] = {
            "presets": self.presets,
            "time_limit": self.time_limit,
            "num_bag_folds": self.num_bag_folds,
            "ag_args_fit": {"random_seed": self.seed},
        }
        fit_kwargs.update(self.extra_fit_kwargs)

        self._predictor.fit(train_data=train_df, **fit_kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._predictor is None:
            raise RuntimeError("Model nie został jeszcze wytrenowany (wywołaj fit przed predict_proba).")
        test_df = self._make_df(X)
        proba_df = self._predictor.predict_proba(test_df)
        # Zwracamy macierz [P(y=0), P(y=1)] zgodną ze standardem scikit-learn
        return proba_df[[0, 1]].to_numpy(dtype=float)

    def leaderboard(self, silent: bool = True) -> pd.DataFrame:
        if self._predictor is None:
            raise RuntimeError("Brak wytrenowanego modelu.")
        return self._predictor.leaderboard(silent=silent)

    def feature_importance(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series) -> pd.DataFrame:
        if self._predictor is None:
            raise RuntimeError("Brak wytrenowanego modelu.")
        df = self._make_df(X, y)
        return self._predictor.feature_importance(df)

    def cleanup(self) -> None:
        """Usuwa tymczasowy katalog z artefaktami AutoGluona, aby nie zapełnić dysku."""
        if self._tmp_dir and Path(self._tmp_dir).exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def __del__(self) -> None:
        self.cleanup()


def buduj_autogluon(
    presets: str = "medium_quality",
    eval_metric: str = "roc_auc",
    time_limit: int = 120,
    num_bag_folds: int = 5,
    seed: int = 42,
    extra_fit_kwargs: dict[str, Any] | None = None,
):
    """Fabryka zwracająca konstruktor modelu dla ocena.przebieg.Model."""

    def _budowa(ziarno=None) -> AutoGluonPUAdapter:
        # przebieg() przekazuje [ziarno_modeli, lista_ukrytych, fold_oceny]
        if ziarno is None:
            lokalny_seed = seed
        elif isinstance(ziarno, (list, tuple)):
            lokalny_seed = int(sum(int(x) * (1000 ** i) for i, x in enumerate(ziarno)))
        else:
            lokalny_seed = int(ziarno)

        return AutoGluonPUAdapter(
            presets=presets,
            eval_metric=eval_metric,
            time_limit=time_limit,
            num_bag_folds=num_bag_folds,
            seed=lokalny_seed,
            extra_fit_kwargs=extra_fit_kwargs,
        )

    return _budowa