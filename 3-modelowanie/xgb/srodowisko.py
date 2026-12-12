"""
XGBoost na macOS potrzebuje biblioteki OpenMP (libomp). Pakiet z pip szuka jej w Homebrew
(/opt/homebrew/opt/libomp). Jeśli jej tam nie ma, a skrypt uruchomiono z pliku .py, uruchamiamy go ponownie
z libomp, którą ma już scikit-learn (sklearn/.dylibs, przez DYLD_LIBRARY_PATH). Na Linuksie (Colab) i przy
zainstalowanym `brew install libomp` nic nie robi.

Wywołujemy przygotuj() na samym początku skryptu, przed pierwszym importem xgboost.
"""

import os
import sys
from pathlib import Path

ZMIENNA = "XGB_LIBOMP_Z_SKLEARN"
PODPOWIEDZ = ("XGBoost nie znalazł biblioteki OpenMP (libomp). Na macOS: `brew install libomp` albo uruchom skrypt "
              "jako plik .py (python 3-modelowanie/xgb/uruchom.py), a skrypt sam użyje libomp z scikit-learn.")


def xgboost_dziala() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:            # XGBoostError przy braku libomp
        sys.modules.pop("xgboost", None)
        return False


def przygotuj() -> None:
    if sys.platform != "darwin" or xgboost_dziala():
        return
    if os.environ.get(ZMIENNA) or not sys.argv or not sys.argv[0].endswith(".py"):
        raise RuntimeError(PODPOWIEDZ)
    import sklearn
    katalog = Path(sklearn.__file__).resolve().parent / ".dylibs"
    if not (katalog / "libomp.dylib").exists():
        raise RuntimeError(PODPOWIEDZ)
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(katalog), env.get("DYLD_LIBRARY_PATH")]))
    env[ZMIENNA] = "1"
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable] + sys.argv, env)
