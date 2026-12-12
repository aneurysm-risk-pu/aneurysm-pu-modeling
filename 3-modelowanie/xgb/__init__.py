"""
XGBoost na profilu pacjenta (etap 3). Ustawienia (zapisane przed pierwszym uruchomieniem) są w config.py,
model i lista modeli w modele.py, strojenie Optuną w strojenie.py, a analizy wyniku (ważność cech,
sprawdziany) w analiza.py. Ocenia je wspólny pakiet ocena.

    python 3-modelowanie/xgb/uruchom.py       # ustawienia domyślne i warianty, z katalogu głównego repo
    python 3-modelowanie/xgb/stroj.py         # strojenie na foldach wewnętrznych i ocena po strojeniu

Folder nie nazywa się „xgboost”, bo zasłoniłby bibliotekę xgboost przy imporcie.
"""

import ocena  # noqa: F401  (dodaje 2-foldy do ścieżki)
