"""
Sprawdzian 2 na foldach roboczych: pary skróty / skróty i wartości z pierwszego tygodnia we wspólnym okresie,
ocena w oknie dat na puli „wszyscy chorzy” (główna) i „ukryci chorzy”. Fold testowy nie bierze udziału.

    python 3-modelowanie/sprawdzian2/uruchom.py      # z katalogu głównego repo

Wyniki zbiorcze (bez identyfikatorów pacjentów) w 3-modelowanie/sprawdzian2/results, predykcje poza gitem
w data/processed/modelowanie/sprawdzian2.
"""

import json
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from xgb import srodowisko  # noqa: E402

srodowisko.przygotuj()

import numpy  # noqa: E402
import pandas  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402

import etap2  # noqa: E402
from etap2.config import KOL_DATA, KOL_PACJENT  # noqa: E402
from ocena import config as config_oceny  # noqa: E402
from ocena.dane import pacjenci_robocze  # noqa: E402
from ocena.przebieg import wejscie  # noqa: E402
from sprawdzian2 import config, modele  # noqa: E402
from xgb.config import XGB  # noqa: E402


def main():
    wyniki, katalog_predykcji = config_oceny.katalogi(FOLDER)
    wyniki.mkdir(parents=True, exist_ok=True)
    katalog_predykcji.mkdir(parents=True, exist_ok=True)
    rekordy = etap2.wczytaj_rekordy()
    przydzial, meta = etap2.wczytaj_przydzial()
    pac = pacjenci_robocze(rekordy, przydzial)
    robocze = rekordy[rekordy[KOL_PACJENT].isin(pac.index)]
    daty = robocze[KOL_DATA].between(config.OD, config.DO).groupby(robocze[KOL_PACJENT])
    if not daty.mean().ge(0.5).reindex(pac.index).equals(pac["w_oknie"]):
        raise ValueError("granice dat nie odtwarzają okna etapu 2")
    ukryci = etap2.wczytaj_ukrytych()
    predykcje, trening = modele.przebieg(robocze, pac, ukryci, fold_test=int(przydzial.max()))
    tabele = modele.ocena(predykcje, pac, ukryci, daty.all())
    tabele["trening"] = trening
    for nazwa, tabela in tabele.items():
        tabela.round(10).to_csv(wyniki / f"{nazwa}.csv", index=False)
    predykcje.to_parquet(katalog_predykcji / "sprawdzian2_predykcje.parquet", index=False)
    opis = {
        "data_zapisu_ustawien": config.DATA_ZAPISU, "okres": [config.OD, config.DO],
        "pary_glowne": config.PARY_GLOWNE, "pula_glowna": config.PULA_GLOWNA, "okno_glowne": config.OKNO_GLOWNE,
        "regresja": {**config.REGRESJA, "liczba_kwantyli": config.LICZBA_KWANTYLI, "wezly": config.WEZLY},
        "xgb": XGB, "ziarno_modeli": config.ZIARNO_MODELI,
        "bootstrap": {"losowania": config_oceny.LICZBA_BOOTSTRAPOW, "ziarno": config_oceny.ZIARNO_BOOTSTRAPU,
                      "poziom": config_oceny.POZIOM_PRZEDZIALU, "q": config_oceny.Q_GLOWNE},
        "uklady": sorted(predykcje["uklad"].unique()), "ziarna_ukrywania": sorted(int(z) for z in ukryci["seed"].unique()),
        "wejscie": wejscie(meta),
        "wersje": {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__,
                   "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (wyniki / "opis.json").write_text(json.dumps(opis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(tabele["sprawdzian"].to_string(index=False))


if __name__ == "__main__":
    main()
