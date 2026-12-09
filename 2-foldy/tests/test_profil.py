"""
Testy profilu pacjenta (#30, etap2/profil.py): reguły na małym przykładzie policzonym ręcznie oraz profil
zamrożonych układów roboczych (pomijany, jeśli nie ma foldów po imputacji).

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_profil.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import etap2  # noqa: E402
from etap2 import config  # noqa: E402
from etap2.profil import REGULY, profil  # noqa: E402

P, R, D, E = config.KOL_PACJENT, config.KOL_REKORD, config.KOL_DATA, config.KOL_ETYKIETA

# Pacjent 2: trzy rekordy podane nie po kolei; pacjent 1: jeden rekord z brakiem.
REKORDY = pd.DataFrame({
    P: [2, 1, 2, 2], R: ["c", "a", "b", "d"],
    D: pd.to_datetime(["2020-03-01", "2020-01-01", "2020-01-01", "2020-02-01"]),
    E: [1, 0, 1, 1],
    "HGB": [16.0, np.nan, 10.0, 12.0], "CRP": [np.nan, 1.0, 3.0, 5.0],
})


def test_mediana_na_pacjenta_braki_zostaja():
    p = profil(REKORDY)
    assert list(p.columns) == ["HGB", "CRP"] and list(p.index) == [1, 2]
    assert np.isnan(p.loc[1, "HGB"]) and p.loc[1, "CRP"] == 1.0
    assert p.loc[2, "HGB"] == 12.0 and p.loc[2, "CRP"] == 4.0


def test_reguly_ostatni_pierwszy_srednia():
    assert profil(REKORDY, regula="ostatni").loc[2].tolist() == [16.0, 5.0]       # ostatnia zmierzona wartość
    assert profil(REKORDY, regula="pierwszy_rekord").loc[2].tolist() == [10.0, 3.0]
    assert profil(REKORDY, regula="srednia").loc[2].tolist() == [38 / 3, 4.0]


def test_kolejnosc_wierszy_nie_ma_znaczenia():
    odwrotnie = REKORDY.iloc[::-1].reset_index(drop=True)
    for regula in REGULY:
        pd.testing.assert_frame_equal(profil(REKORDY, regula=regula), profil(odwrotnie, regula=regula))


def test_nieznana_regula_odrzucana():
    try:
        profil(REKORDY, regula="moda")
    except ValueError:
        return
    raise AssertionError("przyjęto nieznaną regułę")


def test_profil_zamrozonych_ukladow():
    """Jeden wiersz na pacjenta, bez braków, rozłączne trening i ocena, ci sami pacjenci co w układzie."""
    try:
        rekordy = etap2.wczytaj_rekordy()
        uklady = etap2.uklady(rekordy)
        X_tr, X_oc = etap2.wczytaj_profil(uklady[0].nazwa)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] brak foldów po imputacji: {e}")
        return
    u = uklady[0]
    assert set(X_tr.index) == set(rekordy[P].iloc[u.trening]) and set(X_oc.index) == set(rekordy[P].iloc[u.ocena])
    assert not set(X_tr.index) & set(X_oc.index)
    assert X_tr.index.is_unique and X_oc.index.is_unique
    assert not X_tr.isna().any().any() and not X_oc.isna().any().any()
    assert list(X_tr.columns) == etap2.kolumny_cech(rekordy)


if __name__ == "__main__":
    testy = [(nazwa, fn) for nazwa, fn in dict(globals()).items() if nazwa.startswith("test_")]
    bledy = 0
    for nazwa, fn in testy:
        try:
            fn()
            print(f"  OK   {nazwa}")
        except AssertionError as e:
            bledy += 1
            print(f"  BŁĄD {nazwa}: {e}")
    print(f"\n{len(testy) - bledy}/{len(testy)} testów przeszło")
    sys.exit(1 if bledy else 0)
