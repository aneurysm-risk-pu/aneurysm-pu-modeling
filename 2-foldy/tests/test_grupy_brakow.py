"""
Testy grup pacjentów o podobnych brakach (#50, etap2/grupy_brakow.py).

Reguła na małych danych syntetycznych. Test bloków korzysta z listy kolumn etapu 1
(1-preprocessing/results/podsumowanie.json, w gicie), a test zapisanych grup z 2-foldy/results/
(pomijany bez niego).

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_grupy_brakow.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from etap2 import config  # noqa: E402
from etap2.grupy_brakow import czytaj_grupy, przypisz_grupy, tabela_grup, wczytaj_grupy_brakow  # noqa: E402
from etap2.podzial import fold_testowy, wczytaj_przydzial  # noqa: E402

P, R, E = config.KOL_PACJENT, config.KOL_REKORD, config.KOL_ETYKIETA
BADANIA = [c for kolumny in config.BLOKI.values() for c in kolumny]


def rekordy(zmierzone: dict, etykiety: dict) -> pd.DataFrame:
    """zmierzone: patient_id → lista rekordów, każdy jako lista zmierzonych badań."""
    wiersze = []
    for p, lista in zmierzone.items():
        for k, badania in enumerate(lista):
            wiersze.append({P: p, R: f"{p}-{k}", config.KOL_DATA: "2020-01-06", E: etykiety[p],
                            "patient_age": 60, "patient_sex": 1, **{b: (1.0 if b in badania else np.nan) for b in BADANIA}})
    return pd.DataFrame(wiersze)


PRZYKLAD = {
    1: [["HGB"], ["CRP"]],      # morfologia w jednym rekordzie, CRP w drugim
    2: [[]],                    # żadnego badania
    3: [BADANIA],               # wszystko
    4: [["NRBC", "KREA"]],      # rozmaz rozszerzony i nerki
}


def test_blok_wykonany_gdy_choc_jedna_cecha_w_ktorymkolwiek_rekordzie():
    grupy = przypisz_grupy(rekordy(PRZYKLAD, {1: 0, 2: 0, 3: 1, 4: 1}))
    # kolejność bloków: morfologia, rozmaz podstawowy, rozmaz rozszerzony, nerki, elektrolity, GLU, CRP, koagulologia
    assert grupy.to_dict() == {1: "10000010", 2: "00000000", 3: "11111111", 4: "00110000"}


def test_regula_nie_uzywa_etykiety():
    a = przypisz_grupy(rekordy(PRZYKLAD, {1: 0, 2: 0, 3: 1, 4: 1}))
    b = przypisz_grupy(rekordy(PRZYKLAD, {1: 1, 2: 1, 3: 0, 4: 0}))
    assert a.equals(b)


def test_wzorzec_z_zerem_na_poczatku_czytany_jako_tekst():
    with tempfile.TemporaryDirectory() as tmp:
        plik = Path(tmp) / "grupy.csv"
        pd.Series({7: "01111111", 8: "00000001"}, name="grupa").rename_axis(P).to_frame().to_csv(plik)
        assert czytaj_grupy(plik).to_dict() == {7: "01111111", 8: "00000001"}


def test_tabela_grup_mieszane_i_mediany():
    grupa = pd.Series(["11", "11", "11", "11", "10", "10"], index=range(6))
    etykieta = pd.Series([0, 0, 1, 1, 0, 0], index=range(6))
    n_rek = pd.Series([1, 3, 2, 4, 1, 1], index=range(6))
    t = tabela_grup(grupa, etykieta, n_rek, min_w_grupie=2)
    assert t.loc["11", ["KOR", "NEURO"]].tolist() == [2, 2] and bool(t.loc["11", "mieszana"])
    assert t.loc["10", ["KOR", "NEURO"]].tolist() == [2, 0] and not bool(t.loc["10", "mieszana"])
    assert t.loc["11", "mediana_rekordow_KOR"] == 2 and t.loc["11", "mediana_rekordow_NEURO"] == 3
    assert t.index.tolist() == ["11", "10"], "grupy w kolejności od największej liczby NEURO"


def test_bloki_pokrywaja_badania_z_etapu_1():
    kolumny = json.loads(config.PODSUMOWANIE_ETAPU_1.read_text(encoding="utf-8"))["kolumny"]
    badania = [c for c in kolumny if c not in config.META + config.DEMOGRAFIA]
    assert sorted(BADANIA) == sorted(badania), "BLOKI w config.py nie pokrywają badań z etapu 1"
    assert len(BADANIA) == len(set(BADANIA)) == 36


def test_zapisane_grupy_fold_testowy_tylko_z_flaga():
    if not (config.WYNIKI / "grupy_brakow_pacjenci.csv").exists() or not config.REKORDY.exists():
        print("    [pominięty] brak 2-foldy/results/grupy_brakow_pacjenci.csv: uruchom python 2-foldy/uruchom.py")
        return
    przydzial, _ = wczytaj_przydzial()
    wszystkie = wczytaj_grupy_brakow(test_koncowy=True)
    robocze = wczytaj_grupy_brakow()
    assert set(wszystkie.index) == set(przydzial.index)
    assert set(robocze.index) == set(przydzial.index[przydzial != fold_testowy(przydzial)])
    assert wszystkie.str.fullmatch("[01]{8}").all()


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
