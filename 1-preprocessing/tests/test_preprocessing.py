"""
Testy etapu 1 (preprocessing.py).

Testy kroków działają na małych danych syntetycznych, w których znamy prawidłową odpowiedź.
Reguły wartości niemożliwych sprawdzają te same przypadki co testy przygotuj_dane.py
w aneurysm-data (3-sgkf-split/przygotowanie/tests/test_przygotowanie.py).
Testy pliku sprawdzają data/interim/rekordy.csv; bez tego pliku są pomijane.

Uruchomienie z katalogu głównego: python 1-preprocessing/tests/test_preprocessing.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preprocessing as pp  # noqa: E402

BADANIA = ["MCH", "HGB", "MCV", "RBC", "MCHC", "PLT", "HCT", "WBC", "RDW", "%BAZO", "BAZO", "EO", "%EO",
           "LYMPH", "%LYMPH", "%MONO", "MONO", "MPV", "KREA", "Na", "K", "%IG", "IG", "eGFR-MDRD", "eGFRCKD",
           "NEUT", "%NEUT", "%NRBC", "NRBC", "WPT", "GLU", "INR", "PT", "CRP", "WAPTT", "APTT"]
KOLUMNY_README = ["patient_id", "custom_id", "examination_date", "label", "patient_age", "patient_sex"] + BADANIA


def wartosci_testowe() -> pd.DataFrame:
    """Przypadki graniczne z testów przygotuj_dane.py: pacjenci 2–8."""
    return pd.DataFrame({
        "patient_id": [2, 3, 4, 5, 6, 7, 8],
        "custom_id": ["2-a", "3-a", "4-a", "5-a", "6-a", "7-a", "8-a"],
        "KREA":      [60.0, 20.0, 20.0, 0.9, 0.9, 12.0, 0.9],
        "eGFR-MDRD": [60.0, 60.0, 8.0, 60.0, 60.0, np.nan, 60.0],
        "K":         [4.0, 4.0, 4.0, 16.0, 12.0, 4.0, 4.0],
        "Na":        [140.0, 140.0, 140.0, 140.0, 140.0, 140.0, 75.0],
        "WBC":       [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 230.0],
    })


def wczytaj_rekordy():
    """Plik wynikowy etapu albo None, jeśli etap nie był jeszcze uruchomiony."""
    if not pp.REKORDY.exists():
        print("    [pominięty] brak data/interim/rekordy.csv: uruchom python 1-preprocessing/preprocessing.py")
        return None
    return pd.read_csv(pp.REKORDY, float_precision="round_trip")


def test_lista_wynikow_daje_srednia_a_ponizej_progu_wartosc_progu():
    assert pp.na_liczbe("{'values': ['1.0', '2.0']}") == 1.5
    assert pp.na_liczbe("{'values': ['4.2']}") == 4.2
    assert pp.na_liczbe(3.5) == 3.5
    assert pp.na_liczbe("<0.4") == 0.4
    assert pp.na_liczbe("<=0.4") == 0.4
    assert pp.na_liczbe(">120") == 120.0
    assert pp.na_liczbe("{'values': ['5.0', '<0.4']}") == 2.7
    for wpis in ("{'values': []}", "brak_danych", "{'values': ['abc']}"):
        assert np.isnan(pp.na_liczbe(wpis)), wpis


def test_historia_pacjenta_przycina_do_percentyla_najnowsze_rekordy():
    # 10 pacjentów z 1 rekordem i 1 pacjent (id=99) z 10 rekordami -> 90. percentyl = 1.0
    rekordy = [{"patient_id": i, "custom_id": f"{i}-a", "examination_date": "2020-01-01"} for i in range(1, 11)]
    for tydzien in range(1, 11):
        rekordy.append({
            "patient_id": 99,
            "custom_id": f"99-w{tydzien:02d}",
            "examination_date": f"2020-01-{tydzien:02d}",
        })
    d = pd.DataFrame(rekordy)

    wynik, info = pp.historia_pacjenta(d, percentyl=0.90)
    assert info["limit_rekordow_na_pacjenta_p90"] == 1
    assert info["pacjenci_przycieci"] == 1
    assert len(wynik) == 11
    # Dla pacjenta 99 powinien zostać najnowszy rekord (z 2020-01-10)
    ostatni_99 = wynik[wynik["patient_id"] == 99]["custom_id"].iloc[0]
    assert ostatni_99 == "99-w10"


def test_pacjent_z_obu_grup_znika_z_obu():
    kor = pd.DataFrame({"patient_id": [1, 1, 2], "custom_id": ["1-a", "1-b", "2-a"]})
    neuro = pd.DataFrame({"patient_id": [1, 3], "custom_id": ["1-c", "3-a"]})
    wynik = pp.usun_pacjentow_z_obu_grup({"KOR": kor, "NEURO": neuro})
    assert list(wynik["KOR"]["custom_id"]) == ["2-a"]
    assert list(wynik["NEURO"]["custom_id"]) == ["3-a"]


def test_wiek_18_100_i_znana_plec():
    d = pd.DataFrame({"patient_id": range(6),
                      "patient_age": [17.9, 18.0, 100.0, 100.1, np.nan, 50.0],
                      "patient_sex": [1.0, 0.0, 1.0, 0.0, 1.0, np.nan]})
    wynik = pp.filtruj_wiek_i_plec(d)
    assert list(wynik["patient_id"]) == [1, 2]
    assert wynik["patient_sex"].dtype.kind == "i", "płeć jako liczba całkowita"


def test_ujemne_zera_i_odsetki_ponad_100_na_brak():
    d = pd.DataFrame({"PLT": [-1.0, 0.0, 250.0], "%NRBC": [0.0, 101.0, 50.0], "NRBC": [0.0, 0.0, 1.0]})
    wynik, licznik = pp.usun_bledne_wartosci(d)
    assert wynik["PLT"].isna().tolist() == [True, True, False], "PLT: ujemne i zero znikają"
    assert wynik["%NRBC"].isna().tolist() == [False, True, False], "%NRBC: zero zostaje, 101% znika"
    assert wynik["NRBC"].notna().all(), "NRBC: zero jest możliwym wynikiem"
    assert list(licznik.values()) == [1, 1, 1]


def test_wartosci_niemozliwe_na_brak_a_skrajne_mozliwe_zostaja():
    wynik, licznik = pp.usun_wartosci_niemozliwe(wartosci_testowe())
    w = wynik.set_index("custom_id")
    assert np.isnan(w.loc["2-a", "KREA"]), "KREA > 50 musi zniknąć"
    assert np.isnan(w.loc["3-a", "KREA"]), "KREA 20 przy eGFR 60 to sprzeczność"
    assert w.loc["4-a", "KREA"] == 20.0, "KREA 20 przy eGFR 8 jest wiarygodne (niewydolność nerek)"
    assert w.loc["7-a", "KREA"] == 12.0, "bez eGFR nie ma podstaw do uznania KREA 12 za sprzeczne"
    assert np.isnan(w.loc["5-a", "K"]) and w.loc["6-a", "K"] == 12.0, "K 16 znika, K 12 zostaje"
    assert np.isnan(w.loc["8-a", "Na"]), "Na 75 znika"
    assert w.loc["8-a", "WBC"] == 230.0, "WBC 230 (np. białaczka) zostaje"
    assert sum(licznik.values()) == 4


def test_reguly_zmieniaja_tylko_wskazane_komorki():
    zrodlo = wartosci_testowe()
    wynik, _ = pp.usun_wartosci_niemozliwe(zrodlo)
    assert len(wynik) == len(zrodlo), "reguły nie usuwają rekordów"
    zmienione = {("2-a", "KREA"), ("3-a", "KREA"), ("5-a", "K"), ("8-a", "Na")}
    a, b = zrodlo.set_index("custom_id"), wynik.set_index("custom_id")
    for cid in a.index:
        for kol in a.columns:
            if (cid, kol) not in zmienione:
                x, y = a.loc[cid, kol], b.loc[cid, kol]
                assert (pd.isna(x) and pd.isna(y)) or x == y, f"zmieniona komórka spoza reguł: {cid} {kol}"


def test_wynik_nie_zalezy_od_kolejnosci_wierszy():
    zrodlo = wartosci_testowe()
    a = pp.usun_wartosci_niemozliwe(zrodlo)[0].sort_values("custom_id").reset_index(drop=True)
    b = pp.usun_wartosci_niemozliwe(zrodlo.iloc[::-1].reset_index(drop=True))[0]
    pd.testing.assert_frame_equal(a, b.sort_values("custom_id").reset_index(drop=True))


def test_regula_60_proc_brakow():
    kor = pd.DataFrame({"patient_id": [1, 2, 3, 4, 5], "A": [1.0, 1.0, 1.0, 1.0, np.nan],
                        "B": [1.0, 1.0, 1.0, np.nan, np.nan], "C": [1.0] * 5, "X": [1.0] * 5})
    neuro = pd.DataFrame({"patient_id": [6, 7, 8], "A": [1.0] * 3, "B": [1.0] * 3, "C": [1.0] * 3,
                          "X": [np.nan, np.nan, 1.0]})
    wynik, usuniete = pp.usun_braki_ponad_60({"KOR": kor, "NEURO": neuro})
    assert list(usuniete.index) == ["X"], "X: 67% braków w NEURO, więc znika z obu grup"
    assert list(wynik["KOR"].columns) == ["patient_id", "A", "B", "C"]
    assert list(wynik["KOR"]["patient_id"]) == [1, 2, 3, 4], "pacjent 5: brak 2 z 3 pozostałych badań"
    assert list(wynik["NEURO"]["patient_id"]) == [6, 7, 8]


def test_plik_kolumny_zgodne_z_readme():
    r = wczytaj_rekordy()
    if r is None:
        return
    assert list(r.columns) == KOLUMNY_README


def test_plik_pacjent_tylko_w_jednej_grupie():
    r = wczytaj_rekordy()
    if r is None:
        return
    assert set(r["label"]) == {0, 1}
    assert (r.groupby("patient_id")["label"].nunique() == 1).all(), "pacjent w obu grupach"


def test_plik_bez_wartosci_ujemnych_i_niemozliwych():
    r = wczytaj_rekordy()
    if r is None:
        return
    x = r[BADANIA]
    assert not (x < 0).any().any(), "wartości ujemne"
    assert not (x[[c for c in BADANIA if c not in pp.ZERO_MOZLIWE]] == 0).any().any(), "zera, gdzie nie są możliwe"
    assert not (x[[c for c in BADANIA if c.startswith("%")]] > 100).any().any(), "odsetki powyżej 100%"
    assert not np.isinf(x.to_numpy()).any(), "wartości nieskończone"
    for _, opis, regula in pp.WARTOSCI_NIEMOZLIWE:
        assert not regula(r).any(), opis
    assert r["patient_age"].between(18, 100).all(), "wiek poza 18–100"
    assert set(r["patient_sex"]) <= {0, 1}, "płeć inna niż 0/1"


def test_plik_custom_id_unikalny_i_braki_do_60_proc():
    r = wczytaj_rekordy()
    if r is None:
        return
    assert r["custom_id"].is_unique
    assert (r[BADANIA].isna().mean(axis=1) <= pp.PROG_BRAKOW).all(), "rekord z ponad 60% braków"


def test_plik_historia_pacjenta_w_limicie():
    r = wczytaj_rekordy()
    if r is None:
        return
    podsumowanie = json.loads(pp.PODSUMOWANIE.read_text(encoding="utf-8"))
    if "historia_pacjenta_p90" not in podsumowanie:
        return
    for grupa, etykieta in pp.ETYKIETA.items():
        limit = podsumowanie["historia_pacjenta_p90"][grupa]["limit_rekordow_na_pacjenta_p90"]
        maks_w_pliku = r[r["label"] == etykieta].groupby("patient_id").size().max()
        assert maks_w_pliku <= limit, f"{grupa}: przekroczono limit historii ({maks_w_pliku} > {limit})"


def test_plik_i_podsumowanie_zgodne_z_kodem():
    r = wczytaj_rekordy()
    if r is None:
        return
    oczekiwany, podsumowanie = pp.przygotuj_rekordy()
    pd.testing.assert_frame_equal(r, oczekiwany, check_dtype=False)
    assert json.loads(pp.PODSUMOWANIE.read_text(encoding="utf-8")) == podsumowanie, "nieaktualne podsumowanie.json"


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
