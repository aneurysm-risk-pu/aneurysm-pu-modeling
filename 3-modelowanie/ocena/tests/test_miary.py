"""
Testy funkcji oceny (#33, 3-modelowanie/ocena/miary.py) na małych, ręcznie policzonych przykładach. Nie potrzebują danych.

Siedem pierwszych testów przeniesiono bez zmian z aneurysm-data (pu-modeling-sprint6-lk,
5-modelowanie/tests/test_modelowanie.py). Testów układów foldów i list ukrytych nie przenosimy: te części
liczy teraz etap 2 i ma na nie własne testy (2-foldy/tests/test_podzial.py).

Uruchomienie z katalogu głównego: python 3-modelowanie/ocena/tests/test_miary.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ocena.miary import ocena_w_grupach, polacz, recall_hidden, recall_w_grupach  # noqa: E402

# Pula 10 pacjentów A..J, wynik malejący od A do J; ukryci: B i E.
PULA = pd.Series(np.linspace(1.0, 0.1, 10), index=list("ABCDEFGHIJ"))


def test_przyklad_reczny():
    # q = 20% -> górne 2 miejsca: A, B -> znaleziony 1 z 2 ukrytych
    assert recall_hidden(PULA, {"B", "E"}, 0.20) == 0.5
    # q = 50% -> górne 5: A..E -> obaj ukryci
    assert recall_hidden(PULA, {"B", "E"}, 0.50) == 1.0
    # q = 10% -> tylko A -> nikt
    assert recall_hidden(PULA, {"B", "E"}, 0.10) == 0.0


def test_remis_na_granicy_liczony_jako_wartosc_oczekiwana():
    # A = 0.9; B, C, D remis 0.5 (B ukryty); q = 20% -> 2 miejsca: A + 1 z 3 remisujących
    w = pd.Series([0.9, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], index=list("ABCDEFGHIJ"))
    assert abs(recall_hidden(w, {"B"}, 0.20) - 1 / 3) < 1e-12


def test_staly_wynik_daje_q():
    # model bez informacji (wszyscy remisują) -> dokładnie k / N
    w = pd.Series(0.3, index=list("ABCDEFGHIJ"))
    assert abs(recall_hidden(w, {"B", "E"}, 0.20) - 0.2) < 1e-12


def test_kolejnosc_wierszy_nie_ma_znaczenia():
    w = PULA.sample(frac=1, random_state=1)
    assert recall_hidden(w, {"B", "E"}, 0.20) == recall_hidden(PULA, {"B", "E"}, 0.20)


def test_brak_ukrytych_to_brak_miary_nie_zero():
    assert np.isnan(recall_hidden(PULA, set(), 0.05))


def test_losowy_ranking_srednio_q():
    rng = np.random.default_rng(0)
    idx = np.arange(2000)
    ukryci = set(range(100))
    r = [recall_hidden(pd.Series(rng.random(2000), index=idx), ukryci, 0.05) for _ in range(200)]
    assert abs(np.mean(r) - 0.05) < 0.01


def test_ocena_w_grupach_usuwa_skrot_grupy():
    # wynik = numer grupy (model zna tylko grupę). Grupa 1 to 40 pacjentów, w tym
    # wszyscy 20 ukrytych. Globalnie: 20 miejsc (10%) przypada na 40 remisujących
    # z grupy 1 -> oczekiwanie 10 ukrytych -> 0.5, czyli 5 razy więcej niż losowo.
    # W grupach model nic nie wie -> dokładnie q.
    idx = np.arange(200)
    grupa = pd.Series(np.where(idx < 40, 1, 0), index=idx)
    w = grupa.astype(float)
    ukryci = set(range(20))
    assert abs(recall_hidden(w, ukryci, 0.10) - 0.5) < 1e-12
    assert abs(ocena_w_grupach(w, ukryci, grupa, q=0.10) - 0.10) < 1e-12


# Nowe testy etapu 3.

def test_grupa_bez_kor_jest_pomijana():
    # Grupa 7 to sami ukryci (jak pacjenci z 7 rekordami, których nie ma w KOR): każdy ranking daje tam
    # około q, więc nie mówi nic o modelu. Grupa 1: 100 KOR i 10 ukrytych na samej górze rankingu.
    idx = np.arange(130)
    grupa = pd.Series(np.where(idx < 110, 1, 7), index=idx)
    ukryci = set(range(10)) | set(range(110, 130))
    w = pd.Series(-idx.astype(float), index=idx)          # najwyżej pacjenci 0..9
    t = recall_w_grupach(w, ukryci, grupa, 0.10)
    assert t.set_index("grupa").loc[7, "n_kor"] == 0 and t.set_index("grupa").loc[1, "n_kor"] == 100
    # grupa 1: 11 miejsc, 10 ukrytych na górze -> 1.0; grupa 7 pominięta (bez KOR)
    assert ocena_w_grupach(w, ukryci, grupa, q=0.10) == 1.0
    # bez warunku na KOR grupa 7 zaniżałaby wynik: (10 * 1.0 + 20 * 0.1) / 30
    assert abs(ocena_w_grupach(w, ukryci, grupa, q=0.10, min_kor=0) - 12 / 30) < 1e-12


def test_polacz_to_suma_odnalezionych_przez_sume_ukrytych():
    # fold A: 10 ukrytych, odnaleziono 5; fold B: 30 ukrytych, odnaleziono 7,5 (wartość oczekiwana)
    assert abs(polacz([0.5, 0.25], [10, 30]) - 12.5 / 40) < 1e-12
    # fold bez ukrytych (brak miary) nie zmienia wyniku
    assert abs(polacz([0.5, float("nan")], [10, 0]) - 0.5) < 1e-12
    assert np.isnan(polacz([float("nan")], [0]))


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
