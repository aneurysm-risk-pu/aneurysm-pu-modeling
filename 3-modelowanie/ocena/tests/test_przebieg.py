"""
Testy wspólnej oceny etapu 3: etykieta treningu i pula oceny na małych danych syntetycznych oraz przebieg
na zamrożonych wynikach etapu 2 (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/ocena/tests/test_przebieg.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ocena  # noqa: E402,F401  (dodaje 2-foldy do ścieżki)
import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from ocena.dane import etykieta_treningu, pula_oceny  # noqa: E402
from ocena.przebieg import LOSOWY, PROFIL, Model, przebieg, przewaga, wyniki_ziaren  # noqa: E402

# 8 pacjentów: 1-3 KOR, 4-8 chorzy; ukryci: 5 (trening) i 8 (ocena).
ETYKIETA = pd.Series([0, 0, 0, 1, 1, 1, 1, 1], index=range(1, 9))
UKRYCI = {5, 8}


def test_etykieta_treningu_ukryci_jako_nieoznaczeni():
    trening = pd.Index([1, 2, 4, 5, 6])
    y = etykieta_treningu(trening, ETYKIETA, UKRYCI)
    assert y.to_dict() == {1: 0, 2: 0, 4: 1, 5: 0, 6: 1}, "ukryty chory ma mieć 0, widoczny 1, KOR 0"


def test_pula_oceny_to_kor_i_ukryci():
    czesc_oceny = pd.Index([3, 7, 8])
    assert list(pula_oceny(czesc_oceny, ETYKIETA, UKRYCI)) == [3, 8], "widoczny chory (7) nie wchodzi do puli"


def test_brakujacy_zestaw_cech_zatrzymuje_przebieg():
    try:
        przebieg([Model("x", "nie ma takiego zestawu", None)])
    except AssertionError as e:
        assert "brak zestawów cech" in str(e)
        return
    except (FileNotFoundError, RuntimeError):
        return
    raise AssertionError("przebieg ruszył bez zestawu cech")


def test_przebieg_na_zamrozonych_wynikach_etapu_2():
    """Losowy ranking i model na profilu: pula to KOR i ukryci foldu oceny, losowy ranking daje około q,
    a przewaga modelu nad samym sobą wynosi zero."""
    try:
        etap2.wczytaj_ukrytych()
        etap2.wczytaj_profil(etap2.uklady(etap2.wczytaj_rekordy())[0].nazwa)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] brak zamrożonych wyników etapu 2: {e}")
        return
    profil = Model("regresja (profil)", "profil",
                   lambda ziarno: etap2.z_standaryzacja(LogisticRegression(max_iter=1000)))
    m, predykcje, opis = przebieg([LOSOWY, profil])
    ukryci = etap2.wczytaj_ukrytych()
    przydzial, _ = etap2.wczytaj_przydzial()
    assert int(przydzial.max()) not in set(przydzial.reindex(predykcje[config2.KOL_PACJENT]))
    for (model, z, uklad), g in predykcje.groupby(["model", "ziarno", "uklad"]):
        fold = int(uklad.split("_")[1])
        ukr = set(ukryci.loc[(ukryci["seed"] == z) & (ukryci["fold"] == fold), config2.KOL_PACJENT])
        assert ukr <= set(g[config2.KOL_PACJENT]), f"{model}, {uklad}, ziarno {z}: brak ukrytego w puli"
    z = wyniki_ziaren(m)
    assert abs(z.loc[z["model"] == LOSOWY.nazwa, "R@5%"].mean() - 0.05) < 0.02
    assert (przewaga(z, profil.nazwa, profil.nazwa).abs() < 1e-12).all().all()
    assert opis["etap2"]["regula_profilu"] == "mediana"
    assert "profile" not in opis, "bez wariantów profilu opis przebiegu ma być taki jak wcześniej"


def test_wariant_profilu_nie_moze_nazywac_sie_profil():
    try:
        przebieg([Model("x", PROFIL, None)], profile={PROFIL: {"regula": "srednia"}})
    except AssertionError as e:
        assert "profil domyślny" in str(e)
        return
    raise AssertionError("wariant nazwany jak profil domyślny został przyjęty")


def test_przebieg_z_wariantem_profilu():
    """Wariant profilu (pierwszy rekord) liczy się w każdym układzie z tych samych foldów po imputacji, ma te
    same pule co profil domyślny i trafia do opisu przebiegu."""
    try:
        etap2.wczytaj_profil(etap2.uklady(etap2.wczytaj_rekordy())[0].nazwa, regula="pierwszy_rekord")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] brak zamrożonych wyników etapu 2: {e}")
        return
    budowa = lambda ziarno: etap2.z_standaryzacja(LogisticRegression(max_iter=1000))  # noqa: E731
    wariant = {"profil pierwszy": {"regula": "pierwszy_rekord"}}
    m, predykcje, opis = przebieg([Model("mediana", PROFIL, budowa), Model("pierwszy", "profil pierwszy", budowa)],
                                  profile=wariant)
    assert opis["profile"] == wariant
    klucz = ["uklad", "ziarno", config2.KOL_PACJENT]
    a, b = (predykcje[predykcje["model"] == n].sort_values(klucz).reset_index(drop=True) for n in ("mediana", "pierwszy"))
    assert a[klucz].equals(b[klucz]), "te same pule oceny"
    assert not np.allclose(a["wynik"], b["wynik"]), "wariant profilu dał te same wyniki co mediana"
    try:
        przebieg([Model("x", "profil pierwszy", budowa)])
    except AssertionError as e:
        assert "brak zestawów cech" in str(e)
    else:
        raise AssertionError("wariant profilu użyty bez przekazania go w profile=")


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
