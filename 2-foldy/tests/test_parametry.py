"""
Testy parametrów etapu 2: liczba foldów i odsetek ukrytych chorych (--foldy, --udzial-ukrytych,
zmienne ETAP2_FOLDY i ETAP2_UDZIAL_UKRYTYCH).

Ustawienia są czytane przy imporcie etap2.config, więc warianty sprawdzamy w osobnych procesach.
Na danych syntetycznych w katalogu tymczasowym; nie czyta ani nie zapisuje 2-foldy/results/.

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_parametry.py
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ETAP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ETAP))
sys.path.insert(0, str(ETAP / "tests"))

import uruchom  # noqa: E402
from etap2 import config  # noqa: E402


def w_procesie(kod: str, **zmienne) -> dict:
    """Uruchamia kod w nowym procesie z podanymi zmiennymi środowiskowymi; kod drukuje JSON w ostatniej linii."""
    env = {k: v for k, v in os.environ.items() if k not in ("ETAP2_FOLDY", "ETAP2_UDZIAL_UKRYTYCH")}
    env.update(zmienne)
    wstep = f"import sys, json; sys.path[:0] = [{str(ETAP)!r}, {str(ETAP / 'tests')!r}]\n"
    wynik = subprocess.run([sys.executable, "-c", wstep + textwrap.dedent(kod)], env=env, cwd=ETAP.parent,
                           capture_output=True, text=True)
    if wynik.returncode != 0:
        raise AssertionError(f"proces zakończył się błędem:\n{wynik.stderr[-2000:]}")
    return json.loads(wynik.stdout.strip().splitlines()[-1])


def odrzuca(funkcja, wyjatek, opis):
    try:
        funkcja()
    except wyjatek:
        return
    raise AssertionError(f"przyjęto {opis}")


def test_domyslnie_piec_foldow_i_wynik_glowny():
    w = w_procesie("""
        from etap2 import config
        print(json.dumps({"foldy": config.LICZBA_FOLDOW, "udzial": config.UDZIAL_UKRYTYCH,
                          "domyslny": config.WARIANT_DOMYSLNY, "wyniki": str(config.WYNIKI),
                          "glowne": str(config.WYNIKI_GLOWNE)}))
    """)
    assert (w["foldy"], w["udzial"], w["domyslny"]) == (5, 0.3, True)
    assert w["wyniki"] == w["glowne"]


def test_wariant_ze_zmiennych_srodowiskowych_ma_osobne_katalogi_i_dziala_w_funkcjach():
    w = w_procesie("""
        from etap2 import config
        from etap2.podzial import fold_testowy, foldy_robocze, uklady
        from etap2.ukrywanie import zbuduj_listy_ukrytych
        from test_podzial import dane_testowe, podzial_testowy
        from etap2.podzial import etykiety_pacjentow, wczytaj_rekordy
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as tmp:
            sciezka = pathlib.Path(tmp) / "rekordy.csv"
            dane_testowe().to_csv(sciezka, index=False)
            df = wczytaj_rekordy(sciezka)
        pac, przydzial = podzial_testowy(df)          # domyślna liczba foldów z config
        listy = zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(df))
        chorzy = etykiety_pacjentow(df)
        f0 = int(chorzy[przydzial.reindex(chorzy.index) == 0].sum())
        print(json.dumps({"wariant": config.WARIANT, "domyslny": config.WARIANT_DOMYSLNY,
                          "wyniki": str(config.WYNIKI), "imputowane": str(config.FOLDY_IMPUTOWANE),
                          "warianty": str(config.WARIANTY), "foldy": sorted(int(f) for f in przydzial.unique()),
                          "testowy": fold_testowy(przydzial), "uklady": [u.nazwa for u in uklady(df, przydzial)],
                          "ukryci_f0": int(((listy.seed == 0) & (listy.fold == 0)).sum()), "chorzy_f0": f0,
                          "polecenie": config.polecenie_zamrozenia()}))
    """, ETAP2_FOLDY="4", ETAP2_UDZIAL_UKRYTYCH="0.4")
    assert (w["wariant"], w["domyslny"]) == ("foldy4_ukryci40", False)
    assert w["wyniki"] == str(Path(w["warianty"]) / "foldy4_ukryci40")
    assert w["imputowane"] == str(Path(w["wyniki"]) / "foldy_imputowane")
    assert w["foldy"] == [0, 1, 2, 3] and w["testowy"] == 3
    assert w["uklady"] == ["roboczy_0", "roboczy_1", "roboczy_2"]
    assert w["ukryci_f0"] == round(0.4 * w["chorzy_f0"])
    assert w["polecenie"] == "python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4 --zamroz"


def test_ustawienia_domyslne_podane_jawnie_to_wynik_glowny():
    w = w_procesie("""
        from etap2 import config
        print(json.dumps({"domyslny": config.WARIANT_DOMYSLNY}))
    """, ETAP2_FOLDY="5", ETAP2_UDZIAL_UKRYTYCH="0.30")
    assert w["domyslny"]


def test_nieprawidlowe_ustawienia_sa_odrzucane():
    for foldy, udzial in [(2, 0.5), (5, 0.0), (5, 1.0), (5, 0.455), (4.5, 0.5)]:
        odrzuca(lambda: config.sprawdz_ustawienia(foldy, udzial), ValueError, f"foldy={foldy}, udział={udzial}")
    config.sprawdz_ustawienia(3, 0.05)
    odrzuca(lambda: w_procesie("from etap2 import config", ETAP2_FOLDY="dwa"), AssertionError, "ETAP2_FOLDY=dwa")


def test_odczyt_odrzuca_zamrozenie_z_innymi_ustawieniami():
    """Ktoś zmienia ustawienia domyślne, ale nie zamraża od nowa: odczyt przydziału i list przerywa."""
    w = w_procesie("""
        import pathlib, tempfile
        from etap2 import podzial, ukrywanie
        from test_podzial import zamroz_testowo
        from etap2.podzial import etykiety_pacjentow, wczytaj_przydzial
        from etap2.ukrywanie import wczytaj_ukrytych, zapisz_listy, zbuduj_listy_ukrytych
        bledy = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            df, przydzial, meta = zamroz_testowo(tmp)                 # 4 foldy (ETAP2_FOLDY=4)
            zapisz_listy(zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(df)), meta, katalog=tmp)
            podzial.WYNIKI = ukrywanie.WYNIKI = tmp                   # jakby to był bieżący katalog wyników
            wczytaj_przydzial(tmp); wczytaj_ukrytych(katalog=tmp)     # zgodne ustawienia: bez błędu
            podzial.LICZBA_FOLDOW = 5
            try:
                wczytaj_przydzial(tmp)
            except RuntimeError as e:
                bledy["foldy"] = str(e)
            podzial.LICZBA_FOLDOW = 4
            ukrywanie.UDZIAL_UKRYTYCH = 0.5
            try:
                wczytaj_ukrytych(katalog=tmp)
            except RuntimeError as e:
                bledy["udzial"] = str(e)
        print(json.dumps(bledy))
    """, ETAP2_FOLDY="4", ETAP2_UDZIAL_UKRYTYCH="0.4")
    assert "ma 4 foldów, a ustawienia 5" in w.get("foldy", ""), w
    assert "40% ukrytych" in w.get("udzial", "") and "50%" in w["udzial"], w


def test_uruchom_przekazuje_parametry_i_odrzuca_konflikt_z_zaimportowanym_etap2():
    args = uruchom.argumenty(["--foldy", "4", "--udzial-ukrytych", "0.4", "--bez-imputacji"])
    assert (args.foldy, args.udzial_ukrytych, args.bez_imputacji) == (4, 0.4, True)
    przed = {k: os.environ.get(k) for k in ("ETAP2_FOLDY", "ETAP2_UDZIAL_UKRYTYCH")}
    try:
        odrzuca(lambda: uruchom.ustaw_wariant(args), SystemExit, "inne ustawienia niż w zaimportowanym etap2")
        uruchom.ustaw_wariant(uruchom.argumenty([]))                       # bez flag: bez konfliktu
        uruchom.ustaw_wariant(uruchom.argumenty(["--foldy", str(config.LICZBA_FOLDOW)]))
    finally:
        for k, v in przed.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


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
