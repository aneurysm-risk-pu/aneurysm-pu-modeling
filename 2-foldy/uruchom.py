"""
Etap 2 jednym poleceniem, z katalogu głównego repo:

    python 2-foldy/uruchom.py                  # sprawdza zamrożony przydział i listy ukrytych, liczy imputację
                                               # układów roboczych i zapisuje plik z danymi dla etapu 3
    python 2-foldy/uruchom.py --zamroz         # nowa wersja danych z etapu 1: zamraża przydział i listy od nowa
    python 2-foldy/uruchom.py --bez-imputacji  # to samo z imputacją policzoną wcześniej (kilka sekund)
    python 2-foldy/uruchom.py --test-koncowy   # zamiast układów roboczych układ końcowy: trening na foldach
                                               # roboczych, ocena na foldzie testowym; tylko do końcowego testu

Liczbę foldów i odsetek ukrytych można zmienić bez edycji kodu. Wariant inny niż domyślny (5 foldów,
30% ukrytych) trafia do data/processed/warianty_etapu2/<nazwa>/ i nie nadpisuje wyniku głównego:

    python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4 --zamroz   # pierwsze uruchomienie wariantu
    python 2-foldy/uruchom.py --foldy 4 --udzial-ukrytych 0.4            # kolejne: sprawdza zamrożenie

Drugie uruchomienie daje identyczne pliki. Kroki, liczby i decyzje: 2-foldy/README.md.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def argumenty(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Etap 2: przydział do foldów, listy ukrytych, imputacja, plik dla etapu 3")
    ap.add_argument("--zamroz", action="store_true",
                    help="zamroź od nowa przydział i listy ukrytych (nowa wersja danych z etapu 1 albo nowy wariant)")
    ap.add_argument("--bez-imputacji", action="store_true", help="nie licz imputacji od nowa")
    ap.add_argument("--test-koncowy", action="store_true",
                    help="zamiast układów roboczych imputuj układ końcowy (fold testowy); tylko do końcowego testu")
    ap.add_argument("--foldy", type=int, default=None,
                    help="liczba foldów razem z testowym (domyślnie 5: 4 robocze i 1 testowy)")
    ap.add_argument("--udzial-ukrytych", type=float, default=None,
                    help="odsetek chorych ukrywanych w każdym foldzie, np. 0.4 (domyślnie 0.3)")
    return ap.parse_args(argv)


def ustaw_wariant(args: argparse.Namespace) -> None:
    """Przekazuje --foldy i --udzial-ukrytych do etap2.config przez zmienne środowiskowe, zanim etap2 zostanie
    zaimportowany. Jeśli etap2 jest już zaimportowany z innymi ustawieniami, przerywa."""
    if args.foldy is not None:
        os.environ["ETAP2_FOLDY"] = str(args.foldy)
    if args.udzial_ukrytych is not None:
        os.environ["ETAP2_UDZIAL_UKRYTYCH"] = repr(args.udzial_ukrytych)
    if "etap2.config" in sys.modules:
        config = sys.modules["etap2.config"]
        if ((args.foldy is not None and args.foldy != config.LICZBA_FOLDOW)
                or (args.udzial_ukrytych is not None and args.udzial_ukrytych != config.UDZIAL_UKRYTYCH)):
            raise SystemExit("BŁĄD: etap2 jest już zaimportowany z innymi ustawieniami; uruchom w nowym procesie.")


def main(argv=None) -> None:
    args = argumenty(argv)
    ustaw_wariant(args)
    try:
        from etap2 import config
    except ValueError as blad:
        sys.exit(f"BŁĄD: {blad}")
    from etap2.dane_do_modeli import zapisz_dane_do_modeli
    from etap2.imputacja import imputuj_uklady
    from etap2.podzial import (PLIK_DIAGNOSTYKI, diagnostyka, etykiety_pacjentow, fold_testowy,
                               sciezka_do_zapisu, tabela_pacjentow, wczytaj_przydzial, wczytaj_rekordy,
                               zapisz_podzial, zbuduj_podzial)
    from etap2.ukrywanie import wczytaj_ukrytych, zapisz_listy, zbuduj_listy_ukrytych

    start = time.time()

    print(f"[0] Ustawienia: foldy {config.LICZBA_FOLDOW} (robocze {config.LICZBA_FOLDOW - 1}, testowy 1), "
          f"ukryci chorzy {config.UDZIAL_UKRYTYCH:.0%}; "
          + ("wynik główny w " if config.WARIANT_DOMYSLNY else f"wariant {config.WARIANT} w ")
          + sciezka_do_zapisu(config.WYNIKI))
    rekordy = wczytaj_rekordy(config.REKORDY)
    pac = tabela_pacjentow(rekordy)
    warstwy = pac["warstwa"].value_counts()
    print(f"[1] {sciezka_do_zapisu(config.REKORDY)}: {len(rekordy):,} rekordów, {len(pac):,} pacjentów, "
          f"{int(pac['label'].sum()):,} chorych; {len(warstwy)} warstw (najmniejsza: {warstwy.min()} pacjentów)")

    przydzial = zbuduj_podzial(rekordy, pac)
    diag = diagnostyka(rekordy, pac, przydzial)
    listy = zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(rekordy))
    if args.zamroz:
        zapisz_listy(listy, zapisz_podzial(rekordy, pac, przydzial, diag))
    try:
        zamrozony, meta = wczytaj_przydzial()
        zamrozone_listy = wczytaj_ukrytych(test_koncowy=True)
    except (FileNotFoundError, RuntimeError) as blad:
        sys.exit(f"BŁĄD: {blad}")
    if not zamrozony.sort_index().equals(przydzial.sort_index()):
        sys.exit("BŁĄD: przeliczony przydział różni się od zamrożonego (inne ustawienia albo wersje bibliotek?). "
                 "Sprawdź przyczynę; nowy przydział zapisuje dopiero --zamroz.")
    if not zamrozone_listy.equals(listy):
        sys.exit("BŁĄD: przeliczone listy ukrytych różnią się od zamrożonych. Sprawdź przyczynę; "
                 "nowe listy zapisuje dopiero --zamroz.")
    print(f"[2] {'Zamrożono' if args.zamroz else 'Zamrożony'} przydział (odcisk {meta['odcisk_przydzialu_sha256']}) "
          f"i listy ukrytych zgodne z przeliczeniem. Foldy, w tym testowy, w zmiennych podziału:")
    diag.to_csv(config.WYNIKI / PLIK_DIAGNOSTYKI, index=False)
    print(diag.to_string(index=False))
    robocze = listy[listy["fold"] != fold_testowy(przydzial)].groupby(["seed", "fold"]).size()
    print(f"    ukrytych chorych na fold roboczy i ziarno: {robocze.min()}–{robocze.max()} "
          f"({config.UDZIAL_UKRYTYCH:.0%}, ziarna {list(config.ZIARNA_UKRYWANIA)})")

    if not args.bez_imputacji:
        print(f"[3] Imputacja MICE, zestaw {config.ZESTAW_CECH}, "
              f"{'układ końcowy' if args.test_koncowy else 'układy robocze'}:")
        imputuj_uklady(rekordy, przydzial, meta, zestaw=config.ZESTAW_CECH, test_koncowy=args.test_koncowy,
                       katalog_opisu=config.WYNIKI)

    if not args.test_koncowy:
        plik = sciezka_do_zapisu(config.DANE_DO_MODELI)
        try:
            dane = zapisz_dane_do_modeli(rekordy, przydzial)
            print(f"[4] {plik}: {dane['pacjent'].nunique():,} pacjentów, {dane['fold_oceny'].nunique()} układy, "
                  f"{len(dane):,} wierszy; ten plik czytają notatniki etapu 3")
        except (FileNotFoundError, RuntimeError) as blad:
            print(f"[4] Nie zapisano {plik}: {blad}")
    print(f"\nGotowe w {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
