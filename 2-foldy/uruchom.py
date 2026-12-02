"""
Etap 2 jednym poleceniem, z katalogu głównego repo:

    python 2-foldy/uruchom.py                  # sprawdza zamrożony przydział i listy ukrytych, liczy grupy
                                               # braków i imputację czterech układów roboczych (38 cech)
    python 2-foldy/uruchom.py --zamroz         # nowa wersja danych z etapu 1: zamraża przydział i listy od nowa
    python 2-foldy/uruchom.py --bez-imputacji  # bez imputacji (kilka sekund)
    python 2-foldy/uruchom.py --test-koncowy   # zamiast układów roboczych układ końcowy: trening na foldach
                                               # roboczych, ocena na foldzie testowym; tylko do końcowego testu

Drugie uruchomienie daje identyczne pliki. Kroki, liczby i decyzje: 2-foldy/README.md.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etap2 import config  # noqa: E402
from etap2.grupy_brakow import zapisz_grupy  # noqa: E402
from etap2.imputacja import imputuj_uklady  # noqa: E402
from etap2.podzial import (PLIK_DIAGNOSTYKI, diagnostyka, etykiety_pacjentow, fold_testowy,  # noqa: E402
                           sciezka_do_zapisu, tabela_pacjentow, wczytaj_przydzial, wczytaj_rekordy,
                           zapisz_podzial, zbuduj_podzial)
from etap2.ukrywanie import wczytaj_ukrytych, zapisz_listy, zbuduj_listy_ukrytych  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Etap 2: przydział do foldów, listy ukrytych, grupy braków, imputacja")
    ap.add_argument("--zamroz", action="store_true",
                    help="zamroź od nowa przydział i listy ukrytych (nowa wersja danych z etapu 1)")
    ap.add_argument("--bez-imputacji", action="store_true", help="pomiń imputację")
    ap.add_argument("--test-koncowy", action="store_true",
                    help="zamiast układów roboczych imputuj układ końcowy (fold testowy); tylko do końcowego testu")
    args = ap.parse_args(argv)
    start = time.time()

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

    grupy = zapisz_grupy(rekordy, przydzial)
    mieszane = grupy[grupy["mieszana"]]
    print(f"[3] Grupy braków w foldach roboczych: {len(grupy)} grup, w tym {len(mieszane)} mieszanych "
          f"(co najmniej {config.MIN_W_GRUPIE} KOR i {config.MIN_W_GRUPIE} NEURO): {mieszane['NEURO'].sum():,} "
          f"z {grupy['NEURO'].sum():,} NEURO i {mieszane['KOR'].sum():,} z {grupy['KOR'].sum():,} KOR; "
          f"NEURO w grupach bez żadnego KOR: {grupy.loc[grupy['KOR'] == 0, 'NEURO'].sum():,}")

    if not args.bez_imputacji:
        print(f"[4] Imputacja MICE, zestaw {config.ZESTAW_CECH}, "
              f"{'układ końcowy' if args.test_koncowy else 'układy robocze'}:")
        imputuj_uklady(rekordy, przydzial, meta, zestaw=config.ZESTAW_CECH, test_koncowy=args.test_koncowy,
                       katalog_opisu=config.WYNIKI)
    print(f"\nGotowe w {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
