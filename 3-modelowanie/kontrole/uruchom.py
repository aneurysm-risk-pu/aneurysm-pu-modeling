"""
Modele kontrolne, czyli poprzeczka dla modeli etapu 3 (#31). Z katalogu głównego repo:

    python 3-modelowanie/kontrole/uruchom.py

Liczy losowy ranking i każdy zestaw skrótów z regresją i z HGB we wszystkich układach roboczych i dla
wszystkich list ukrytych, ocenia je wspólną oceną (3-modelowanie/ocena) i zapisuje:
  - 3-modelowanie/kontrole/results/            (w gicie, bez identyfikatorów pacjentów),
  - data/processed/modelowanie/kontrole/       (poza gitem, wyniki dla pacjentów puli).

Wariant etapu 2 (ETAP2_FOLDY, ETAP2_UDZIAL_UKRYTYCH) zapisuje się poza gitem, obok wyniku etapu 2.
Drugie uruchomienie daje identyczne pliki.
"""

import sys
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))

import pandas as pd  # noqa: E402

from ocena import config  # noqa: E402
from ocena.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz  # noqa: E402
from kontrole.cechy import zestawy_cech  # noqa: E402
from kontrole.modele import KONTROLE, USTAWIENIA  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.podzial import sciezka_do_zapisu  # noqa: E402


def main() -> None:
    start = time.time()
    wyniki, predykcje_dir = config.katalogi(FOLDER)
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), ukryci chorzy "
          f"{config2.UDZIAL_UKRYTYCH:.0%}; wyniki w {sciezka_do_zapisu(wyniki)}")
    print(f"[1] Kontrole ({len(KONTROLE)}) w układach roboczych × listach ukrytych:")
    m, predykcje, opis = przebieg(KONTROLE, zestawy=zestawy_cech, postep=print)
    opis["ustawienia_modeli"] = USTAWIENIA
    zapisz(m, predykcje, opis, wyniki, predykcje_dir, "kontrole")

    s = podsumuj(wyniki_ziaren(m))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\n[2] Cała pula (wynik ziarna = foldy połączone; średnia z ziaren, dla R@5% także zakres):")
    print(s[["R@5%", "R@5% min", "R@5% max", "R@1%", "R@10%", "AUC"]].round(3).to_string())
    print("\n[3] R@5% bez części skrótów (pokrycie = jaka część ukrytych wchodzi do tej oceny):")
    kol = [k for k in s.columns if k.startswith("R@5% ") and k not in ("R@5% min", "R@5% max")]
    print(s[kol + [k for k in s.columns if k.startswith("pokrycie")]].round(3).to_string())
    print(f"\nZapisano. Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
