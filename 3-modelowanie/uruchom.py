"""
Etap 3, część „ocena”: modele kontrolne, czyli poprzeczka dla modeli etapu 3. Z katalogu głównego repo:

    python 3-modelowanie/uruchom.py

Liczy losowy ranking i kontrole (#31) w każdym układzie roboczym i dla każdej listy ukrytych, ocenia je
wspólną funkcją oceny i zapisuje:
  - 3-modelowanie/results/kontrole_*.csv, kontrole_opis.json   (w gicie, bez identyfikatorów pacjentów),
  - data/processed/modelowanie/kontrole_predykcje.parquet      (poza gitem, wyniki dla pacjentów).

Wariant etapu 2 (ETAP2_FOLDY, ETAP2_UDZIAL_UKRYTYCH) zapisuje się poza gitem, obok wyniku etapu 2.
Drugie uruchomienie daje identyczne pliki. Zasady oceny: docs/3-modelowanie.md.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from etap3 import config  # noqa: E402
from etap3.kontrole import KONTROLE  # noqa: E402
from etap3.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.podzial import sciezka_do_zapisu  # noqa: E402


def main() -> None:
    start = time.time()
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), ukryci chorzy "
          f"{config2.UDZIAL_UKRYTYCH:.0%}; wyniki w {sciezka_do_zapisu(config.WYNIKI)}")
    print(f"[1] Kontrole ({len(KONTROLE)}) w układach roboczych × listach ukrytych:")
    m, predykcje, opis = przebieg(KONTROLE, postep=print)
    zapisz(m, predykcje, opis, "kontrole")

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
