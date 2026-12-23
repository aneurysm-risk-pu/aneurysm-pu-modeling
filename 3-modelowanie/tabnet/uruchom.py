"""TabNet wspólną oceną etapu 3; uruchom z katalogu głównego repo."""

import sys
import time
from importlib.metadata import version
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from ocena import config as config_oceny  # noqa: E402  (dodaje 2-foldy do ścieżki)

import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.podzial import odcisk_pliku, sciezka_do_zapisu  # noqa: E402
from ocena.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz  # noqa: E402
from ocena.sprawdzian import wczytaj_kontrole  # noqa: E402
from regresja.analiza import przygotuj_zestaw_bez_neut_nrbc  # noqa: E402
from tabnet import analiza, config  # noqa: E402
from tabnet.modele import modele as lista_modeli, zestawy_tabnet  # noqa: E402


def main() -> None:
    start = time.time()
    wyniki, predykcje_dir = config_oceny.katalogi(FOLDER)
    wersja_tabnet = version("pytorch-tabnet")
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), "
          f"ukryci chorzy {config2.UDZIAL_UKRYTYCH:.0%}; TabNet {wersja_tabnet}, torch {torch.__version__}; "
          f"wyniki w {sciezka_do_zapisu(wyniki)}")
    z_kontroli, _ = wczytaj_kontrole()
    rekordy = etap2.wczytaj_rekordy()
    przygotuj_zestaw_bez_neut_nrbc(rekordy)

    modele, profile = lista_modeli()
    print(f"[1] TabNet: wynik główny, {len(config.WARIANTY)} warianty i kontrola tą samą metodą "
          "w układach roboczych × listach ukrytych:")
    m, predykcje, opis = przebieg(modele, zestawy=zestawy_tabnet, profile=profile, postep=print)
    nazwy = [mm.nazwa for mm in modele if mm.nazwa != config.KONTROLA_TA_SAMA_METODA]
    z = wyniki_ziaren(m)

    print("[2] Sprawdzian w oknie dat, porównanie z kontrolami i ważność cech:")
    wlasne = analiza.kontrole_z_przebiegu(z, predykcje, [config.KONTROLA_TA_SAMA_METODA])
    sprawdz = analiza.sprawdziany(predykcje, nazwy, wlasne)
    porown = analiza.porownania(z, nazwy, pd.concat([z_kontroli, wlasne[0]], ignore_index=True))
    wazn = analiza.waznosc_cech(modele)

    opis["ustawienia_modeli"] = {
        "data_zapisu": config.DATA_ZAPISU, "wynik_glowny": config.WYNIK_GLOWNY,
        "tabnet": config.TABNET, "ziarno_tabnet": config.ZIARNO_TABNET,
        "walidacja": config.WALIDACJA, "max_epochs": config.MAX_EPOCHS, "patience": config.PATIENCE,
        "batch_size": config.BATCH_SIZE, "virtual_batch_size": config.VIRTUAL_BATCH_SIZE,
        "num_workers": config.NUM_WORKERS, "torch_threads": config.TORCH_THREADS,
        "warianty": config.WARIANTY, "kontrola_ta_sama_metoda": config.KONTROLA_TA_SAMA_METODA,
    }
    opis["imputacja_wariantow"] = {
        config.ZESTAW_BEZ_NEUT_NRBC: odcisk_pliku(
            config2.FOLDY_IMPUTOWANE / config.ZESTAW_BEZ_NEUT_NRBC / "opis_robocze.json")
    }
    opis["sprawdzian"] = {
        "miara": config_oceny.MIARA_SPRAWDZIANU, "losowan": config_oceny.LICZBA_BOOTSTRAPOW,
        "poziom": config_oceny.POZIOM_PRZEDZIALU, "ziarno": config_oceny.ZIARNO_BOOTSTRAPU,
        "kontrole_przebiegu": [config.KONTROLA_TA_SAMA_METODA],
    }
    opis["wersje"]["pytorch-tabnet"] = wersja_tabnet
    opis["wersje"]["torch"] = torch.__version__
    zapisz(m, predykcje, opis, wyniki, predykcje_dir, "tabnet")
    sprawdz.round(10).to_csv(wyniki / "sprawdzian.csv", index=False)
    porown.round(10).to_csv(wyniki / "porownanie.csv", index=False)
    wazn.round(10).to_csv(wyniki / "waznosc_cech.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    s = podsumuj(z)
    kol = ["R@5%", "R@5% min", "R@5% max", "R@5% okno dat", "R@5% grupy braków",
           "R@5% grupy liczby rekordów", "AUC"]
    print("\n[3] R@5% (średnia z 5 list ukrytych; dla całej puli zakres list):")
    print(s[kol].round(3).to_string())
    print(f"\nZapisano: {sciezka_do_zapisu(wyniki)} i {sciezka_do_zapisu(predykcje_dir)}. "
          f"Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
