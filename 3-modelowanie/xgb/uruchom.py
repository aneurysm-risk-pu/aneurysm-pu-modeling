"""
XGBoost na profilu pacjenta wspólną oceną etapu 3, ustawienia domyślne (bez strojenia). Z katalogu głównego:

    python 3-modelowanie/xgb/uruchom.py

Liczy wynik główny, warianty analizy wrażliwości z config.py i kontrolę tą samą metodą („wszystkie skróty”
z XGBoost) we wszystkich układach roboczych i dla wszystkich list ukrytych. Potem sprawdzian każdego wariantu
(najsilniejsza kontrola, w tym kontrola XGBoost z tego przebiegu, i kontrola tą samą metodą; bootstrap
w oknie dat), porównanie z kontrolami we wszystkich ocenach i ważność cech. Zapisuje:
  - 3-modelowanie/xgb/results/        (w gicie, bez identyfikatorów pacjentów),
  - data/processed/modelowanie/xgb/   (poza gitem, wyniki dla pacjentów puli).

Kontrole muszą być policzone wcześniej (python 3-modelowanie/kontrole/uruchom.py). Wariant bez NEUT, %NEUT,
NRBC i %NRBC ma osobną imputację 34 cech, wspólną z regresją: jeśli jej nie ma, skrypt liczy ją raz.
Liczba wątków (zmienna XGB_WATKI, domyślnie wszystkie rdzenie) nie zmienia wyniku.
"""

import sys
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))

from xgb import srodowisko  # noqa: E402

srodowisko.przygotuj()

import pandas as pd  # noqa: E402
import xgboost  # noqa: E402

import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.podzial import odcisk_pliku, sciezka_do_zapisu  # noqa: E402
from ocena import config as config_oceny  # noqa: E402
from ocena.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz  # noqa: E402
from ocena.sprawdzian import wczytaj_kontrole  # noqa: E402
from regresja.analiza import przygotuj_zestaw_bez_neut_nrbc  # noqa: E402
from xgb import analiza, config  # noqa: E402
from xgb.modele import modele as lista_modeli, watki, zestawy_xgb  # noqa: E402


def main() -> None:
    start = time.time()
    wyniki, predykcje_dir = config_oceny.katalogi(FOLDER)
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), ukryci chorzy "
          f"{config2.UDZIAL_UKRYTYCH:.0%}; ustawienia XGBoost z {config.DATA_ZAPISU} (xgboost {xgboost.__version__}, "
          f"{watki()} wątków); wyniki w {sciezka_do_zapisu(wyniki)}")
    z_kontroli, _ = wczytaj_kontrole()          # zatrzymuje się, jeśli kontrole policzono na innym etapie 2
    rekordy = etap2.wczytaj_rekordy()
    przygotuj_zestaw_bez_neut_nrbc(rekordy)

    modele, profile = lista_modeli()
    print(f"[1] XGBoost: wynik główny, {len(config.WARIANTY)} warianty i kontrola tą samą metodą w układach "
          f"roboczych × listach ukrytych:")
    m, predykcje, opis = przebieg(modele, zestawy=zestawy_xgb, profile=profile, postep=print)
    nazwy = [mm.nazwa for mm in modele if mm.nazwa != config.KONTROLA_TA_SAMA_METODA]
    z = wyniki_ziaren(m)

    print("[2] Sprawdzian każdego wariantu (bootstrap w oknie dat), porównanie z kontrolami i ważność cech:")
    wlasne = analiza.kontrole_z_przebiegu(z, predykcje, [config.KONTROLA_TA_SAMA_METODA])
    sprawdz = analiza.sprawdziany(predykcje, nazwy, wlasne, config.KONTROLA_TA_SAMA_METODA)
    porown = analiza.porownania(z, nazwy, pd.concat([z_kontroli, wlasne[0]], ignore_index=True))
    wazn = analiza.waznosc_cech(modele)

    opis["ustawienia_modeli"] = {"data_zapisu": config.DATA_ZAPISU, "wynik_glowny": config.WYNIK_GLOWNY,
                                 "xgb": config.XGB, "ziarno_xgb": config.ZIARNO_XGB, "warianty": config.WARIANTY,
                                 "kontrola_ta_sama_metoda": config.KONTROLA_TA_SAMA_METODA,
                                 "shap_dla": list(config.SHAP_DLA)}
    opis["imputacja_wariantow"] = {config.ZESTAW_BEZ_NEUT_NRBC: odcisk_pliku(
        config2.FOLDY_IMPUTOWANE / config.ZESTAW_BEZ_NEUT_NRBC / "opis_robocze.json")}
    opis["sprawdzian"] = {"miara": config_oceny.MIARA_SPRAWDZIANU, "losowan": config_oceny.LICZBA_BOOTSTRAPOW,
                          "poziom": config_oceny.POZIOM_PRZEDZIALU, "ziarno": config_oceny.ZIARNO_BOOTSTRAPU,
                          "kontrole_przebiegu": [config.KONTROLA_TA_SAMA_METODA]}
    opis["wersje"]["xgboost"] = xgboost.__version__
    zapisz(m, predykcje, opis, wyniki, predykcje_dir, "xgb")
    sprawdz.round(10).to_csv(wyniki / "sprawdzian.csv", index=False)
    porown.round(10).to_csv(wyniki / "porownanie.csv", index=False)
    wazn.round(10).to_csv(wyniki / "waznosc_cech.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    s = podsumuj(z)
    print("\n[3] R@5% na całej puli i bez części skrótów (średnia z 5 list ukrytych; dla całej puli zakres list):")
    kol = ["R@5%", "R@5% min", "R@5% max", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC"]
    print(s[kol].round(3).to_string())
    print(f"\n[4] Sprawdzian: {config_oceny.MIARA_SPRAWDZIANU}, {config_oceny.POZIOM_PRZEDZIALU:.0%} przedział "
          f"bootstrap ({config_oceny.LICZBA_BOOTSTRAPOW} losowań pacjentów z oknem dat):")
    print(sprawdz.drop(columns=["kontrola"]).round(3).to_string(index=False))
    glowny = sprawdz[(sprawdz["model"] == config.WYNIK_GLOWNY) & (sprawdz["porównanie"] == "najsilniejsza kontrola")].iloc[0]
    print(f"    Werdykt wyniku głównego względem „{glowny['kontrola']}”: {glowny['werdykt']}")
    print("\n[5] Ważność cech, wynik główny (20 dopasowań), 10 cech z największym udziałem w zysku podziałów:")
    w = wazn[wazn["model"] == config.WYNIK_GLOWNY].head(10)
    print(w[["cecha", "udział zysku", "udział zysku min", "udział zysku max", "|SHAP| średnio", "ranga SHAP",
             "skrót okresu badań"]].round(3).to_string(index=False))
    print(f"\nZapisano: {sciezka_do_zapisu(wyniki)} i {sciezka_do_zapisu(predykcje_dir)}. "
          f"Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
