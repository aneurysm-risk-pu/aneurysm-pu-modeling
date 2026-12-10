"""
Regresja logistyczna na profilu pacjenta (model odniesienia) wspólną oceną etapu 3. Z katalogu głównego repo:

    python 3-modelowanie/regresja/uruchom.py

Liczy wynik główny i warianty analizy wrażliwości z config.py we wszystkich układach roboczych i dla wszystkich
list ukrytych, robi sprawdzian każdego wariantu (najsilniejsza kontrola i kontrola tą samą metodą, bootstrap
w oknie dat), porównanie z kontrolami we wszystkich ocenach i podsumowanie współczynników. Zapisuje:
  - 3-modelowanie/regresja/results/        (w gicie, bez identyfikatorów pacjentów),
  - data/processed/modelowanie/regresja/   (poza gitem, wyniki dla pacjentów puli).

Kontrole muszą być policzone wcześniej (python 3-modelowanie/kontrole/uruchom.py). Wariant bez NEUT, %NEUT,
NRBC i %NRBC ma osobną imputację 34 cech: jeśli jej nie ma, skrypt liczy ją raz (ok. 7 min, poza gitem,
w data/processed/foldy_imputowane/34_bez_NEUT_NRBC/). Drugie uruchomienie daje identyczne pliki.
"""

import sys
import time
import warnings
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))

import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from ocena import config as config_oceny  # noqa: E402  (dodaje 2-foldy do ścieżki)
from ocena.dane import etykieta_treningu, pacjenci_robocze, pula_oceny  # noqa: E402
from ocena.przebieg import podsumuj, przebieg, wyniki_ziaren, zapisz  # noqa: E402
from ocena.sprawdzian import wczytaj_kontrole  # noqa: E402
import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.config import KOL_PACJENT  # noqa: E402
from etap2.podzial import odcisk_pliku, sciezka_do_zapisu  # noqa: E402
from regresja import analiza, config  # noqa: E402
from regresja.modele import modele as lista_modeli  # noqa: E402


def kontrola_numeryczna(rekordy: pd.DataFrame) -> dict:
    """Kontrola ostrzeżeń matmul na pierwszym układzie roboczym i pierwszej liście ukrytych."""
    przydzial, _ = etap2.wczytaj_przydzial()
    uklad = etap2.uklady(rekordy, przydzial)[0]
    ukryci = etap2.wczytaj_ukrytych()
    z = int(ukryci["seed"].min())
    ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
    etykieta = pacjenci_robocze(rekordy, przydzial)["label"]
    X_tr, X_oc = etap2.wczytaj_profil(uklad.nazwa)
    pula = pula_oceny(X_oc.index, etykieta, ukr)
    wynik = analiza.kontrola_numeryczna(X_tr, etykieta_treningu(X_tr.index, etykieta, ukr), X_oc.loc[pula],
                                        ukryci=pula.isin(list(ukr)))
    return {"układ": uklad.nazwa, "ziarno ukrywania": z, **wynik}


def main() -> None:
    start = time.time()
    wyniki, predykcje_dir = config_oceny.katalogi(FOLDER)
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), ukryci chorzy "
          f"{config2.UDZIAL_UKRYTYCH:.0%}; ustawienia regresji z {config.DATA_ZAPISU}; wyniki w "
          f"{sciezka_do_zapisu(wyniki)}")
    z_kontroli, _ = wczytaj_kontrole()          # zatrzymuje się, jeśli kontrole policzono na innym etapie 2
    rekordy = etap2.wczytaj_rekordy()
    analiza.przygotuj_zestaw_bez_neut_nrbc(rekordy)

    modele, profile = lista_modeli()
    print(f"[1] Regresja: wynik główny i {len(modele) - 1} wariantów w układach roboczych × listach ukrytych:")
    with warnings.catch_warnings(record=True) as zlapane:
        warnings.simplefilter("always")
        m, predykcje, opis = przebieg(modele, profile=profile, postep=print)
    matmul = [w for w in zlapane if analiza.KOMUNIKAT_MATMUL in str(w.message)]
    zbieznosc = [w for w in zlapane if issubclass(w.category, ConvergenceWarning)]
    for w in zlapane:
        if w not in matmul:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)
    print(f"    ostrzeżenia „encountered in matmul”: {len(matmul)} (BLAS Accelerate, zob. README i krok [6]); "
          f"brak zbieżności: {len(zbieznosc)}")
    nazwy = [mm.nazwa for mm in modele]
    z = wyniki_ziaren(m)

    print("[2] Sprawdzian każdego wariantu (bootstrap w oknie dat) i porównanie z kontrolami:")
    sprawdz = analiza.sprawdziany(predykcje, nazwy)
    porown = analiza.porownania(z, nazwy, z_kontroli)
    wsp = analiza.wspolczynniki(modele)

    opis["ustawienia_modeli"] = {"data_zapisu": config.DATA_ZAPISU, "wynik_glowny": config.WYNIK_GLOWNY,
                                 "regresja": config.REGRESJA, "warianty": config.WARIANTY,
                                 "standaryzacja": "StandardScaler dopasowany tylko na treningu (etap2.z_standaryzacja)"}
    opis["imputacja_wariantow"] = {config.ZESTAW_BEZ_NEUT_NRBC: odcisk_pliku(
        config2.FOLDY_IMPUTOWANE / config.ZESTAW_BEZ_NEUT_NRBC / "opis_robocze.json")}
    opis["sprawdzian"] = {"miara": config_oceny.MIARA_SPRAWDZIANU, "losowan": config_oceny.LICZBA_BOOTSTRAPOW,
                          "poziom": config_oceny.POZIOM_PRZEDZIALU, "ziarno": config_oceny.ZIARNO_BOOTSTRAPU,
                          "kontrola_ta_sama_metoda": config.KONTROLA_TA_SAMA_METODA}
    opis["iteracje_solvera_najwiecej"] = analiza.iteracje(modele)
    zapisz(m, predykcje, opis, wyniki, predykcje_dir, "regresja")
    sprawdz.round(10).to_csv(wyniki / "sprawdzian.csv", index=False)
    porown.round(10).to_csv(wyniki / "porownanie.csv", index=False)
    wsp.round(10).to_csv(wyniki / "wspolczynniki.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    s = podsumuj(z)
    print("\n[3] R@5% na całej puli i bez części skrótów (średnia z 5 ziaren; dla całej puli zakres ziaren):")
    kol = ["R@5%", "R@5% min", "R@5% max", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC"]
    print(s[kol].round(3).to_string())
    print(f"\n[4] Sprawdzian: {config_oceny.MIARA_SPRAWDZIANU}, {config_oceny.POZIOM_PRZEDZIALU:.0%} przedział "
          f"bootstrap ({config_oceny.LICZBA_BOOTSTRAPOW} losowań pacjentów z oknem dat):")
    print(sprawdz.drop(columns=["kontrola"]).round(3).to_string(index=False))
    glowny = sprawdz[(sprawdz["model"] == config.WYNIK_GLOWNY) & (sprawdz["porównanie"] == "najsilniejsza kontrola")].iloc[0]
    print(f"    Werdykt wyniku głównego względem „{glowny['kontrola']}”: {glowny['werdykt']}")
    print("\n[5] Współczynniki po standaryzacji, wynik główny (20 dopasowań), 10 największych |średnia|:")
    w = wsp[wsp["model"] == config.WYNIK_GLOWNY].head(10)
    print(w.drop(columns=["model"]).round(3).to_string(index=False))
    print("\n[6] Kontrola numeryczna (ostrzeżenia matmul, zależy od komputera, nie zapisujemy):")
    for k, v in kontrola_numeryczna(rekordy).items():
        print(f"    {k}: {v:.3g}" if isinstance(v, float) else f"    {k}: {v}")
    print(f"\nZapisano: {sciezka_do_zapisu(wyniki)} i {sciezka_do_zapisu(predykcje_dir)}. "
          f"Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
