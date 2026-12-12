"""
Strojenie XGBoost na foldach wewnętrznych i ocena ustawień po strojeniu (propozycja decyzji 10 w #61).
Z katalogu głównego repo, po kontrolach (kontrole/uruchom.py):

    python 3-modelowanie/xgb/stroj.py                       # wszystko: strojenie, wybór, ocena, sprawdzian
    python 3-modelowanie/xgb/stroj.py --katalog /content/drive/MyDrive/xgb_strojenie   # dziennik np. na Dysku

Kroki:
  [1] w każdym układzie roboczym: badanie Optuny dla kontroli (wszystkie skróty), potem dla modelu (profil),
      po config.STROJENIE["proby"] prób, na 3 foldach wewnętrznych treningu układu (strojenie.py);
  [2] wybór ustawień regułą jednego odchylenia, osobno w każdym układzie i dla każdego rodzaju;
  [3] jeden przebieg wspólnej oceny: wynik główny i kontrola przed strojeniem oraz po nim, każdy układ ze
      swoimi ustawieniami (walidacja zagnieżdżona 4 × 3);
  [4] sprawdzian modelu po strojeniu (najsilniejsza kontrola, w tym obie kontrole XGBoost; kontrola tą samą
      metodą po strojeniu) i kryterium przyjęcia (po strojeniu − wynik główny, config.PRZYJECIE).

Każda skończona próba trafia do dziennika w --katalog (domyślnie data/processed/modelowanie/xgb/strojenie/,
poza gitem). Przerwane strojenie wznawia ponowne uruchomienie tego samego polecenia, z tymi samymi próbami.
Ocena [3]–[4] rusza dopiero, gdy wszystkie badania są skończone; --bez-oceny kończy po kroku [2].

Zapisuje (w gicie, bez identyfikatorów pacjentów): results/strojenie_proby.csv, results/strojenie_wybrane.json
i results/po_strojeniu/ (miary, podsumowanie, opis, sprawdzian). Predykcje: data/processed/modelowanie/xgb/.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))

from xgb import srodowisko  # noqa: E402

srodowisko.przygotuj()

import pandas as pd  # noqa: E402
import xgboost  # noqa: E402
import optuna  # noqa: E402
from joblib import Parallel  # noqa: E402

import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap2.config import KOL_PACJENT  # noqa: E402
from etap2.podzial import sciezka_do_zapisu  # noqa: E402
from kontrole.cechy import zestawy_cech  # noqa: E402
from ocena import config as config_oceny  # noqa: E402
from ocena.dane import pacjenci_robocze  # noqa: E402
from ocena.przebieg import podsumuj, przebieg, wejscie, wyniki_ziaren, zapisz  # noqa: E402
from ocena.sprawdzian import wczytaj_kontrole  # noqa: E402
from xgb import analiza, config, strojenie  # noqa: E402
from xgb.modele import modele_po_strojeniu  # noqa: E402


def argumenty():
    a = argparse.ArgumentParser(description="Strojenie XGBoost na foldach wewnętrznych i ocena po strojeniu.")
    a.add_argument("--katalog", type=Path, default=None,
                   help="katalog dzienników strojenia (domyślnie data/processed/modelowanie/xgb/strojenie)")
    a.add_argument("--watki", type=int, default=os.cpu_count() or 1,
                   help="ile dopasowań naraz (procesy); wynik od tego nie zależy")
    a.add_argument("--uklady", default=None, help="tylko te układy, np. roboczy_0,roboczy_1 (do podziału pracy)")
    a.add_argument("--bez-oceny", action="store_true", help="zakończ po wyborze ustawień (bez kroków [3]–[4])")
    return a.parse_args()


class Postep:
    """Wypisuje stan strojenia: próba, cel, najlepszy cel w badaniu, czas i szacunek pozostałego czasu."""

    def __init__(self, wszystkich: int, zrobionych: int):
        self.wszystkich, self.zrobionych, self.czasy = wszystkich, zrobionych, []

    def __call__(self, rodzaj, uklad, wiersz, historia, proby):
        self.zrobionych += 1
        self.czasy.append(wiersz["czas_s"])
        sredni = sum(self.czasy[-20:]) / len(self.czasy[-20:])
        zostalo = (self.wszystkich - self.zrobionych) * sredni / 60
        najlepszy = max(h["cel"] for h in historia)
        print(f"    {rodzaj:8s} {uklad}: próba {wiersz['numer'] + 1:2d}/{proby}  R@5% {wiersz['cel']:.3f}  "
              f"(najlepsza {najlepszy:.3f})  {wiersz['czas_s']:5.1f} s;  zostało ok. {zostalo:.0f} min", flush=True)


def main() -> None:
    args = argumenty()
    os.environ["XGB_WATKI"] = str(args.watki)
    start = time.time()
    wyniki, predykcje_dir = config_oceny.katalogi(FOLDER)
    katalog = args.katalog or predykcje_dir / "strojenie"
    print(f"[0] Etap 2: foldy {config2.LICZBA_FOLDOW} (robocze {config2.LICZBA_FOLDOW - 1}), ukryci chorzy "
          f"{config2.UDZIAL_UKRYTYCH:.0%}; ustawienia z {config.DATA_ZAPISU}; xgboost {xgboost.__version__}, "
          f"optuna {optuna.__version__}; {args.watki} dopasowań naraz; dzienniki w {katalog}")
    wczytaj_kontrole()                          # zatrzymuje się, jeśli kontrole policzono na innym etapie 2
    rekordy = etap2.wczytaj_rekordy()
    przydzial, meta = etap2.wczytaj_przydzial()
    pac = pacjenci_robocze(rekordy, przydzial)
    ukryci = etap2.wczytaj_ukrytych()
    uklady = etap2.uklady(rekordy, przydzial)
    if args.uklady:
        wybrane_uklady = set(args.uklady.split(","))
        assert wybrane_uklady <= {u.nazwa for u in uklady}, f"nieznany układ: {wybrane_uklady}"
        uklady = [u for u in uklady if u.nazwa in wybrane_uklady]
    we = wejscie(meta)
    skroty = zestawy_cech(rekordy[rekordy[KOL_PACJENT].isin(pac.index)])[config.ZESTAW_KONTROLI]

    proby = config.STROJENIE["proby"]
    pliki = {(r, u.nazwa): katalog / f"{r}_{u.nazwa}.jsonl" for u in uklady for r in strojenie.RODZAJE}
    zrobione = sum(len(strojenie.wczytaj_dziennik(p, strojenie.naglowek(r, u, we))) for (r, u), p in pliki.items())
    print(f"[1] Strojenie: {len(uklady)} układów × (kontrola, model) × {proby} prób, każda próba to "
          f"{config.STROJENIE['foldy_wewnetrzne']} foldy wewnętrzne × {ukryci['seed'].nunique()} list ukrytych; "
          f"w dziennikach jest już {zrobione} z {len(pliki) * proby} prób")
    postep = Postep(len(pliki) * proby, zrobione)
    historie = {}
    with Parallel(n_jobs=args.watki, backend="loky") as rownolegle:
        for u in uklady:
            p_tr = pd.Index(sorted(rekordy[KOL_PACJENT].iloc[u.trening].unique()), name=KOL_PACJENT)
            foldy = etap2.foldy_wewnetrzne(rekordy, p_tr, liczba=config.STROJENIE["foldy_wewnetrzne"],
                                           ziarno=config.STROJENIE["ziarno_foldow_wewnetrznych"])
            cechy = {"kontrola": skroty.loc[p_tr], "model": etap2.wczytaj_profil(u.nazwa)[0]}
            for rodzaj in ("kontrola", "model"):          # kontrola pierwsza: jej próba 0 to odniesienie modelu
                X = cechy[rodzaj]
                assert X.index.equals(p_tr), f"{u.nazwa}: cechy ({rodzaj}) dla innych pacjentów niż trening"
                dane = strojenie.dane_strojenia(X, foldy, pac, ukryci)
                odniesienie = historie[("kontrola", u.nazwa)][0]["atrybuty"] if rodzaj == "model" else None
                historie[(rodzaj, u.nazwa)] = strojenie.badanie(
                    rodzaj, u.nazwa, u.fold_oceny, dane, pliki[(rodzaj, u.nazwa)],
                    strojenie.naglowek(rodzaj, u.nazwa, we), rownolegle=rownolegle if args.watki > 1 else None,
                    odniesienie=odniesienie, postep=postep)

    print("[2] Wybór ustawień regułą jednego odchylenia:")
    tabele, wybrane = [], {r: {} for r in strojenie.RODZAJE}
    for (rodzaj, nazwa), h in historie.items():
        t = strojenie.tabela_prob(h, rodzaj, nazwa)
        tabele.append(t)
        w = strojenie.wybierz(t)
        wybrane[rodzaj][nazwa] = w
        print(f"    {rodzaj:8s} {nazwa}: próba {w['numer']} (najlepsza {w['najlepsza próba']}, "
              f"kandydatów {w['kandydatów']}): {w['parametry']}")
    wyniki.mkdir(parents=True, exist_ok=True)
    pd.concat(tabele, ignore_index=True).round(10).to_csv(wyniki / "strojenie_proby.csv", index=False)
    (wyniki / "strojenie_wybrane.json").write_text(json.dumps(
        {"data_zapisu": config.DATA_ZAPISU, "regula": config.REGULA_WYBORU, "strojenie": config.STROJENIE,
         "przestrzen": config.PRZESTRZEN, "wejscie": we, "wybrane": wybrane}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    wszystkie = [u.nazwa for u in etap2.uklady(rekordy, przydzial)]
    gotowe = all(len(historie.get((r, n), [])) == proby for r in strojenie.RODZAJE for n in wszystkie)
    if args.bez_oceny or not gotowe:
        print(f"\nStrojenie zapisane w {sciezka_do_zapisu(wyniki)}. Ocena po strojeniu "
              f"{'pominięta (--bez-oceny)' if args.bez_oceny else 'czeka na wszystkie układy'}. "
              f"Czas: {(time.time() - start) / 60:.1f} min")
        return

    print("[3] Ocena po strojeniu: wynik główny i kontrola przed strojeniem i po nim, układy robocze × listy ukrytych:")
    fold = {u.nazwa: u.fold_oceny for u in etap2.uklady(rekordy, przydzial)}
    parametry_ukladow = {r: {fold[n]: w["parametry"] for n, w in wybrane[r].items()} for r in strojenie.RODZAJE}
    modele = modele_po_strojeniu(parametry_ukladow)
    m, predykcje, opis = przebieg(modele, zestawy=zestawy_cech, postep=print)
    z = wyniki_ziaren(m)

    print("[4] Sprawdzian modelu po strojeniu i kryterium przyjęcia (bootstrap w oknie dat):")
    wlasne = analiza.kontrole_z_przebiegu(z, predykcje, [config.KONTROLA_TA_SAMA_METODA, config.KONTROLA_PO_STROJENIU])
    sprawdz = analiza.sprawdziany(predykcje, [config.PO_STROJENIU], wlasne, config.KONTROLA_PO_STROJENIU)
    przyj = analiza.przyjecie(predykcje, z)
    sprawdz = pd.concat([sprawdz, pd.DataFrame([przyj]).drop(columns="przyjęte")], ignore_index=True)

    opis["ustawienia_modeli"] = {"data_zapisu": config.DATA_ZAPISU, "xgb": config.XGB,
                                 "ziarno_xgb": config.ZIARNO_XGB, "strojenie": config.STROJENIE,
                                 "przestrzen": config.PRZESTRZEN, "regula_wyboru": config.REGULA_WYBORU,
                                 "wybrane": parametry_ukladow, "przyjecie": config.PRZYJECIE}
    opis["sprawdzian"] = {"miara": config_oceny.MIARA_SPRAWDZIANU, "losowan": config_oceny.LICZBA_BOOTSTRAPOW,
                          "poziom": config_oceny.POZIOM_PRZEDZIALU, "ziarno": config_oceny.ZIARNO_BOOTSTRAPU,
                          "kontrole_przebiegu": [config.KONTROLA_TA_SAMA_METODA, config.KONTROLA_PO_STROJENIU],
                          "przyjete": bool(przyj["przyjęte"])}
    opis["wersje"].update({"xgboost": xgboost.__version__, "optuna": optuna.__version__})
    katalog_oceny = wyniki / "po_strojeniu"
    zapisz(m, predykcje, opis, katalog_oceny, predykcje_dir, "po_strojeniu")
    sprawdz.round(10).to_csv(katalog_oceny / "sprawdzian.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    kol = ["R@5%", "R@5% min", "R@5% max", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC"]
    print("\n[5] R@5% (średnia z 5 list ukrytych; dla całej puli zakres list):")
    print(podsumuj(z)[kol].round(3).to_string())
    print(f"\n    Sprawdzian ({config_oceny.MIARA_SPRAWDZIANU}, {config_oceny.POZIOM_PRZEDZIALU:.0%} przedział):")
    print(sprawdz.drop(columns=["model"]).round(3).to_string(index=False))
    glowny = sprawdz[sprawdz["porównanie"] == "najsilniejsza kontrola"].iloc[0]
    print(f"    Werdykt po strojeniu względem „{glowny['kontrola']}”: {glowny['werdykt']}; ustawienia po strojeniu "
          f"{'PRZYJĘTE' if przyj['przyjęte'] else 'ODRZUCONE (zostaje wynik główny)'} ({config.PRZYJECIE})")
    print(f"\nZapisano: {sciezka_do_zapisu(wyniki)} i {sciezka_do_zapisu(predykcje_dir)}. "
          f"Czas: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
