"""
Wspólna ocena modeli. Każdy notatnik używa tych samych funkcji, więc wyniki wszystkich metod da się porównać.

Dane: jeden wiersz to jeden pacjent w jednym układzie. `fold_oceny` mówi, który fold (0-3) służy w tym
układzie do oceny, a `fold`, w którym foldzie jest pacjent. Foldu testowego (4) w danych nie ma.

Badania KOR i chorych pokrywają się tylko w okresie 29.12.2019-26.12.2021, w skrócie „lata 2020-2021”.
`z_lat_2020_2021` mówi, czy co najmniej połowa badań pacjenta jest z tego okresu. U KOR to zawsze prawda.

Skąd bierze się ocena i jak ją czytać, tłumaczy krok po kroku notatnik 1_kontrola.ipynb.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

# Biblioteki przy każdym uczeniu powtarzają komunikaty, które nic nie mówią o wyniku. Ukrywamy tylko te:
logging.disable(logging.INFO)                  # Optuna: „A new study created”
for komunikat in [
    "OptunaSearchCV is experimental",          # Optuna: status tej funkcji
    "`optuna.terminator` module",              # Optuna: zmiana zapowiedziana w wersji 6
    "Best weights from best epoch",            # TabNet: którą epokę wybrał
    "A worker stopped",                        # joblib: wymiana procesu, który zajął dużo pamięci
    "(divide by zero|overflow|invalid value) encountered in matmul",      # numpy: fałszywy alarm na nowych Macach
]:
    warnings.filterwarnings("ignore", message=komunikat)

LISTY = [0, 1, 2, 3, 4]                       # pięć list ukrytych chorych
WIEK_I_PLEC = ["patient_age", "patient_sex"]
OPIS_PACJENTA = ["pacjent", "fold_oceny", "fold", "chory", "z_lat_2020_2021"] + [f"ukryty_{i}" for i in LISTY]

# Model kontrolny uczymy tylko na wieku i płci. Jest jeden, wspólny dla wszystkich metod.
KONTROLA = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)

# Strojenie dzieli dane uczące na trzy części: na dwóch uczy, na trzeciej sprawdza ustawienia.
TRZY_CZESCI = StratifiedKFold(3, shuffle=True, random_state=0)


# --- Dane i uczenie -------------------------------------------------------------------------------------

def wczytaj_dane(plik):
    """Zwraca tabelę pacjentów i listę 38 cech (36 badań, wiek i płeć)."""
    dane = pd.read_parquet(plik).rename(columns={"w_oknie": "z_lat_2020_2021"})      # etap 2 używa krótszej nazwy
    return dane, [kolumna for kolumna in dane.columns if kolumna not in OPIS_PACJENTA]


def ucz_i_ocen(model, uklad, cechy, fold, lista):
    """Jedno uczenie: trzy foldy uczą, czwarty (`fold`) ocenia, a chorzy z listy nr `lista` są ukryci."""
    uczenie = uklad[uklad["fold"] != fold]
    ocena = uklad[uklad["fold"] == fold]

    # 1 = chory, o którym model wie; 0 = pacjent KOR albo ukryty chory
    y = uczenie["chory"] & ~uczenie[f"ukryty_{lista}"]
    nauczony = clone(model).fit(uczenie[cechy], y.astype(int))

    # Oceniamy pacjentów KOR i ukrytych chorych. Chorych, których nie ukryliśmy, pomijamy.
    oceniani = ocena[~ocena["chory"] | ocena[f"ukryty_{lista}"]]
    wyniki = pd.DataFrame({
        "lista": lista,
        "fold": fold,
        "pacjent": oceniani["pacjent"],
        "z_lat_2020_2021": oceniani["z_lat_2020_2021"],
        "ukryty": oceniani["chory"],
        "wynik": nauczony.predict_proba(oceniani[cechy])[:, 1],
    })
    return wyniki, nauczony


def ocen(model, dane, cechy, naraz=-1):
    """Uczy model 20 razy: 4 foldy oceny x 5 list ukrytych chorych.

    Zwraca wyniki pacjentów z foldów oceny i listę 20 nauczonych modeli."""
    # Te uczenia od siebie nie zależą, więc liczymy je równolegle, po jednym na każdy rdzeń procesora (-1).
    # AutoGluon sam zajmuje wszystkie rdzenie, więc jego uczenia liczymy po kolei (naraz=1).
    zadania = [delayed(ucz_i_ocen)(model, uklad, cechy, fold, lista)
               for fold, uklad in dane.groupby("fold_oceny") for lista in LISTY]
    gotowe = list(tqdm(Parallel(n_jobs=naraz, return_as="generator")(zadania), total=len(zadania)))
    return pd.concat([wyniki for wyniki, _ in gotowe], ignore_index=True), [model for _, model in gotowe]


# --- Miara R@5% -----------------------------------------------------------------------------------------

def ilu_w_czolowce(wynik, ukryty, procent):
    """Ilu ukrytych chorych jest w górnych `procent` % rankingu.

    Czasem na granicy kilku pacjentów ma ten sam wynik, a miejsc jest mniej. Każdy z nich liczy się wtedy
    ułamkowo, np. 1 miejsce na 4 pacjentów = po 0,25."""
    miejsca = int(np.ceil(procent / 100 * len(wynik)))
    granica = np.sort(wynik)[-miejsca]
    powyzej = wynik > granica
    na_granicy = wynik == granica
    ulamek = (miejsca - powyzej.sum()) / na_granicy.sum()
    return ukryty[powyzej].sum() + ukryty[na_granicy].sum() * ulamek


def recall_5(model, X, y):
    """R@5% dla grid search i Optuny: ilu chorych z części, na której model się nie uczył, jest w górnych 5%."""
    y = np.asarray(y) == 1
    return ilu_w_czolowce(model.predict_proba(X)[:, 1], y, 5) / y.sum()


def podziel(wyniki):
    """Rozbija wyniki na 5 list po 4 foldy. Każdy fold ma własny ranking."""
    return [[(f["pacjent"].to_numpy(), f["ukryty"].to_numpy(), f["wynik"].to_numpy())
             for _, f in lista.groupby("fold")] for _, lista in wyniki.groupby("lista")]


def recall(listy, procent=5, ile_razy=None):
    """R@5%: jaki procent ukrytych chorych trafił do górnych 5% rankingu. Średnia z pięciu list.

    `ile_razy` jest potrzebne tylko w porownaj(): mówi, ile razy wylosowaliśmy każdego pacjenta."""
    z_list = []
    for foldy in listy:
        znalezieni, wszyscy = 0, 0
        for pacjent, ukryty, wynik in foldy:
            if ile_razy is not None:
                wynik = np.repeat(wynik, ile_razy[pacjent])
                ukryty = np.repeat(ukryty, ile_razy[pacjent])
            znalezieni += ilu_w_czolowce(wynik, ukryty, procent)
            wszyscy += ukryty.sum()
        z_list.append(100 * znalezieni / wszyscy)
    return np.mean(z_list)


# --- Tabele z wynikami ----------------------------------------------------------------------------------

def podsumuj(wyniki):
    """Wyniki dla wszystkich chorych, a potem R@5% osobno dla chorych z innych lat i z lat 2020-2021.

    Pacjenci KOR są za każdym razem ci sami, zmieniają się tylko chorzy."""
    wszyscy = podziel(wyniki)
    lata_2020_2021 = podziel(wyniki[wyniki["z_lat_2020_2021"]])
    inne_lata = podziel(wyniki[~wyniki["ukryty"] | ~wyniki["z_lat_2020_2021"]])      # KOR i chorzy z innych lat
    auc = [roc_auc_score(w["ukryty"], w["wynik"]) for _, w in wyniki.groupby(["lista", "fold"])]
    return pd.Series({"R@1%": recall(wszyscy, 1), "R@5%": recall(wszyscy, 5), "R@10%": recall(wszyscy, 10),
                      "AUC": np.mean(auc), "R@5% inne lata": recall(inne_lata, 5),
                      "R@5% lata 2020-2021": recall(lata_2020_2021, 5)}).round(2)


def porownaj(pierwszy, drugi, dane, nazwy=("model", "kontrola"), losowan=1000):
    """R@5% dla chorych z lat 2020-2021: dwa modele i różnica między nimi, każde z 95% przedziałem.

    Skąd przedział: 1000 razy losujemy pacjentów ze zwracaniem (jeden może trafić kilka razy, inny wcale)
    i za każdym razem liczymy oba wyniki od nowa. Przedział to środkowe 95% tych wyników."""
    listy_1 = podziel(pierwszy[pierwszy["z_lat_2020_2021"]])
    listy_2 = podziel(drugi[drugi["z_lat_2020_2021"]])

    # Losujemy osobno w każdym foldzie i osobno wśród KOR i chorych, żeby ich liczba się nie zmieniała.
    pacjenci = dane[(dane["fold"] == dane["fold_oceny"]) & dane["z_lat_2020_2021"]]
    grupy = [grupa["pacjent"].to_numpy() for _, grupa in pacjenci.groupby(["fold", "chory"])]

    los = np.random.default_rng(3000)
    proby = []
    for _ in range(losowan):
        ile_razy = np.zeros(dane["pacjent"].max() + 1, dtype=int)
        for grupa in grupy:
            wylosowani = los.integers(0, len(grupa), len(grupa))
            ile_razy[grupa] = np.bincount(wylosowani, minlength=len(grupa))
        a, b = recall(listy_1, 5, ile_razy), recall(listy_2, 5, ile_razy)
        proby.append([a, b, a - b])

    a, b = recall(listy_1), recall(listy_2)
    od, do = np.quantile(proby, [0.025, 0.975], axis=0)
    return pd.DataFrame({"R@5% lata 2020-2021": [a, b, a - b], "od": od, "do": do},
                        index=[*nazwy, "różnica"]).round(1)


def zestaw(wersje, kontrola, dane):
    """Jedna tabela dla kilku wersji modelu, np. {"domyślne": wyniki, "grid search": po_grid}."""
    wiersze = {}
    for nazwa, wyniki in wersje.items():
        wiersz, porownanie = podsumuj(wyniki), porownaj(wyniki, kontrola, dane)
        wiersz["od"], wiersz["do"] = porownanie.loc["model", ["od", "do"]]
        wiersz["różnica od kontroli"], wiersz["różnica od"], wiersz["różnica do"] = porownanie.loc["różnica"]
        wiersze[nazwa] = wiersz
    return pd.DataFrame(wiersze).T
