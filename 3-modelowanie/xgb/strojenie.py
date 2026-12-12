"""
Strojenie XGBoost na foldach wewnętrznych (propozycja decyzji 10 w #61 według notatki do #32, sekcja 4).

Walidacja zagnieżdżona 4 × 3. W każdym układzie roboczym osobno i tylko na pacjentach jego treningu:
  1. trening dzielimy na 3 foldy wewnętrzne (etap2.foldy_wewnetrzne: ta sama metoda i te same warstwy co
     podział). Fold oceny układu i fold testowy nie biorą w tym udziału;
  2. dla ustawień z próby, w każdej z 5 list ukrytych i w każdym foldzie wewnętrznym model uczy się na dwóch
     foldach (etykieta jak w przebiegu: 1 = widoczny chory, 0 = KOR i ukryci) i układa w ranking pulę
     trzeciego (KOR i ukryci chorzy tego foldu);
  3. cel próby: R@5% z 3 walidacji połączonych (suma odnalezionych przez sumę ukrytych), średnia z 5 list.
     Obok zapisujemy odchylenie między listami i miary pomocnicze (okno dat, grupy, AUC, przewaga nad
     kontrolą w ustawieniach domyślnych); nie wpływają na wybór;
  4. Optuna (TPE, multivariate) proponuje kolejne ustawienia; próba 0 to ustawienia wyniku głównego;
  5. po config.STROJENIE["proby"] próbach (100) wybieramy ustawienia regułą jednego odchylenia (config.REGULA_WYBORU).
Kontrola tą samą metodą (wszystkie skróty) przechodzi to samo z tym samym budżetem.

Imputacja układu zostaje (uczona bez etykiet na całym treningu układu); foldy wewnętrzne dzielą tylko
pacjentów treningu. Każda skończona próba trafia do dziennika (plik JSON Lines, wiersz na próbę, tylko
ustawienia i liczby zbiorcze), więc strojenie można przerwać i wznowić. Próba n ma własne ziarno samplera,
a wcześniejsze próby wracają do badania Optuny przez add_trial, więc wznowienie daje te same próby co
przebieg bez przerwy.
"""

import json
import os
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import optuna
import pandas as pd
import xgboost
from joblib import delayed

from etap2.config import KOL_PACJENT
from ocena.dane import etykieta_treningu, pula_oceny
from ocena.miary import miary
from ocena.przebieg import wyniki_ziaren

from . import config
from .modele import gotowe_parametry, parametry, ziarno_modelu

RODZAJE = ("model", "kontrola")
POMOCNICZE = ("R@1%", "R@10%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC")


def rozklady() -> dict:
    """Przestrzeń przeszukiwania z config.PRZESTRZEN jako rozkłady Optuny."""
    out = {}
    for nazwa, r in config.PRZESTRZEN.items():
        if r["typ"] == "int":
            out[nazwa] = optuna.distributions.IntDistribution(r["od"], r["do"], step=r.get("krok", 1))
        else:
            out[nazwa] = optuna.distributions.FloatDistribution(r["od"], r["do"], log=r.get("log", False))
    return out


def domyslne() -> dict:
    """Ustawienia wyniku głównego w parametrach przestrzeni: próba 0 każdego badania."""
    return {k: config.XGB[k] for k in config.PRZESTRZEN}


def ziarno_samplera(fold_oceny: int, rodzaj: str, n: int) -> int:
    s = np.random.SeedSequence([config.STROJENIE["ziarno_samplera"], int(fold_oceny), RODZAJE.index(rodzaj), int(n)])
    return int(s.generate_state(1)[0])


class Podzial(NamedTuple):
    """Jeden fold wewnętrzny dla jednej listy ukrytych: pozycje treningu w X, etykiety, pula walidacji."""
    ziarno: int
    fold: int
    trening: np.ndarray
    y: np.ndarray
    pula: pd.Index
    pula_poz: np.ndarray
    ukryci: frozenset


class Dane(NamedTuple):
    """Wszystko do oceny ustawień w jednym badaniu (układ × rodzaj): cechy, podziały i tabela pacjentów."""
    X: np.ndarray
    kolumny: list
    podzialy: list
    pac: pd.DataFrame


def dane_strojenia(X: pd.DataFrame, foldy: list, pac: pd.DataFrame, ukryci: pd.DataFrame) -> Dane:
    """X: cechy pacjentów treningu układu (indeks patient_id). foldy: [(pacjenci treningu, pacjenci walidacji)]
    z etap2.foldy_wewnetrzne. pac: tabela pacjentów (label, w_oknie, grupa_brakow, n_rek; ocena.dane).
    ukryci: listy ukrytych (seed, patient_id)."""
    etykieta = pac["label"]
    wszyscy = set(X.index)
    podzialy = []
    for z in sorted(int(s) for s in ukryci["seed"].unique()):
        ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
        for i, (tr, wal) in enumerate(foldy):
            tr, wal = pd.Index(np.sort(tr), name=KOL_PACJENT), pd.Index(np.sort(wal), name=KOL_PACJENT)
            assert set(tr) <= wszyscy and set(wal) <= wszyscy and not set(tr) & set(wal), "foldy wewnętrzne spoza treningu"
            y = etykieta_treningu(tr, etykieta, ukr)
            pula = pula_oceny(wal, etykieta, ukr)
            podzialy.append(Podzial(z, i, X.index.get_indexer(tr), y.to_numpy(), pula, X.index.get_indexer(pula),
                                    frozenset(ukr & set(pula))))
    return Dane(X.to_numpy(np.float64), list(X.columns), podzialy, pac)


def _wyniki_puli(p: dict, X: np.ndarray, trening: np.ndarray, y: np.ndarray, pula_poz: np.ndarray,
                 ziarno: int) -> np.ndarray:
    """Model uczony na foldach treningu wewnętrznego; wynik (log-szansa) dla pacjentów puli walidacji."""
    m = xgboost.XGBClassifier(**gotowe_parametry(p, y), random_state=ziarno, n_jobs=1)
    m.fit(X[trening], y)
    return m.predict(X[pula_poz], output_margin=True).astype(np.float64)


def ocen(p: dict, dane: Dane, fold_oceny: int, rownolegle=None) -> pd.DataFrame:
    """Wyniki list ukrytych (wiersz na listę, foldy wewnętrzne połączone) dla ustawień p.
    rownolegle: joblib.Parallel albo None (po kolei)."""
    zadania = [delayed(_wyniki_puli)(p, dane.X, d.trening, d.y, d.pula_poz,
                                     ziarno_modelu([0, d.ziarno, fold_oceny, d.fold])) for d in dane.podzialy]
    wyniki = rownolegle(zadania) if rownolegle is not None else [f(*a, **k) for f, a, k in zadania]
    wiersze = [{"model": "próba", "ziarno": d.ziarno, "uklad": f"wewnętrzny_{d.fold}",
                **miary(pd.Series(w, index=d.pula), d.ukryci, dane.pac)} for d, w in zip(dane.podzialy, wyniki)]
    return wyniki_ziaren(pd.DataFrame(wiersze))


def atrybuty(z: pd.DataFrame, odniesienie: dict = None) -> dict:
    """Atrybuty próby: odchylenie celu między listami, wyniki list i średnie miar pomocniczych.
    odniesienie: atrybuty próby 0 kontroli w tym układzie (ustawienia domyślne); wtedy także przewaga nad nią
    w tej samej liście ukrytych."""
    a = {"R@5% sd": float(z["R@5%"].std(ddof=1)) if len(z) > 1 else 0.0,
         "R@5% ziarna": [float(v) for v in z["R@5%"]],
         "R@5% okno dat ziarna": [float(v) for v in z["R@5% okno dat"]],
         **{k: float(z[k].mean()) for k in POMOCNICZE}}
    if odniesienie is not None:
        for k in ("R@5%", "R@5% okno dat"):
            d = np.asarray(a[f"{k} ziarna"]) - np.asarray(odniesienie[f"{k} ziarna"])
            a[f"przewaga nad kontrolą: {k}"] = float(np.nanmean(d))
    return a


def naglowek(rodzaj: str, uklad: str, wejscie: dict) -> dict:
    """Pierwszy wiersz dziennika: dziennik pasuje tylko do tych samych ustawień i tego samego etapu 2."""
    return json.loads(json.dumps({"rodzaj": rodzaj, "uklad": uklad, "data_zapisu": config.DATA_ZAPISU,
                                  "xgb": config.XGB, "strojenie": config.STROJENIE,
                                  "przestrzen": config.PRZESTRZEN, "wejscie": wejscie}))


def wczytaj_dziennik(plik: Path, glowa: dict) -> list:
    """Skończone próby z dziennika (bez nagłówka). Zatrzymuje się, jeśli dziennik powstał przy innych
    ustawieniach albo na innym etapie 2. Urwany ostatni wiersz (przerwa w trakcie zapisu) pomija."""
    if not plik.exists():
        return []
    linie = [x for x in plik.read_text(encoding="utf-8").splitlines() if x.strip()]
    wiersze = []
    for j, linia in enumerate(linie):
        try:
            wiersze.append(json.loads(linia))
        except json.JSONDecodeError:
            if j != len(linie) - 1:
                raise
            plik.write_text("".join(x + "\n" for x in linie[:-1]), encoding="utf-8")
    if not wiersze or wiersze[0] != {"naglowek": glowa}:
        raise RuntimeError(f"{plik}: dziennik z innymi ustawieniami albo z innego etapu 2. "
                           "Usuń go albo podaj inny katalog (--katalog).")
    proby = wiersze[1:]
    assert [p["numer"] for p in proby] == list(range(len(proby))), f"{plik}: brakuje prób w dzienniku"
    return proby


def _dopisz(plik: Path, wiersz: dict) -> None:
    with open(plik, "a", encoding="utf-8") as f:
        f.write(json.dumps(wiersz, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def badanie(rodzaj: str, uklad: str, fold_oceny: int, dane: Dane, plik: Path, glowa: dict, rownolegle=None,
            odniesienie: dict = None, proby: int = None, startowe: int = None, postep=None) -> list:
    """Jedno badanie Optuny (rodzaj × układ) z dziennikiem w `plik`. Zwraca listę prób (słowniki jak
    w dzienniku). proby i startowe zmieniamy tylko w testach; domyślnie z config.STROJENIE."""
    proby = proby or config.STROJENIE["proby"]
    startowe = startowe or config.STROJENIE["proby_losowe_na_start"]
    rozk = rozklady()
    historia = wczytaj_dziennik(plik, glowa)
    if not plik.exists():
        plik.parent.mkdir(parents=True, exist_ok=True)
        _dopisz(plik, {"naglowek": glowa})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    for h in historia:
        study.add_trial(optuna.trial.create_trial(params=h["parametry"], distributions=rozk, value=h["cel"],
                                                  user_attrs=h["atrybuty"]))
    for n in range(len(historia), proby):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            study.sampler = optuna.samplers.TPESampler(seed=ziarno_samplera(fold_oceny, rodzaj, n),
                                                       multivariate=True, n_startup_trials=startowe)
            if n == 0:
                study.enqueue_trial(domyslne())
            trial = study.ask(rozk)
        t0 = time.time()
        z = ocen(parametry(trial.params), dane, fold_oceny, rownolegle)
        cel, atr = float(z["R@5%"].mean()), atrybuty(z, odniesienie)
        for k, v in atr.items():
            trial.set_user_attr(k, v)
        study.tell(trial, cel)
        wiersz = {"numer": n, "parametry": dict(trial.params), "cel": cel, "atrybuty": atr,
                  "czas_s": round(time.time() - t0, 1)}
        _dopisz(plik, wiersz)
        historia.append(wiersz)
        if postep:
            postep(rodzaj, uklad, wiersz, historia, proby)
    return historia


def tabela_prob(historia: list, rodzaj: str, uklad: str) -> pd.DataFrame:
    """Próby badania jako tabela: ustawienia, cel, odchylenie, miary pomocnicze, czas (bez list ziaren)."""
    return pd.DataFrame([{"rodzaj": rodzaj, "uklad": uklad, "numer": h["numer"], **h["parametry"], "cel": h["cel"],
                          **{k: v for k, v in h["atrybuty"].items() if not isinstance(v, list)},
                          "czas_s": h["czas_s"]} for h in historia])


def wybierz(proby: pd.DataFrame) -> dict:
    """Reguła jednego odchylenia (config.REGULA_WYBORU) na próbach jednego badania."""
    p = proby.sort_values("numer").reset_index(drop=True)
    najlepsza = p.loc[p["cel"].idxmax()]
    prog = float(najlepsza["cel"] - najlepsza["R@5% sd"])
    k = p[p["cel"] >= prog].assign(_liscie=lambda t: t["n_estimators"] * 2.0 ** t["max_depth"])
    w = k.sort_values(["_liscie", "numer"], kind="stable").iloc[0]
    typy = {n: (int if r["typ"] == "int" else float) for n, r in config.PRZESTRZEN.items()}
    return {"numer": int(w["numer"]), "parametry": {n: t(w[n]) for n, t in typy.items()}, "cel": float(w["cel"]),
            "R@5% sd": float(w["R@5% sd"]), "najlepsza próba": int(najlepsza["numer"]),
            "najlepszy cel": float(najlepsza["cel"]), "próg": prog, "kandydatów": int(len(k))}
