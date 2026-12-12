"""
Sprawdzian modelu (decyzje 7 i 8 w #56, 09.12.2026): model musi pobić najsilniejszą kontrolę we wspólnym
oknie dat, a niepewność pokazujemy przedziałem bootstrap po pacjentach.

  - najsilniejsza kontrola: ta z najwyższą średnią z ziaren w danej ocenie (dla sprawdzianu: R@5% w oknie
    dat). Kontrole liczy 3-modelowanie/kontrole/uruchom.py, raz dla danego etapu 2;
  - bootstrap: losujemy ze zwracaniem pacjentów z oknem dat w każdym foldzie roboczym, osobno chorych
    i KOR, więc liczba chorych w losowaniu jest stała. To samo losowanie dostaje model i kontrola, a wynik
    to średnia z 5 ziaren ukrywania, tak jak wynik główny;
  - werdykt: „pobija”, jeśli cały 95% przedział różnicy model − kontrola jest powyżej zera, „nie pobija”,
    jeśli cały jest poniżej, a w pozostałych przypadkach „nierozstrzygnięte”.

Ocena na całej puli i w grupach bez skrótów jest podawana obok (porownanie()), razem z kontrolą tą samą
metodą co model.
"""

import json

import numpy as np
import pandas as pd

import etap2
from etap2.config import KOL_PACJENT

from . import config
from .dane import pacjenci_robocze
from .miary import trafieni
from .przebieg import LOSOWY, przewaga, wejscie

OCENY = ["R@5%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów"]
KONTROLE = config.KATALOG_GLOWNY / "3-modelowanie" / "kontrole"


def wczytaj_kontrole() -> tuple:
    """(wyniki ziaren kontroli, predykcje kontroli). Zatrzymuje się, jeśli kontrole policzono na innym
    wyniku etapu 2 niż obecny (inne dane, foldy albo listy ukrytych)."""
    wyniki, predykcje = config.katalogi(KONTROLE)
    pliki = [wyniki / "wyniki_ziaren.csv", wyniki / "opis.json", predykcje / "kontrole_predykcje.parquet"]
    brak = [str(p) for p in pliki if not p.exists()]
    if brak:
        raise FileNotFoundError(f"brak wyników kontroli: {brak}. Uruchom: python 3-modelowanie/kontrole/uruchom.py")
    opis = json.loads(pliki[1].read_text(encoding="utf-8"))
    if opis["wejscie"] != wejscie():
        raise RuntimeError("kontrole policzono na innym wyniku etapu 2 niż obecny. "
                           "Uruchom ponownie: python 3-modelowanie/kontrole/uruchom.py")
    return pd.read_csv(pliki[0]), pd.read_parquet(pliki[2])


def najsilniejsza(z_kontroli: pd.DataFrame, miara: str = config.MIARA_SPRAWDZIANU) -> str:
    """Kontrola z najwyższą średnią z ziaren w danej ocenie (losowy ranking się nie liczy)."""
    s = z_kontroli[z_kontroli["model"] != LOSOWY.nazwa].groupby("model")[miara].mean()
    return str(s.idxmax())


def porownanie(z_modelu: pd.DataFrame, model: str, z_kontroli: pd.DataFrame, metoda: str = None) -> pd.DataFrame:
    """Jeden wiersz na ocenę: wynik modelu, najsilniejsza kontrola w tej ocenie i przewaga nad nią w tym
    samym ziarnie (średnia i zakres z ziaren); obok kontrola „wszystkie skróty” tą samą metodą co model."""
    z = pd.concat([z_modelu[z_modelu["model"] == model], z_kontroli], ignore_index=True)
    wiersze = []
    for ocena in OCENY:
        k = najsilniejsza(z_kontroli, ocena)
        d = przewaga(z, model, k).loc[ocena]
        w = {"ocena": ocena, "model": z.loc[z["model"] == model, ocena].mean(), "najsilniejsza kontrola": k,
             "kontrola": z.loc[z["model"] == k, ocena].mean(), "przewaga": d["średnio"],
             "przewaga min": d["najmniej"], "przewaga max": d["najwięcej"]}
        if metoda:
            nazwa = f"kontrola: wszystkie skróty ({metoda})"
            w[f"kontrola tą samą metodą ({metoda})"] = z.loc[z["model"] == nazwa, ocena].mean()
        wiersze.append(w)
    return pd.DataFrame(wiersze).set_index("ocena")


def _dane_okna(predykcje: pd.DataFrame, modele: list, pac: pd.DataFrame, ukryci: pd.DataFrame) -> list:
    """Dla każdego układu: pacjenci z oknem dat foldu oceny (najpierw KOR, potem chorzy) i, dla każdego
    ziarna, kto jest w puli, kto jest ukryty i wyniki modeli."""
    uklady = []
    for uklad, g in predykcje.groupby("uklad", sort=True):
        fold = pac.loc[g[KOL_PACJENT].unique(), "fold"].unique()
        assert len(fold) == 1, f"{uklad}: pula z kilku foldów"
        okno = pac[(pac["fold"] == fold[0]) & pac["w_oknie"].astype(bool)]
        kor = okno.index[okno["label"] == 0].to_numpy()
        chorzy = okno.index[okno["label"] == 1].to_numpy()
        pacjenci = np.concatenate([kor, chorzy])
        ziarna = {}
        for z, gz in g.groupby("ziarno", sort=True):
            ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
            h = np.isin(pacjenci, list(ukr))
            w_puli = np.concatenate([np.ones(len(kor), bool), h[len(kor):]])
            wyniki = []
            for m in modele:
                gm = gz[gz["model"] == m].set_index(KOL_PACJENT)["wynik"]
                assert set(gm.index) >= set(pacjenci[w_puli]), f"{m}, {uklad}, ziarno {z}: brak pacjenta puli"
                wyniki.append(gm.reindex(pacjenci[w_puli]).to_numpy(dtype=float))
            ziarna[z] = (w_puli, h[w_puli], wyniki)
        uklady.append((len(kor), len(chorzy), ziarna))
    return uklady


def _wynik_okna(uklady: list, wagi: list, n_modeli: int, q: float) -> np.ndarray:
    """R@q w oknie dat dla każdego modelu: w ziarnie foldy połączone, potem średnia z ziaren.
    wagi: dla każdego układu krotność każdego pacjenta okna (1 = bez losowania)."""
    ziarna = sorted(uklady[0][2])
    wynik = np.zeros((len(ziarna), n_modeli))
    for i, z in enumerate(ziarna):
        traf, n_h = np.zeros(n_modeli), 0
        for (_, _, dane), c in zip(uklady, wagi):
            w_puli, h, wyniki = dane[z]
            c = c[w_puli]
            h_rep = np.repeat(h, c)
            if h_rep.sum() == 0:
                continue
            n_h += int(h_rep.sum())
            for j, s in enumerate(wyniki):
                traf[j] += trafieni(np.repeat(s, c), h_rep, q)
        wynik[i] = traf / n_h if n_h else np.nan
    return np.nanmean(wynik, axis=0)


def bootstrap_okna(predykcje: pd.DataFrame, modele: list, pac: pd.DataFrame, ukryci: pd.DataFrame,
                   liczba: int = config.LICZBA_BOOTSTRAPOW, ziarno: int = config.ZIARNO_BOOTSTRAPU,
                   q: float = config.Q_GLOWNE) -> tuple:
    """(wynik bez losowania, tablica liczba × modele) R@q w oknie dat. Każde losowanie bierze pacjentów
    z oknem dat ze zwracaniem, w każdym foldzie osobno KOR i chorych, i jest wspólne dla wszystkich modeli,
    więc różnica modeli jest sparowana."""
    uklady = _dane_okna(predykcje, modele, pac, ukryci)
    punkt = _wynik_okna(uklady, [np.ones(n_k + n_c, int) for n_k, n_c, _ in uklady], len(modele), q)
    rng = np.random.default_rng(ziarno)
    proby = np.empty((liczba, len(modele)))
    for b in range(liczba):
        wagi = [np.concatenate([np.bincount(rng.integers(0, n_k, n_k), minlength=n_k),
                                np.bincount(rng.integers(0, n_c, n_c), minlength=n_c)]) for n_k, n_c, _ in uklady]
        proby[b] = _wynik_okna(uklady, wagi, len(modele), q)
    return punkt, proby


def przedzial(proby: np.ndarray, poziom: float = config.POZIOM_PRZEDZIALU) -> tuple:
    a = (1 - poziom) / 2
    return float(np.nanquantile(proby, a)), float(np.nanquantile(proby, 1 - a))


def werdykt(dolna: float, gorna: float) -> str:
    if dolna > 0:
        return "pobija"
    if gorna < 0:
        return "nie pobija"
    return "nierozstrzygnięte"


def sprawdzian(predykcje_modelu: pd.DataFrame, model: str, kontrola: str = None,
               liczba: int = config.LICZBA_BOOTSTRAPOW, kontrole_przebiegu: tuple = None) -> dict:
    """Sprawdzian modelu: R@5% w oknie dat modelu i najsilniejszej kontroli (albo podanej), ich różnica
    z przedziałem bootstrap i werdykt. predykcje_modelu: wynik przebieg() (kolumny model, ziarno, uklad,
    patient_id, wynik), na tym samym wyniku etapu 2 co kontrole.

    kontrole_przebiegu: (wyniki ziaren, predykcje) kontroli policzonych w przebiegu modelu, np. kontroli tą
    samą metodą, której nie ma w kontrole/ („kontrola: wszystkie skróty (XGBoost)”). Dołączają do zapisanych
    kontroli, także przy wyborze najsilniejszej, tak jak kontrola z regresją przy regresji."""
    z_k, pred_k = wczytaj_kontrole()
    if kontrole_przebiegu is not None:
        z_p, pred_p = kontrole_przebiegu
        assert set(z_p["model"]) == set(pred_p["model"]), "kontrole przebiegu: inne modele w wynikach i predykcjach"
        assert not set(z_p["model"]) & set(z_k["model"]), "kontrola przebiegu ma nazwę zapisanej kontroli"
        z_k = pd.concat([z_k, z_p], ignore_index=True)
        pred_k = pd.concat([pred_k, pred_p], ignore_index=True)
    kontrola = kontrola or najsilniejsza(z_k)
    pm = predykcje_modelu[predykcje_modelu["model"] == model]
    pk = pred_k[pred_k["model"] == kontrola]
    klucz = ["uklad", "ziarno", KOL_PACJENT]
    assert len(pm) and pm[klucz].sort_values(klucz).reset_index(drop=True).equals(
        pk[klucz].sort_values(klucz).reset_index(drop=True)), "model i kontrola mają różne pule oceny"
    rekordy = etap2.wczytaj_rekordy()
    przydzial, _ = etap2.wczytaj_przydzial()
    pac = pacjenci_robocze(rekordy, przydzial)
    # Wewnętrzne nazwy, żeby model porównany z kontrolą o tej samej nazwie (np. sama ze sobą) się nie zlał.
    para = pd.concat([pm.assign(model="model"), pk.assign(model="kontrola")])
    punkt, proby = bootstrap_okna(para, ["model", "kontrola"], pac, etap2.wczytaj_ukrytych(), liczba)
    roznica = proby[:, 0] - proby[:, 1]
    d_lo, d_hi = przedzial(roznica)
    return {
        "miara": config.MIARA_SPRAWDZIANU, "model": model, "kontrola": kontrola,
        "wynik modelu": float(punkt[0]), "wynik modelu przedział": przedzial(proby[:, 0]),
        "wynik kontroli": float(punkt[1]), "wynik kontroli przedział": przedzial(proby[:, 1]),
        "różnica": float(punkt[0] - punkt[1]), "różnica przedział": (d_lo, d_hi),
        "werdykt": werdykt(d_lo, d_hi), "losowań": liczba, "poziom": config.POZIOM_PRZEDZIALU,
    }
