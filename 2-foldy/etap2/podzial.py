"""
Podział pacjentów na foldy (#36–#40).

StratifiedGroupKFold na rekordach: y = warstwa pacjenta (etykieta × wspólne okno dat × klasa liczby
rekordów), groups = pacjent. Wszystkie rekordy pacjenta są w jednym foldzie, a udział każdej warstwy
jest w foldach taki sam. Kolejność pacjentów jest losowa i zależy od ziarna.

Przydział pacjent → fold zamrażamy razem z odciskiem danych. Od tej chwili źródłem prawdy jest plik
results/pacjent_fold.csv, a nie przepis: każdy kolejny krok czyta go przez wczytaj_przydzial().

Fold testowy (ostatni) jest dostępny tylko w układzie końcowym, po jawnym test_koncowy=True. Domyślnie
uklady() daje układy robocze: jeden fold roboczy to ocena, pozostałe foldy robocze to trening.

Kolejność pacjentów mieszamy sami, a nie przez StratifiedGroupKFold(shuffle=True). W sklearn 1.6
shuffle=True psuje wyrównanie foldów, a w 1.8 jest to naprawione, więc ta sama konfiguracja dawałaby
na tych wersjach inne foldy. Porównanie strategii podziału jest w aneurysm-data
(3-sgkf-split/sgkf/results/podzial_porownanie_strategii.csv).
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from .config import (ETYKIETY_N_REK, GRANICE_N_REK, KATALOG_GLOWNY, KOL_DATA, KOL_ETYKIETA,
                     KOL_PACJENT, KOL_REKORD, LICZBA_FOLDOW, META, MIN_WARSTWA, PODSUMOWANIE_ETAPU_1,
                     REKORDY, WARSTWY, WYNIKI, ZIARNO_PODZIALU, polecenie_zamrozenia)

PLIK_PRZYDZIALU = "pacjent_fold.csv"
PLIK_META = "podzial_meta.json"
PLIK_DIAGNOSTYKI = "podzial_diagnostyka.csv"


# ---------------------------------------------------------------------------
# Pliki i odciski
# ---------------------------------------------------------------------------

def odcisk_pliku(sciezka: Path) -> str:
    """SHA-256 treści (16 znaków), z ujednoliconymi końcami linii: Git na Windowsie zamienia LF na CRLF."""
    return hashlib.sha256(Path(sciezka).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sciezka_do_zapisu(sciezka: Path) -> str:
    """Ścieżka względem katalogu głównego repo (jeśli w nim leży), zawsze z "/"."""
    sciezka = Path(sciezka).resolve()
    try:
        return sciezka.relative_to(KATALOG_GLOWNY).as_posix()
    except ValueError:
        return sciezka.as_posix()


def sciezka_z_zapisu(tekst: str) -> Path:
    sciezka = Path(tekst)
    return sciezka if sciezka.is_absolute() else KATALOG_GLOWNY / sciezka


def zapisz_json(dane: dict, sciezka: Path) -> None:
    Path(sciezka).write_text(json.dumps(dane, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def wersje() -> dict:
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__}


# ---------------------------------------------------------------------------
# Dane i tabela pacjentów
# ---------------------------------------------------------------------------

def wczytaj_rekordy(sciezka: Path = REKORDY) -> pd.DataFrame:
    """Wynik etapu 1, przed imputacją. Liczby czytamy dokładnie (round_trip), tak jak w etapie 1."""
    sciezka = Path(sciezka)
    if not sciezka.exists():
        raise FileNotFoundError(f"brak {sciezka}: uruchom najpierw python 1-preprocessing/preprocessing.py")
    rekordy = pd.read_csv(sciezka, float_precision="round_trip")
    sprawdz_rekordy(rekordy)
    rekordy[KOL_DATA] = pd.to_datetime(rekordy[KOL_DATA])
    return rekordy


def sprawdz_rekordy(rekordy: pd.DataFrame) -> None:
    """Warunki wejścia: kolumny meta bez braków, etykieta 0/1, jedna etykieta na pacjenta, unikalny custom_id."""
    brakujace = [c for c in META if c not in rekordy.columns]
    if brakujace:
        raise ValueError(f"brak kolumn {brakujace}")
    if rekordy[META].isna().any().any():
        raise ValueError("puste pola w kolumnach meta")
    if not rekordy[KOL_ETYKIETA].isin([0, 1]).all():
        raise ValueError("etykieta spoza {0, 1}")
    if rekordy.groupby(KOL_PACJENT)[KOL_ETYKIETA].nunique().gt(1).any():
        raise ValueError("pacjent ma rekordy z dwiema etykietami; etap 1 usuwa takich pacjentów")
    if rekordy[KOL_REKORD].duplicated().any():
        raise ValueError("powtórzony custom_id")


def kolumny_cech(rekordy: pd.DataFrame) -> list:
    """Wszystkie kolumny poza meta, w kolejności z pliku (38 cech: wiek, płeć i 36 badań)."""
    return [c for c in rekordy.columns if c not in META]


def etykiety_pacjentow(rekordy: pd.DataFrame) -> pd.Series:
    return rekordy.groupby(KOL_PACJENT)[KOL_ETYKIETA].max().astype(int)


def wspolne_okno_dat(rekordy: pd.DataFrame) -> tuple:
    """Przecięcie zakresów dat KOR i NEURO (29.12.2019–26.12.2021)."""
    kor = rekordy.loc[rekordy[KOL_ETYKIETA] == 0, KOL_DATA]
    neuro = rekordy.loc[rekordy[KOL_ETYKIETA] == 1, KOL_DATA]
    return max(kor.min(), neuro.min()), min(kor.max(), neuro.max())


def tabela_pacjentow(rekordy: pd.DataFrame, warstwy: tuple = WARSTWY,
                     min_warstwa: int = MIN_WARSTWA) -> pd.DataFrame:
    """Jeden wiersz na pacjenta: etykieta, liczba rekordów, okno dat i warstwa podziału.

    `w_oknie`: co najmniej połowa rekordów pacjenta leży we wspólnym oknie dat. U KOR to zawsze prawda,
    a u NEURO odróżnia chorych z lat 2020–2021 od pozostałych.
    """
    od, do = wspolne_okno_dat(rekordy)
    w_oknie = rekordy[KOL_DATA].between(od, do)
    g = rekordy.groupby(KOL_PACJENT)
    pac = pd.DataFrame({
        "label": g[KOL_ETYKIETA].max().astype(int),
        "n_rek": g.size(),
        "w_oknie": w_oknie.groupby(rekordy[KOL_PACJENT]).mean().ge(0.5),
        "rok_mediana": g[KOL_DATA].median().dt.year,
    }).reset_index()
    pac["klasa_n_rek"] = pd.cut(pac["n_rek"], GRANICE_N_REK, labels=ETYKIETY_N_REK).astype(str)
    pac["warstwa"] = _warstwy(pac, warstwy, min_warstwa)
    return pac.sort_values(KOL_PACJENT).reset_index(drop=True)


def _warstwy(pac: pd.DataFrame, warstwy: tuple, min_warstwa: int) -> pd.Series:
    if "etykieta" not in warstwy:
        raise ValueError("warstwy muszą obejmować etykietę")
    zrodla = {"etykieta": pac["label"].astype(str),
              "okno": np.where(pac["w_oknie"], "okno", "pozaokno"),
              "n_rek": "n" + pac["klasa_n_rek"]}
    klucz = pd.Series("", index=pac.index)
    for w in warstwy:
        klucz = klucz + "_" + pd.Series(zrodla[w], index=pac.index).astype(str)
    klucz = klucz.str.lstrip("_")
    male = klucz.map(klucz.value_counts()) < min_warstwa
    klucz[male] = pac.loc[male, "label"].astype(str) + "_inne"
    return klucz


# ---------------------------------------------------------------------------
# Podział
# ---------------------------------------------------------------------------

def _przydzial_sgkf(rekordy: pd.DataFrame, y: np.ndarray, liczba_foldow: int,
                    ziarno: Optional[int]) -> pd.Series:
    """StratifiedGroupKFold na rekordach: patient_id → fold.

    SGKF przetwarza pacjentów według wartości `groups`. Bez ziarna są to numery pacjentów. Z ziarnem
    każdy pacjent dostaje losowy numer roboczy (RandomState, bo jego strumień jest stały między
    wersjami NumPy), co daje losową kolejność.
    """
    pacjenci = rekordy[KOL_PACJENT].to_numpy()
    ids = np.unique(pacjenci)
    grupy = pacjenci
    if ziarno is not None:
        numer_roboczy = np.random.RandomState(ziarno).permutation(len(ids))
        grupy = numer_roboczy[np.searchsorted(ids, pacjenci)]
    przydzial = pd.Series(-1, index=ids, name="fold")
    przydzial.index.name = KOL_PACJENT
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=liczba_foldow).split(pacjenci, y, grupy)):
        przydzial.loc[np.unique(pacjenci[te])] = i
    return przydzial


def _warstwa_rekordu(rekordy: pd.DataFrame, pac: pd.DataFrame) -> np.ndarray:
    return rekordy[KOL_PACJENT].map(pac.set_index(KOL_PACJENT)["warstwa"]).to_numpy()


def zbuduj_podzial(rekordy: pd.DataFrame, pac: pd.DataFrame, liczba_foldow: int = LICZBA_FOLDOW,
                   ziarno: Optional[int] = ZIARNO_PODZIALU) -> pd.Series:
    """patient_id → fold. ziarno=None: pacjenci w kolejności numerów (czysty StratifiedGroupKFold)."""
    przydzial = _przydzial_sgkf(rekordy, _warstwa_rekordu(rekordy, pac), liczba_foldow, ziarno)
    sprawdz_podzial(pac, przydzial, liczba_foldow)
    return przydzial


def sprawdz_podzial(pac: pd.DataFrame, przydzial: pd.Series, liczba_foldow: int) -> None:
    """Warunki konieczne: ich złamanie oznacza błąd, a nie gorszy podział."""
    assert przydzial.index.is_unique, "pacjent występuje w przydziale więcej niż raz"
    assert set(przydzial.index) == set(pac[KOL_PACJENT]), "przydział nie pokrywa tabeli pacjentów"
    assert set(przydzial) == set(range(liczba_foldow)), "fold bez pacjentów albo pacjent bez foldu"
    chorzy = pac.set_index(KOL_PACJENT)["label"].groupby(przydzial).sum()
    assert (chorzy > 0).all(), "fold bez chorych"


def fold_testowy(przydzial: pd.Series) -> int:
    """Ostatni fold przydziału: odłożony do końcowego testu."""
    return int(przydzial.max())


def foldy_robocze(przydzial: pd.Series) -> list:
    return list(range(fold_testowy(przydzial)))


class Uklad(NamedTuple):
    """Jeden układ treningu i oceny. `trening` i `ocena` to pozycje rekordów (iloc) w tabeli rekordów."""
    nazwa: str           # "roboczy_<fold>" albo "koncowy"
    fold_oceny: int
    trening: np.ndarray
    ocena: np.ndarray


def uklady(rekordy: pd.DataFrame, przydzial: Optional[pd.Series] = None,
           test_koncowy: bool = False) -> list:
    """Układy robocze (ocena na każdym foldzie roboczym, trening na pozostałych roboczych) albo,
    tylko po jawnym test_koncowy=True, układ końcowy (trening na foldach roboczych, ocena na testowym).

    W układach roboczych pacjenci foldu testowego nie trafiają ani do treningu, ani do oceny.
    """
    if przydzial is None:
        przydzial, _ = wczytaj_przydzial()
    fold_rekordu = rekordy[KOL_PACJENT].map(przydzial)
    if fold_rekordu.isna().any():
        raise ValueError("w rekordach są pacjenci spoza przydziału")
    robocze, testowy = foldy_robocze(przydzial), fold_testowy(przydzial)
    if test_koncowy:
        plan = [("koncowy", testowy, robocze)]
    else:
        plan = [(f"roboczy_{f}", f, [g for g in robocze if g != f]) for f in robocze]
    wynik = []
    for nazwa, fold, foldy_treningu in plan:
        trening = np.flatnonzero(fold_rekordu.isin(foldy_treningu).to_numpy())
        ocena = np.flatnonzero(fold_rekordu.eq(fold).to_numpy())
        sprawdz_uklad(przydzial, rekordy[KOL_PACJENT].iloc[trening], rekordy[KOL_PACJENT].iloc[ocena],
                      fold, test_koncowy)
        wspolne = set(rekordy[KOL_REKORD].iloc[trening]) & set(rekordy[KOL_REKORD].iloc[ocena])
        assert not wspolne, f"{nazwa}: {len(wspolne)} custom_id w treningu i w ocenie"
        wynik.append(Uklad(nazwa, fold, trening, ocena))
    return wynik


def sprawdz_uklad(przydzial: pd.Series, pacjenci_trening, pacjenci_ocena, fold_oceny: int,
                  test_koncowy: bool = False) -> None:
    """Sprawdza, z których foldów pochodzą pacjenci treningu i oceny jednego układu (#47).

    Układ roboczy: ocena na foldzie `fold_oceny`, trening na pozostałych foldach roboczych; fold
    testowy nie występuje nigdzie. Układ końcowy: trening na foldach roboczych, ocena na testowym.
    """
    trening, ocena = set(pd.unique(pacjenci_trening)), set(pd.unique(pacjenci_ocena))
    assert not trening & ocena, f"układ foldu {fold_oceny}: {len(trening & ocena)} pacjentów w treningu i w ocenie"
    foldy_treningu = set(przydzial.loc[list(trening)].astype(int))
    foldy_oceny = set(przydzial.loc[list(ocena)].astype(int))
    robocze, testowy = set(foldy_robocze(przydzial)), fold_testowy(przydzial)
    if test_koncowy:
        oczekiwany_trening, oczekiwana_ocena = robocze, {testowy}
    else:
        oczekiwany_trening, oczekiwana_ocena = robocze - {fold_oceny}, {fold_oceny}
    assert foldy_treningu == oczekiwany_trening and foldy_oceny == oczekiwana_ocena, (
        f"układ foldu {fold_oceny}: trening z foldów {sorted(foldy_treningu)} (oczekiwano "
        f"{sorted(oczekiwany_trening)}), ocena z {sorted(foldy_oceny)} (oczekiwano {sorted(oczekiwana_ocena)})")


def foldy_wewnetrzne(rekordy: pd.DataFrame, pacjenci_treningu, liczba: int = 3,
                     ziarno: int = 42) -> list:
    """Foldy do strojenia wewnątrz treningu jednego układu: ta sama metoda i te same warstwy.

    Zwraca listę par (pacjenci treningu, pacjenci walidacji) jako tablice patient_id.
    """
    pac = tabela_pacjentow(rekordy)
    czesc = rekordy[rekordy[KOL_PACJENT].isin(set(pacjenci_treningu))]
    przydzial = _przydzial_sgkf(czesc, _warstwa_rekordu(czesc, pac), liczba, ziarno)
    return [(przydzial.index[przydzial != i].to_numpy(), przydzial.index[przydzial == i].to_numpy())
            for i in range(liczba)]


# ---------------------------------------------------------------------------
# Diagnostyka foldów (#40)
# ---------------------------------------------------------------------------

def diagnostyka(rekordy: pd.DataFrame, pac: pd.DataFrame, przydzial: pd.Series) -> pd.DataFrame:
    """Porównanie wszystkich foldów, także testowego, wyłącznie na zmiennych podziału (decyzja
    z 02.12.2026): liczebności, liczba rekordów na pacjenta i udział wspólnego okna dat. Funkcja
    nie czyta wartości badań."""
    od, do = wspolne_okno_dat(rekordy)
    p = pac.set_index(KOL_PACJENT).join(przydzial)
    fold_rekordu = rekordy[KOL_PACJENT].map(przydzial)
    rekord_w_oknie = rekordy[KOL_DATA].between(od, do)

    def udzial(maska: pd.Series) -> float:
        return float(maska.mean()) if len(maska) else np.nan

    wiersze = []
    for f in sorted(przydzial.unique()):
        s = p[p["fold"] == f]
        kor, neuro = s[s["label"] == 0], s[s["label"] == 1]
        rek = rekordy[fold_rekordu.eq(f)]
        wiersze.append({
            "fold": int(f),
            "pacjenci": len(s),
            "rekordy": len(rek),
            "chorzy": len(neuro),
            "udzial_chorych_pacjenci": udzial(s["label"].eq(1)),
            "udzial_chorych_rekordy": udzial(rek[KOL_ETYKIETA].eq(1)),
            "chorzy_w_oknie": udzial(neuro["w_oknie"]),
            "chorzy_rok_mediana": float(neuro["rok_mediana"].median()),
            "kor_1_rek": udzial(kor["n_rek"].eq(1)),
            "kor_5plus_rek": udzial(kor["n_rek"].ge(5)),
            "neuro_1_rek": udzial(neuro["n_rek"].eq(1)),
            "neuro_5plus_rek": udzial(neuro["n_rek"].ge(5)),
            "kor_rek_w_oknie": udzial(rekord_w_oknie[rek.index[rek[KOL_ETYKIETA] == 0]]),
            "neuro_rek_w_oknie": udzial(rekord_w_oknie[rek.index[rek[KOL_ETYKIETA] == 1]]),
        })
    return pd.DataFrame(wiersze).round(4)


def rozstepy(diag: pd.DataFrame) -> dict:
    """Różnica między największą a najmniejszą wartością w foldach; udziały w punktach procentowych."""
    r = lambda k: float(diag[k].max() - diag[k].min())  # noqa: E731
    return {
        "udzial_chorych_pacjenci_pp": round(100 * r("udzial_chorych_pacjenci"), 3),
        "udzial_chorych_rekordy_pp": round(100 * r("udzial_chorych_rekordy"), 3),
        "rekordy_wzgl_proc": round(100 * r("rekordy") / float(diag["rekordy"].mean()), 3),
        "chorzy_w_oknie_pp": round(100 * r("chorzy_w_oknie"), 3),
        "neuro_5plus_rek_pp": round(100 * r("neuro_5plus_rek"), 3),
    }


# ---------------------------------------------------------------------------
# Zapis i odczyt: przydział jest zamrożonym plikiem, a nie przepisem
# ---------------------------------------------------------------------------

def zapisz_podzial(rekordy: pd.DataFrame, pac: pd.DataFrame, przydzial: pd.Series, diag: pd.DataFrame,
                   sciezka_danych: Path = REKORDY, katalog: Path = WYNIKI, ziarno: int = ZIARNO_PODZIALU,
                   warstwy: tuple = WARSTWY, min_warstwa: int = MIN_WARSTWA) -> dict:
    """Zamraża przydział: pacjent_fold.csv i podzial_meta.json (odciski danych i przydziału, ustawienia,
    wersje bibliotek). Bez znaczników czasu, żeby drugie uruchomienie dawało identyczne pliki.
    `ziarno`, `warstwy` i `min_warstwa` to ustawienia, z którymi powstał przydział."""
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    tabela = pac[[KOL_PACJENT, "label", "warstwa"]].merge(przydzial.reset_index(), on=KOL_PACJENT)
    tabela[[KOL_PACJENT, "fold", "label", "warstwa"]].to_csv(katalog / PLIK_PRZYDZIALU, index=False)
    od, do = wspolne_okno_dat(rekordy)
    liczba_foldow = int(przydzial.max()) + 1
    meta = {
        "metoda": "StratifiedGroupKFold na rekordach: y = warstwa pacjenta, groups = pacjent, "
                  "losowa kolejność pacjentów sterowana ziarnem",
        "ustawienia": {"liczba_foldow": liczba_foldow, "fold_testowy": liczba_foldow - 1,
                       "ziarno": ziarno, "warstwy": list(warstwy), "min_warstwa": min_warstwa,
                       "klasy_liczby_rekordow": ETYKIETY_N_REK},
        "wspolne_okno_dat": [od.date().isoformat(), do.date().isoformat()],
        "plik_danych": sciezka_do_zapisu(sciezka_danych),
        "odcisk_danych_sha256": odcisk_pliku(sciezka_danych),
        "podsumowanie_etapu_1": ({"plik": sciezka_do_zapisu(PODSUMOWANIE_ETAPU_1),
                                  "odcisk_sha256": odcisk_pliku(PODSUMOWANIE_ETAPU_1)}
                                 if PODSUMOWANIE_ETAPU_1.exists() else None),
        "odcisk_przydzialu_sha256": odcisk_pliku(katalog / PLIK_PRZYDZIALU),
        "rekordy": int(len(rekordy)),
        "pacjenci": int(len(pac)),
        "chorzy": int(pac["label"].sum()),
        "warstwy": {w: int(n) for w, n in pac["warstwa"].value_counts().sort_index().items()},
        "rozstepy_miedzy_foldami": rozstepy(diag),
        "wersje": wersje(),
    }
    zapisz_json(meta, katalog / PLIK_META)
    return meta


def wczytaj_tabele_przydzialu(katalog: Path = WYNIKI) -> tuple:
    """(tabela patient_id → fold, label, warstwa; metadane) po sprawdzeniu danych i pliku przydziału.

    Odrzuca przydział, jeśli od zamrożenia zmienił się plik danych albo plik przydziału, jeśli plik jest
    ucięty lub uszkodzony i jeśli nie pokrywa dokładnie pacjentów z danych albo ich etykiet.
    """
    katalog = Path(katalog)
    if not (katalog / PLIK_META).exists():
        raise FileNotFoundError(f"brak zamrożonego przydziału w {katalog}: uruchom {polecenie_zamrozenia()}")
    meta = json.loads((katalog / PLIK_META).read_text(encoding="utf-8"))
    if katalog.resolve() == Path(WYNIKI).resolve() and meta["ustawienia"]["liczba_foldow"] != LICZBA_FOLDOW:
        raise RuntimeError(f"zamrożony przydział w {katalog} ma {meta['ustawienia']['liczba_foldow']} foldów, "
                           f"a ustawienia {LICZBA_FOLDOW}; uruchom {polecenie_zamrozenia()}")
    dane = sciezka_z_zapisu(meta["plik_danych"])
    if odcisk_pliku(dane) != meta["odcisk_danych_sha256"]:
        raise RuntimeError(f"{dane.name} zmienił się od zamrożenia podziału; jeśli to nowa wersja etapu 1, "
                           f"uruchom {polecenie_zamrozenia()}")
    plik = katalog / PLIK_PRZYDZIALU
    if odcisk_pliku(plik) != meta["odcisk_przydzialu_sha256"]:
        raise RuntimeError(f"{PLIK_PRZYDZIALU} zmienił się od zamrożenia")

    t = pd.read_csv(plik)
    if list(t.columns) != [KOL_PACJENT, "fold", "label", "warstwa"]:
        raise RuntimeError(f"{PLIK_PRZYDZIALU}: nieoczekiwane kolumny {list(t.columns)}")
    if t[KOL_PACJENT].isna().any() or t[KOL_PACJENT].duplicated().any():
        raise RuntimeError(f"{PLIK_PRZYDZIALU}: brakujący albo powtórzony patient_id")
    if not pd.api.types.is_integer_dtype(t["fold"]):
        raise RuntimeError(f"{PLIK_PRZYDZIALU}: nieprawidłowy numer foldu")
    if set(t["fold"]) != set(range(meta["ustawienia"]["liczba_foldow"])):
        raise RuntimeError(f"{PLIK_PRZYDZIALU}: foldy inne niż w ustawieniach")
    if len(t) != meta["pacjenci"]:
        raise RuntimeError(f"{PLIK_PRZYDZIALU}: {len(t)} pacjentów, oczekiwano {meta['pacjenci']}")
    etykiety = pd.read_csv(dane, usecols=[KOL_PACJENT, KOL_ETYKIETA]).groupby(KOL_PACJENT)[KOL_ETYKIETA]
    if etykiety.nunique().gt(1).any():
        raise RuntimeError("w danych są pacjenci z dwiema etykietami")
    t = t.set_index(KOL_PACJENT)
    if set(t.index) != set(etykiety.max().index):
        raise RuntimeError(f"{PLIK_PRZYDZIALU} nie pokrywa dokładnie pacjentów z danych")
    if not t["label"].sort_index().equals(etykiety.max().sort_index().astype(t["label"].dtype)):
        raise RuntimeError(f"etykiety w {PLIK_PRZYDZIALU} nie zgadzają się z danymi")
    return t, meta


def wczytaj_przydzial(katalog: Path = WYNIKI) -> tuple:
    """(przydział patient_id → fold, metadane) po sprawdzeniu danych i pliku przydziału."""
    tabela, meta = wczytaj_tabele_przydzialu(katalog)
    return tabela["fold"], meta
