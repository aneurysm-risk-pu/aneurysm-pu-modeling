"""
Etap 1: preprocessing. Z surowych plików KOR i NEURO robi jedną tabelę rekordów tygodniowych z etykietą.

Wejście:  data/raw/kor_merged_aggregated_1W_mean.csv, data/raw/neuro_merged_aggregated_1W_mean.csv
Wyjście:  data/interim/rekordy.csv                   rekordy z etykietą (1 = NEURO), wiekiem, płcią i 36 badaniami
          1-preprocessing/results/podsumowanie.json  rekordy i pacjenci po każdym kroku, wartości zamienione na brak

Kroki, liczby i decyzje: 1-preprocessing/README.md.
Uruchomienie z katalogu głównego: python 1-preprocessing/preprocessing.py
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

KATALOG_GLOWNY = Path(__file__).resolve().parents[1]
SUROWE = {
    "KOR": KATALOG_GLOWNY / "data" / "raw" / "kor_merged_aggregated_1W_mean.csv",
    "NEURO": KATALOG_GLOWNY / "data" / "raw" / "neuro_merged_aggregated_1W_mean.csv",
}
REKORDY = KATALOG_GLOWNY / "data" / "interim" / "rekordy.csv"
PODSUMOWANIE = Path(__file__).resolve().parent / "results" / "podsumowanie.json"

ETYKIETA = {"KOR": 0, "NEURO": 1}
META = ["patient_id", "custom_id", "examination_date", "patient_age", "patient_sex"]
PROG_BRAKOW = 0.60

# Badania, w których zero jest możliwym wynikiem (odsetki i liczby krwinek z rozmazu).
ZERO_MOZLIWE = {"%BAZO", "%EO", "%IG", "%LYMPH", "%MONO", "%NEUT", "%NRBC",
                "BAZO", "EO", "IG", "LYMPH", "MONO", "NEUT", "NRBC"}

# Wartości niemożliwe: reguły z 04.10.2026 (dawniej 3-sgkf-split/przygotowanie/przygotuj_dane.py).
# Skrajne, ale możliwe wyniki zostają, np. K 9–15, Na 80–100, WBC > 200, KREA > 10 przy eGFR < 30.
WARTOSCI_NIEMOZLIWE = [
    ("KREA", "KREA > 50 mg/dl (poza zakresem mg/dl, błąd jednostki)",
     lambda d: d["KREA"] > 50),
    ("KREA", "KREA > 10 mg/dl przy eGFR-MDRD >= 30 (sprzeczność z eGFR)",
     lambda d: (d["KREA"] > 10) & (d["KREA"] <= 50) & (d["eGFR-MDRD"] >= 30)),
    ("K", "K > 15 mmol/l (niezgodne z życiem)",
     lambda d: d["K"] > 15),
    ("Na", "Na < 80 mmol/l (niezgodne z życiem)",
     lambda d: d["Na"] < 80),
]


def badania(d: pd.DataFrame) -> list:
    """Kolumny z wynikami badań: wszystkie poza identyfikatorami, wiekiem, płcią i etykietą."""
    return [c for c in d.columns if c not in META and c != "label"]


def wczytaj(sciezka: Path) -> pd.DataFrame:
    """Wczytuje surowy plik i odczytuje liczby dokładnie, żeby wynik nie zależał od parsera pandas."""
    return pd.read_csv(sciezka, encoding="utf-8-sig", low_memory=False, float_precision="round_trip")


def usun_powtorzony_custom_id(d: pd.DataFrame) -> pd.DataFrame:
    """Zostawia pierwsze wystąpienie każdego custom_id w grupie."""
    return d.drop_duplicates(subset="custom_id", keep="first")


def zostaw_potrzebne_kolumny(d: pd.DataFrame) -> pd.DataFrame:
    """Zostawia identyfikatory, wiek, płeć i 40 wyników badań; usuwa jednostki, normy, nazwy badań, rozpoznanie i opisy."""
    wyniki = [c[: -len("-unit")] for c in d.columns if c.endswith("-unit")]
    return d[META + wyniki]


def usun_pacjentow_z_obu_grup(dane: dict) -> dict:
    """Usuwa z obu grup pacjentów, którzy mają rekordy i w KOR, i w NEURO."""
    wspolni = set(dane["KOR"]["patient_id"]) & set(dane["NEURO"]["patient_id"])
    return {g: d[~d["patient_id"].isin(wspolni)] for g, d in dane.items()}


def filtruj_wiek_i_plec(d: pd.DataFrame) -> pd.DataFrame:
    """Zostawia rekordy z wiekiem 18–100 lat i znaną płcią."""
    d = d[d["patient_age"].between(18, 100) & d["patient_sex"].notna()].copy()
    d["patient_sex"] = d["patient_sex"].astype(int)
    return d


def usun_bledne_wartosci(d: pd.DataFrame):
    """Zamienia na brak wartości ujemne, zera tam, gdzie zero nie jest możliwym wynikiem, i odsetki powyżej 100%."""
    d = d.copy()
    licznik = {"wartość ujemna": 0, "zero, gdzie zero nie jest możliwe": 0, "odsetek powyżej 100%": 0}
    for c in badania(d):
        maski = {
            "wartość ujemna": d[c] < 0,
            "zero, gdzie zero nie jest możliwe": (d[c] == 0) & (c not in ZERO_MOZLIWE),
            "odsetek powyżej 100%": (d[c] > 100) & c.startswith("%"),
        }
        for opis, maska in maski.items():
            licznik[opis] += int(maska.sum())
            d.loc[maska, c] = np.nan
    return d, licznik


def historia_pacjenta(d: pd.DataFrame, percentyl: float = 0.90) -> tuple[pd.DataFrame, dict]:
    """
    Skraca historię każdego pacjenta do `percentyl` (domyślnie 90. percentyla) liczby pomiarów w grupie.
    Sortuje chronologicznie i zachowuje najnowsze rekordy pacjenta (tail).
    """
    liczba_na_pacjenta = d.groupby("patient_id").size()
    limit = int(np.floor(liczba_na_pacjenta.quantile(percentyl)))
    limit = max(1, limit)

    d_sorted = d.sort_values(["patient_id", "examination_date", "custom_id"], kind="mergesort")
    d_skrocone = d_sorted.groupby("patient_id", group_keys=False).tail(limit).copy()
    d_skrocone = d_skrocone.sort_index()

    info = {
        "limit_rekordow_na_pacjenta_p90": limit,
        "pacjenci_przycieci": int((liczba_na_pacjenta > limit).sum()),
        "usuniete_rekordy": int(len(d) - len(d_skrocone)),
    }
    return d_skrocone, info


def na_liczbe_z_progiem(komorka):
    """
    Zamienia komórkę na liczbę:
    - lista {'values': [...]} daje średnią,
    - wpis poniżej progu (np. '<0.4' lub '<=0.4') daje wartość progu (0.4),
    - inny wpis nieliczbowy daje brak (NaN).
    Zwraca krotkę: (wartosc_float, liczba_zastapionych_progow).
    """
    if not isinstance(komorka, str):
        return komorka, 0
    try:
        tekst = komorka.strip()
        wartosci = ast.literal_eval(tekst)["values"] if tekst.startswith("{") else [tekst]
        liczby = []
        progi = 0
        for w in wartosci:
            s = str(w).strip()
            if not s:
                continue
            if s.startswith("<"):
                s = s.lstrip("<=").strip()
                progi += 1
            liczby.append(float(s))
    except (ValueError, SyntaxError, KeyError, TypeError):
        return np.nan, 0
    return (float(np.mean(liczby)) if liczby else np.nan), progi


def na_liczbe(komorka):
    """Wrapper zwracający samą wartość liczbową (zgodny z testami jednostkowymi)."""
    return na_liczbe_z_progiem(komorka)[0]


def zamien_na_liczby(d: pd.DataFrame):
    """Zamienia wyniki badań na liczby; zastępuje '<X' wartością progu X i zlicza zmiany."""
    d = d.copy()
    przed = d[badania(d)].notna()
    zastapione_progi = 0

    for c in badania(d):
        if d[c].dtype == object:
            wyniki = d[c].map(na_liczbe_z_progiem)
            d[c] = wyniki.map(lambda x: x[0]).astype(float)
            zastapione_progi += int(wyniki.map(lambda x: x[1]).sum())

    licznik = {
        "wynik poniżej progu '<X' zastąpiony wartością X": zastapione_progi,
        "inny wpis nieliczbowy na brak": int((przed & d[badania(d)].isna()).sum().sum()),
    }
    return d, licznik

def usun_wartosci_niemozliwe(d: pd.DataFrame):
    """Zamienia na brak wartości niemożliwe według reguł z 04.10.2026 (WARTOSCI_NIEMOZLIWE)."""
    d = d.copy()
    licznik = {}
    for cecha, opis, regula in WARTOSCI_NIEMOZLIWE:
        maska = regula(d)
        licznik[opis] = int(maska.sum())
        d.loc[maska, cecha] = np.nan
    return d, licznik


def usun_braki_ponad_60(dane: dict):
    """Usuwa badania z ponad 60% braków w którejkolwiek grupie, potem rekordy z ponad 60% braków wśród pozostałych badań."""
    braki = pd.DataFrame({g: d[badania(d)].isna().mean() for g, d in dane.items()})
    za_duze = braki.index[(braki > PROG_BRAKOW).any(axis=1)].tolist()
    wynik = {}
    for g, d in dane.items():
        d = d.drop(columns=za_duze)
        wynik[g] = d[d[badania(d)].isna().mean(axis=1) <= PROG_BRAKOW]
    return wynik, (braki.loc[za_duze] * 100).round(1)


def polacz_grupy(dane: dict) -> pd.DataFrame:
    """Łączy grupy w jedną tabelę z etykietą (1 = NEURO) i kolumnami w kolejności z README."""
    tabela = pd.concat([d.assign(label=ETYKIETA[g]) for g, d in dane.items()], ignore_index=True)
    return tabela[["patient_id", "custom_id", "examination_date", "label", "patient_age", "patient_sex"]
                  + badania(tabela)]


def stan(krok: str, dane: dict) -> dict:
    """Liczba rekordów i pacjentów w każdej grupie po danym kroku."""
    return {"krok": krok, **{g: {"rekordy": len(d), "pacjenci": int(d["patient_id"].nunique())}
                             for g, d in dane.items()}}


def dopisz(na_brak: dict, grupa: str, licznik: dict) -> None:
    """Dopisuje do podsumowania, ile wartości dany krok zamienił na brak w grupie."""
    for opis, n in licznik.items():
        na_brak.setdefault(opis, {})[grupa] = n


def przygotuj_rekordy():
    """Wykonuje kroki po kolei; zwraca tabelę rekordów i podsumowanie liczb."""
    na_brak = {}
    dane = {g: wczytaj(sciezka) for g, sciezka in SUROWE.items()}
    kroki = [stan("0 dane surowe", dane)]

    dane = {g: usun_powtorzony_custom_id(d) for g, d in dane.items()}
    kroki.append(stan("1 bez powtórzonego custom_id", dane))

    dane = {g: zostaw_potrzebne_kolumny(d) for g, d in dane.items()}
    kroki.append(stan("2 tylko potrzebne kolumny", dane))

    for g in dane:
        dane[g], licznik = zamien_na_liczby(dane[g])
        dopisz(na_brak, g, licznik)
    kroki.append(stan("3 wyniki jako liczby", dane))

    dane = usun_pacjentow_z_obu_grup(dane)
    kroki.append(stan("4 bez pacjentów obecnych w obu grupach", dane))

    dane = {g: filtruj_wiek_i_plec(d) for g, d in dane.items()}
    kroki.append(stan("5 wiek 18–100 lat i znana płeć", dane))

    info_historia = {}
    for g in dane:
        dane[g], info_historia[g] = historia_pacjenta(dane[g], percentyl=0.90)
    kroki.append(stan("5b historia pacjenta przycięta do 90. percentyla", dane))

    for g in dane:
        dane[g], licznik = usun_bledne_wartosci(dane[g])
        dopisz(na_brak, g, licznik)
    kroki.append(stan("6 błędne wartości na brak", dane))

    for g in dane:
        dane[g], licznik = usun_wartosci_niemozliwe(dane[g])
        dopisz(na_brak, g, licznik)
    kroki.append(stan("7 wartości niemożliwe na brak", dane))

    dane, usuniete_badania = usun_braki_ponad_60(dane)
    kroki.append(stan("8 bez badań i rekordów z ponad 60% braków", dane))

    tabela = polacz_grupy(dane)
    podsumowanie = {
        "wejscie": [str(s.relative_to(KATALOG_GLOWNY)) for s in SUROWE.values()],
        "wyjscie": str(REKORDY.relative_to(KATALOG_GLOWNY)),
        "kroki": kroki,
        "wartosci_na_brak": na_brak,
        "historia_pacjenta_p90": info_historia,
        "badania_usuniete_proc_brakow": usuniete_badania.to_dict(orient="index"),
        "kolumny": list(tabela.columns),
    }
    return tabela, podsumowanie


def main() -> None:
    """Tworzy rekordy i zapisuje je razem z podsumowaniem."""
    tabela, podsumowanie = przygotuj_rekordy()
    REKORDY.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(REKORDY, index=False, lineterminator="\n")
    PODSUMOWANIE.parent.mkdir(parents=True, exist_ok=True)
    PODSUMOWANIE.write_text(json.dumps(podsumowanie, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    koniec = podsumowanie["kroki"][-1]
    print(f"{podsumowanie['wyjscie']}: " + ", ".join(
        f"{g} {koniec[g]['rekordy']} rekordów ({koniec[g]['pacjenci']} pacjentów)" for g in SUROWE))
    print(f"{PODSUMOWANIE.relative_to(KATALOG_GLOWNY)}: liczby po każdym kroku")


if __name__ == "__main__":
    main()
