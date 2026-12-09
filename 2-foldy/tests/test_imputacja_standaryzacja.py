"""
Testy imputacji w układach foldów (#47) i standaryzacji wewnątrz układu (#51).

Na małych danych syntetycznych, bez prawdziwych danych i bez zamrożonego podziału, więc działają
na każdym komputerze w kilka sekund. Ostatni test sprawdza zapisane foldy po imputacji (pomijany bez nich).
Przeniesione z aneurysm-data (3-sgkf-split/sgkf/tests/test_imputacja_standaryzacja.py, f45008c)
i dostosowane: imputacja daje teraz wynik identyczny co do bitu, więc testy nie potrzebują tolerancji.

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_imputacja_standaryzacja.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from etap2 import config  # noqa: E402
from etap2.imputacja import dopasuj, imputuj, imputuj_uklady, uzupelnione, wczytaj_uklad  # noqa: E402
from etap2.podzial import uklady  # noqa: E402
from etap2.standaryzacja import standaryzuj_fold, z_standaryzacja  # noqa: E402

P, R, D, E = config.KOL_PACJENT, config.KOL_REKORD, config.KOL_DATA, config.KOL_ETYKIETA
CECHY = ["a", "b", "c", "d"]
SZYBKIE = {"max_iter": 2, "n_estimators": 10, "max_depth": 6}   # tylko do testów, nie do wyników


def dane(n_pac=250, seed=0) -> tuple:
    """Rekordy z brakami i przydziałem pacjentów dla bieżącej liczby foldów."""
    rng = np.random.default_rng(seed)
    wiersze = []
    for p in range(n_pac):
        for k in range(int(rng.integers(1, 4))):
            x = rng.normal(0, 1)
            wiersze.append({P: p, R: f"{p}-{k}", D: pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=k),
                            E: int(p % 7 == 0),
                            "a": 10 + 2 * x + rng.normal(0, .3), "b": 5 - x + rng.normal(0, .3),
                            "c": 50 + 10 * x + rng.normal(0, 2), "d": rng.gamma(2, 2)})
    df = pd.DataFrame(wiersze)
    df[CECHY] = df[CECHY].mask(rng.random((len(df), len(CECHY))) < 0.25)
    przydzial = pd.Series(np.arange(n_pac) % config.LICZBA_FOLDOW,
                          index=pd.Index(np.arange(n_pac), name=P), name="fold")
    return df, przydzial


def _imputuj_uklady(df, przydzial, test_koncowy=False) -> dict:
    X = df[CECHY]
    return {u.fold_oceny: imputuj(X.iloc[u.trening].reset_index(drop=True), X.iloc[u.ocena].reset_index(drop=True),
                                  SZYBKIE)
            for u in uklady(df, przydzial, test_koncowy)}


def odrzuca(funkcja, wyjatek, opis):
    try:
        funkcja()
    except wyjatek:
        return
    raise AssertionError(f"przyjęto {opis}")


# ---------------------------------------------------------------------------
# #47: imputacja w układach
# ---------------------------------------------------------------------------

def test_uklady_robocze_nie_zaleza_od_foldu_testowego():
    """Dowolna zmiana danych foldu testowego (wartości i braki) nie zmienia zaimputowanych układów
    roboczych, co do bitu: imputer foldu testowego nie widzi."""
    df, przydzial = dane()
    przed = _imputuj_uklady(df, przydzial)
    assert sorted(przed) == list(range(config.LICZBA_FOLDOW - 1))
    zmienione = df.copy()
    testowy = config.LICZBA_FOLDOW - 1
    w_testowym = zmienione[P].map(przydzial).eq(testowy)
    zmienione.loc[w_testowym, CECHY] = zmienione.loc[w_testowym, CECHY].fillna(0) * 100 + 7
    zmienione.loc[w_testowym & (zmienione.index % 2 == 0), "a"] = np.nan
    po = _imputuj_uklady(zmienione, przydzial)
    for fold in przed:
        for a, b in zip(przed[fold], po[fold]):
            assert np.array_equal(a, b), f"układ roboczy {fold} zależy od danych foldu testowego"


def test_imputacja_powtarzalna_co_do_bitu():
    df, przydzial = dane()
    pierwszy, drugi = _imputuj_uklady(df, przydzial), _imputuj_uklady(df, przydzial)
    for fold in pierwszy:
        for a, b in zip(pierwszy[fold], drugi[fold]):
            assert np.array_equal(a, b), f"układ {fold}: dwa przebiegi różnią się"


def test_uklad_koncowy_uczy_na_foldach_roboczych_i_ocenia_testowy():
    df, przydzial = dane()
    wyniki = _imputuj_uklady(df, przydzial, test_koncowy=True)
    testowy = config.LICZBA_FOLDOW - 1
    assert list(wyniki) == [testowy]
    X_trening, X_ocena = wyniki[testowy]
    assert len(X_trening) == df[P].map(przydzial).lt(testowy).sum()
    assert len(X_ocena) == df[P].map(przydzial).eq(testowy).sum()
    assert not np.isnan(X_trening).any() and not np.isnan(X_ocena).any()


def test_zapis_dowolnej_listy_cech_odczyt_i_uzupelnione():
    """Imputacja przyjmuje dowolną listę cech. Odczyt sprawdza przydział i odcisk plików, układ końcowy
    wymaga jawnej flagi, a uzupelnione() wskazuje dokładnie braki sprzed imputacji."""
    df, przydzial = dane()
    meta = {"plik_danych": "test", "odcisk_danych_sha256": "dane", "odcisk_przydzialu_sha256": "przydzial"}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for koncowy in (False, True):
            imputuj_uklady(df, przydzial, meta, cechy=["a", "c"], zestaw="a_c", test_koncowy=koncowy,
                           katalog_foldow=tmp, parametry=SZYBKIE, wypisz=lambda *_: None)
        trening, ocena = wczytaj_uklad("roboczy_1", "a_c", katalog_foldow=tmp, meta_przydzialu=meta)
        assert list(ocena.columns) == config.META + ["a", "c"]
        assert set(ocena[P]) == set(przydzial.index[przydzial == 1]) and not ocena[["a", "c"]].isna().any().any()

        wpisane = uzupelnione(df, ocena)
        przed = df.set_index(R).loc[ocena[R], ["a", "c"]]
        assert list(wpisane.columns) == ["a", "c"] and wpisane.to_numpy().any()
        assert np.array_equal(wpisane.to_numpy(), przed.isna().to_numpy())
        zmierzone = ~wpisane.to_numpy()
        assert np.allclose(ocena[["a", "c"]].to_numpy()[zmierzone], przed.to_numpy()[zmierzone]), \
            "imputacja zmieniła wartości zmierzone"

        odrzuca(lambda: wczytaj_uklad("koncowy", "a_c", katalog_foldow=tmp, meta_przydzialu=meta),
                PermissionError, "układ końcowy bez test_koncowy=True")
        _, ocena_koncowa = wczytaj_uklad("koncowy", "a_c", test_koncowy=True, katalog_foldow=tmp,
                                         meta_przydzialu=meta)
        assert set(ocena_koncowa[P]) == set(przydzial.index[przydzial == config.LICZBA_FOLDOW - 1])
        odrzuca(lambda: wczytaj_uklad("roboczy_1", "a_c", katalog_foldow=tmp,
                                      meta_przydzialu={**meta, "odcisk_przydzialu_sha256": "inny"}),
                RuntimeError, "foldy z innego przydziału")
        ocena.assign(a=ocena["a"] + 1).to_parquet(tmp / "a_c" / "roboczy_1_ocena.parquet", index=False)
        odrzuca(lambda: wczytaj_uklad("roboczy_1", "a_c", katalog_foldow=tmp, meta_przydzialu=meta),
                RuntimeError, "zmieniony plik układu")
        odrzuca(lambda: imputuj_uklady(df, przydzial, meta, cechy=["a", P], zestaw="zly", katalog_foldow=tmp),
                ValueError, "kolumnę meta jako cechę")


# ---------------------------------------------------------------------------
# #51: skalowanie w imputacji i standaryzacja dla modeli tylko na treningu
# ---------------------------------------------------------------------------

def test_skaler_imputacji_dopasowany_na_kompletnych_wierszach_treningu():
    df, przydzial = dane()
    u = uklady(df, przydzial)[0]
    X_trening = df[CECHY].iloc[u.trening]
    skaler, _, _ = dopasuj(X_trening.reset_index(drop=True), SZYBKIE)
    kompletne = X_trening.dropna()
    assert np.allclose(skaler.data_min_, kompletne.min().to_numpy())
    assert np.allclose(skaler.data_max_, kompletne.max().to_numpy())
    assert not np.allclose(skaler.data_max_, df[CECHY].dropna().max().to_numpy()), \
        "skaler ma zakres całych danych, a nie treningu"


def test_standaryzacja_dopasowana_tylko_na_treningu():
    rng = np.random.default_rng(1)
    X_trening = rng.normal(10, 2, (200, 3))
    X_ocena = rng.normal(30, 5, (50, 3))          # celowo inny rozkład
    skaler, X_trening_s, X_ocena_s = standaryzuj_fold(X_trening, X_ocena)
    assert np.allclose(skaler.mean_, X_trening.mean(axis=0))
    assert np.allclose(skaler.scale_, X_trening.std(axis=0))
    assert np.allclose(X_trening_s.mean(axis=0), 0) and np.allclose(X_trening_s.std(axis=0), 1)
    assert X_ocena_s.mean() > 5, "część oceny przeskalowana własnymi statystykami (wyciek)"
    skaler2, X_trening_s2, _ = standaryzuj_fold(X_trening, X_ocena * 100)
    assert np.array_equal(skaler.mean_, skaler2.mean_) and np.array_equal(X_trening_s, X_trening_s2)


def test_model_ze_standaryzacja_dopasowuje_skaler_przy_fit():
    rng = np.random.default_rng(2)
    X_trening = rng.normal(100, 20, (300, 3))
    y_trening = (X_trening[:, 0] + rng.normal(0, 10, 300) > 100).astype(int)
    model = z_standaryzacja(LogisticRegression(max_iter=1000)).fit(X_trening, y_trening)
    assert np.allclose(model.named_steps["standaryzacja"].mean_, X_trening.mean(axis=0))
    model.predict_proba(rng.normal(0, 1, (40, 3)))
    assert np.allclose(model.named_steps["standaryzacja"].mean_, X_trening.mean(axis=0)), \
        "predykcja zmieniła skaler"


def test_standaryzacja_odrzuca_braki():
    X = np.array([[1.0, np.nan], [2.0, 3.0]])
    odrzuca(lambda: standaryzuj_fold(X, X), ValueError, "dane z brakami do standaryzacji")


# ---------------------------------------------------------------------------
# Zapisane foldy po imputacji (prawdziwe dane)
# ---------------------------------------------------------------------------

def test_zapisane_foldy_robocze_zgodne_z_opisem():
    opis = config.FOLDY_IMPUTOWANE / config.ZESTAW_CECH / "opis_robocze.json"
    if not opis.exists() or not (config.WYNIKI / "podzial_meta.json").exists():
        print("    [pominięty] brak foldów po imputacji: uruchom python 2-foldy/uruchom.py")
        return
    for fold in range(config.LICZBA_FOLDOW - 1):
        nazwa = f"roboczy_{fold}"
        trening, ocena = wczytaj_uklad(nazwa)          # sprawdza przydział, dane i odcisk plików
        assert not set(trening[P]) & set(ocena[P]) and not trening.isna().any().any()


if __name__ == "__main__":
    testy = [(nazwa, fn) for nazwa, fn in dict(globals()).items() if nazwa.startswith("test_")]
    bledy = 0
    for nazwa, fn in testy:
        try:
            fn()
            print(f"  OK   {nazwa}")
        except AssertionError as e:
            bledy += 1
            print(f"  BŁĄD {nazwa}: {e}")
    print(f"\n{len(testy) - bledy}/{len(testy)} testów przeszło")
    sys.exit(1 if bledy else 0)
