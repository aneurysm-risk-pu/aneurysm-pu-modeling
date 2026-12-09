"""
Testy podziału na foldy i list ukrytych chorych (etap2/podzial.py, etap2/ukrywanie.py).

Własności sprawdzamy na danych syntetycznych, w których znamy prawidłową odpowiedź; zapis i odczyt
zamrożonych plików na danych syntetycznych w katalogu tymczasowym. Ostatnie testy sprawdzają zamrożone
pliki w 2-foldy/results/ na data/interim/rekordy.csv; bez nich są pomijane.
Przeniesione z aneurysm-data (3-sgkf-split/sgkf/tests/test_podzial.py, f45008c) i dostosowane.

Uruchomienie z katalogu głównego: python 2-foldy/tests/test_podzial.py
"""

import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from etap2 import config  # noqa: E402
from etap2.podzial import (_przydzial_sgkf, diagnostyka, etykiety_pacjentow, fold_testowy,  # noqa: E402
                           foldy_wewnetrzne, odcisk_pliku, rozstepy, sprawdz_rekordy, sprawdz_uklad,
                           tabela_pacjentow, uklady, wczytaj_przydzial, wczytaj_rekordy, zapisz_podzial,
                           zbuduj_podzial)
from etap2.ukrywanie import wczytaj_ukrytych, zapisz_listy, zbuduj_listy_ukrytych  # noqa: E402

P, R, D, E = config.KOL_PACJENT, config.KOL_REKORD, config.KOL_DATA, config.KOL_ETYKIETA


# ---------------------------------------------------------------------------
# Dane syntetyczne
# ---------------------------------------------------------------------------

def dane_testowe(n_pac=2000, udzial_chorych=0.1, seed=0) -> pd.DataFrame:
    """Układ jak w prawdziwych danych: KOR w latach 2020–2021, NEURO głównie wcześniej i z dłuższą
    historią. Każdy pacjent ma jedną etykietę, tak jak po etapie 1."""
    rng = np.random.default_rng(seed)
    wiersze = []
    for p in range(1, n_pac + 1):
        chory = p > n_pac * (1 - udzial_chorych)
        n = int(rng.integers(1, 9) if chory else rng.integers(1, 4))
        if chory:
            start = pd.Timestamp("2020-06-01") if rng.random() < 0.15 else pd.Timestamp("2014-01-01")
        else:
            start = pd.Timestamp("2020-01-15") + pd.Timedelta(days=int(rng.integers(0, 500)))
        for k in range(n):
            wiersze.append({P: p, R: f"{p}-{k}", D: start + pd.Timedelta(days=7 * k), E: int(chory),
                            "c0": rng.normal(10, 2)})
    return pd.DataFrame(wiersze)


def podzial_testowy(df, liczba_foldow=config.LICZBA_FOLDOW, ziarno=42,
                    warstwy=config.WARSTWY, min_warstwa=10):
    pac = tabela_pacjentow(df, warstwy=warstwy, min_warstwa=min_warstwa)
    return pac, zbuduj_podzial(df, pac, liczba_foldow, ziarno)


def zamroz_testowo(katalog: Path):
    """Zapisuje dane syntetyczne i zamraża ich podział w katalogu tymczasowym."""
    sciezka = katalog / "rekordy.csv"
    dane_testowe().to_csv(sciezka, index=False)
    df = wczytaj_rekordy(sciezka)
    pac, przydzial = podzial_testowy(df)
    meta = zapisz_podzial(df, pac, przydzial, diagnostyka(df, pac, przydzial), sciezka_danych=sciezka,
                          katalog=katalog, min_warstwa=10)
    return df, przydzial, meta


def odrzuca(funkcja, wyjatek, opis):
    try:
        funkcja()
    except wyjatek:
        return
    raise AssertionError(f"przyjęto {opis}")


# ---------------------------------------------------------------------------
# Warunki konieczne
# ---------------------------------------------------------------------------

def test_kazdy_pacjent_dokladnie_w_jednym_foldzie():
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    assert przydzial.index.is_unique
    assert set(przydzial.index) == set(df[P])
    assert set(przydzial.unique()) == set(range(config.LICZBA_FOLDOW))


def test_wczytaj_rekordy_odrzuca_dwie_etykiety_i_powtorzony_custom_id():
    df = dane_testowe(n_pac=50)
    sprawdz_rekordy(df)
    dwie_etykiety = pd.concat([df, df.iloc[[0]].assign(**{E: 1 - df[E].iloc[0], R: "nowy"})])
    powtorzony = pd.concat([df, df.iloc[[0]].assign(**{D: pd.Timestamp("2021-01-01")})])
    odrzuca(lambda: sprawdz_rekordy(dwie_etykiety), ValueError, "pacjenta z dwiema etykietami")
    odrzuca(lambda: sprawdz_rekordy(powtorzony), ValueError, "powtórzony custom_id")


def test_uklady_rozlaczne_i_pokrywaja_foldy_robocze():
    """W każdym układzie pacjenci i custom_id treningu i oceny są rozłączni, fold testowy nie występuje,
    a każdy rekord foldów roboczych jest w ocenie dokładnie raz."""
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    robocze = df[P].map(przydzial).lt(fold_testowy(przydzial)).to_numpy()
    ocenione = []
    for u in uklady(df, przydzial):
        assert not set(df[P].iloc[u.trening]) & set(df[P].iloc[u.ocena])
        assert not set(df[R].iloc[u.trening]) & set(df[R].iloc[u.ocena])
        assert robocze[u.trening].all() and robocze[u.ocena].all(), "fold testowy w układzie roboczym"
        assert len(u.trening) + len(u.ocena) == robocze.sum()
        ocenione.extend(u.ocena)
    assert sorted(ocenione) == np.flatnonzero(robocze).tolist(), "rekord roboczy pominięty albo powtórzony w ocenie"


def test_fold_testowy_tylko_w_jawnym_ukladzie_koncowym():
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    assert [u.nazwa for u in uklady(df, przydzial)] == [
        f"roboczy_{fold}" for fold in range(config.LICZBA_FOLDOW - 1)
    ]
    (u,) = uklady(df, przydzial, test_koncowy=True)
    testowy = fold_testowy(przydzial)
    assert (u.nazwa, u.fold_oceny) == ("koncowy", testowy)
    assert set(df[P].iloc[u.trening]) == set(przydzial.index[przydzial < testowy])
    assert set(df[P].iloc[u.ocena]) == set(przydzial.index[przydzial == testowy])
    assert not set(df[R].iloc[u.trening]) & set(df[R].iloc[u.ocena])


def test_kontrola_ukladu_odrzuca_fold_testowy_w_treningu():
    liczba_foldow = config.LICZBA_FOLDOW
    testowy = liczba_foldow - 1
    robocze = list(range(testowy))
    przydzial = pd.Series(np.arange(250) % liczba_foldow, index=pd.Index(np.arange(250), name=P), name="fold")
    pac = lambda foldy: przydzial.index[przydzial.isin(foldy)]  # noqa: E731
    trening_roboczy = [f for f in robocze if f != 0]
    sprawdz_uklad(przydzial, pac(trening_roboczy), pac([0]), 0)
    sprawdz_uklad(przydzial, pac(robocze), pac([testowy]), testowy, test_koncowy=True)
    for trening, ocena, fold, koncowy in [
        (robocze + [testowy], [0], 0, False),                           # fold testowy w treningu
        ([f for f in trening_roboczy if f != trening_roboczy[-1]], [0], 0, False),  # brakuje foldu roboczego
        (trening_roboczy, [0, testowy], 0, False),                     # fold testowy w ocenie
        (robocze[:-1], [testowy], testowy, True),                      # układ końcowy bez foldu roboczego
    ]:
        odrzuca(lambda: sprawdz_uklad(przydzial, pac(trening), pac(ocena), fold, koncowy), AssertionError,
                f"błędny układ: trening {trening}, ocena {ocena}")


def test_inna_liczba_foldow_fold_testowy_to_ostatni():
    """Liczba foldów to tylko ustawienie: fold testowy jest zawsze ostatni, a pozostałe są robocze."""
    df = dane_testowe()
    for liczba in (3, 6):
        _, przydzial = podzial_testowy(df, liczba_foldow=liczba)
        assert fold_testowy(przydzial) == liczba - 1
        assert [u.fold_oceny for u in uklady(df, przydzial)] == list(range(liczba - 1))
        (koncowy,) = uklady(df, przydzial, test_koncowy=True)
        assert set(df[P].iloc[koncowy.ocena]) == set(przydzial.index[przydzial == liczba - 1])
        assert set(zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(df), udzial=0.3)["fold"]) == set(range(liczba))


def test_diagnostyka_obejmuje_fold_testowy_tylko_zmiennymi_podzialu():
    """Tabela #40 ma wszystkie foldy, ale liczy się z samych kolumn meta, bez wartości badań."""
    df = dane_testowe()
    pac, przydzial = podzial_testowy(df)
    diag = diagnostyka(df[config.META], pac, przydzial)
    assert diag["fold"].tolist() == list(range(config.LICZBA_FOLDOW))
    assert diag["pacjenci"].sum() == df[P].nunique() and diag["rekordy"].sum() == len(df)
    assert diag["chorzy"].sum() == etykiety_pacjentow(df).sum()


# ---------------------------------------------------------------------------
# Listy ukrytych
# ---------------------------------------------------------------------------

def test_listy_ukrytych_stale_i_z_rownym_udzialem_w_kazdym_foldzie():
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    etykiety = etykiety_pacjentow(df)
    a = zbuduj_listy_ukrytych(przydzial, etykiety)
    b = zbuduj_listy_ukrytych(przydzial.sample(frac=1, random_state=1), etykiety.sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(a, b)
    assert set(a["fold"]) == set(range(config.LICZBA_FOLDOW))
    assert set(a["seed"]) == set(config.ZIARNA_UKRYWANIA)
    for seed in config.ZIARNA_UKRYWANIA:
        for fold in range(config.LICZBA_FOLDOW):
            chorzy = etykiety.index[(etykiety == 1) & (przydzial.reindex(etykiety.index) == fold)]
            ukryci = a.loc[(a["seed"] == seed) & (a["fold"] == fold), P]
            assert len(ukryci) == round(config.UDZIAL_UKRYTYCH * len(chorzy)) and set(ukryci) <= set(chorzy)


def test_listy_foldow_roboczych_nie_zaleza_od_foldu_testowego():
    """Zamrożenie list wszystkich foldów od razu daje te same listy robocze (decyzja z 02.12.2026)."""
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    etykiety = etykiety_pacjentow(df)
    wszystkie = zbuduj_listy_ukrytych(przydzial, etykiety)
    testowy = fold_testowy(przydzial)
    robocze = wszystkie[wszystkie["fold"] < testowy].reset_index(drop=True)
    bez_testowego = przydzial[przydzial < testowy]
    pd.testing.assert_frame_equal(robocze, zbuduj_listy_ukrytych(bez_testowego, etykiety.loc[bez_testowego.index]))
    zmienione = etykiety.copy()
    w_testowym = przydzial.reindex(etykiety.index).eq(testowy).to_numpy()
    zmienione[w_testowym] = 1 - zmienione[w_testowym]
    inne = zbuduj_listy_ukrytych(przydzial, zmienione)
    pd.testing.assert_frame_equal(robocze, inne[inne["fold"] < testowy].reset_index(drop=True))


def test_zamrozone_listy_fold_testowy_tylko_z_flaga_i_odrzucenie_zmian():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        df, przydzial, meta = zamroz_testowo(tmp)
        listy = zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(df))
        zapisz_listy(listy, meta, katalog=tmp)
        assert set(wczytaj_ukrytych(katalog=tmp)["fold"]) == set(range(config.LICZBA_FOLDOW - 1))
        pd.testing.assert_frame_equal(wczytaj_ukrytych(test_koncowy=True, katalog=tmp), listy)
        with (tmp / "ukryci_pacjenci.csv").open("a", encoding="utf-8") as f:
            f.write("0,1,0\n")
        odrzuca(lambda: wczytaj_ukrytych(katalog=tmp), RuntimeError, "zmienioną listę ukrytych")


# ---------------------------------------------------------------------------
# Metoda i odtwarzalność
# ---------------------------------------------------------------------------

def test_podzial_to_stratified_group_kfold_z_warstwa_jako_y():
    """Bez losowej kolejności wynik jest dokładnie tym, co zwraca klasa ze sklearn."""
    df = dane_testowe()
    pac, przydzial = podzial_testowy(df, ziarno=None)
    y = df[P].map(pac.set_index(P)["warstwa"]).to_numpy()
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=config.LICZBA_FOLDOW).split(df, y, df[P])):
        assert set(df[P].iloc[te]) == set(przydzial.index[przydzial == i]), f"fold {i}"


def test_podzial_nie_zalezy_od_kolejnosci_wierszy():
    df = dane_testowe()
    _, a = podzial_testowy(df)
    _, b = podzial_testowy(df.sample(frac=1, random_state=3))
    assert a.sort_index().equals(b.sort_index()), "kolejność wierszy zmieniła podział"


def test_sgkf_bez_tasowania_tez_nie_zalezy_od_kolejnosci_wierszy():
    df = dane_testowe()
    d2 = df.sample(frac=1, random_state=3)
    a = _przydzial_sgkf(df, df[E].to_numpy(), config.LICZBA_FOLDOW, None)
    b = _przydzial_sgkf(d2, d2[E].to_numpy(), config.LICZBA_FOLDOW, None)
    assert a.sort_index().equals(b.sort_index())


def test_ziarno_zmienia_podzial_a_to_samo_ziarno_go_powtarza():
    df = dane_testowe()
    pac = tabela_pacjentow(df, min_warstwa=10)
    a = zbuduj_podzial(df, pac, ziarno=42)
    assert a.equals(zbuduj_podzial(df, pac, ziarno=42))
    assert not a.equals(zbuduj_podzial(df, pac, ziarno=7))


def test_stratyfikacja_wielokluczowa_wyrownuje_czynniki_zaklocajace():
    df = dane_testowe(n_pac=4000)
    gorzej, lepiej = [], []
    for s in range(5):   # stała liczba foldów: próg dotyczy danych syntetycznych, nie bieżącego wariantu
        pac1, p1 = podzial_testowy(df, liczba_foldow=5, ziarno=s, warstwy=("etykieta",))
        gorzej.append(rozstepy(diagnostyka(df, pac1, p1)))
        pac3, p3 = podzial_testowy(df, liczba_foldow=5, ziarno=s)
        lepiej.append(rozstepy(diagnostyka(df, pac3, p3)))
    assert max(w["chorzy_w_oknie_pp"] for w in lepiej) < max(w["chorzy_w_oknie_pp"] for w in gorzej)
    assert max(w["udzial_chorych_pacjenci_pp"] for w in lepiej) < 0.5


def test_male_warstwy_sa_scalane():
    pac = tabela_pacjentow(dane_testowe(n_pac=600), min_warstwa=50)
    assert pac["warstwa"].value_counts().min() >= 5, "warstwa mniejsza niż liczba foldów"
    assert pac["warstwa"].str.endswith("_inne").any()


def test_foldy_wewnetrzne_tylko_z_treningu():
    df = dane_testowe()
    _, przydzial = podzial_testowy(df)
    u = uklady(df, przydzial)[0]
    trening = df[P].iloc[u.trening].unique()
    poza = set(df[P].iloc[u.ocena]) | set(przydzial.index[przydzial == fold_testowy(przydzial)])
    walidacja = []
    for tr, wal in foldy_wewnetrzne(df, trening):
        assert not (set(tr) | set(wal)) & poza
        assert not set(tr) & set(wal) and set(tr) | set(wal) == set(trening)
        walidacja.extend(wal)
    assert sorted(walidacja) == sorted(trening), "pacjent treningu pominięty albo powtórzony w walidacji"


# ---------------------------------------------------------------------------
# Zapis i odczyt przydziału
# ---------------------------------------------------------------------------

def test_wczytaj_przydzial_odrzuca_zmieniony_lub_uciety_plik_i_zmienione_dane():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _, przydzial, _ = zamroz_testowo(tmp)
        zapisany, _ = wczytaj_przydzial(tmp)
        assert zapisany.sort_index().equals(przydzial.sort_index())
        plik, plik_meta = tmp / "pacjent_fold.csv", tmp / "podzial_meta.json"
        oryginal, meta_oryginal = plik.read_bytes(), plik_meta.read_text(encoding="utf-8")

        with plik.open("a", encoding="utf-8") as f:
            f.write("999999,0,0,0_inne\n")
        odrzuca(lambda: wczytaj_przydzial(tmp), RuntimeError, "zmieniony plik przydziału")

        for opis, zmiana in [("ucięty plik przydziału", lambda t: t.iloc[:-1]),
                             ("zmienioną etykietę", lambda t: t.assign(label=1 - t["label"]))]:
            zmiana(pd.read_csv(io.BytesIO(oryginal))).to_csv(plik, index=False)
            meta = json.loads(meta_oryginal)
            meta["odcisk_przydzialu_sha256"] = odcisk_pliku(plik)    # nawet z przeliczonym odciskiem
            plik_meta.write_text(json.dumps(meta), encoding="utf-8")
            odrzuca(lambda: wczytaj_przydzial(tmp), RuntimeError, f"{opis} z przeliczonym odciskiem")

        plik.write_bytes(oryginal)
        meta = json.loads(meta_oryginal)
        meta["odcisk_danych_sha256"] = "0" * 16
        plik_meta.write_text(json.dumps(meta), encoding="utf-8")
        odrzuca(lambda: wczytaj_przydzial(tmp), RuntimeError, "podział z innym odciskiem danych")


# ---------------------------------------------------------------------------
# Zamrożone pliki na prawdziwych danych
# ---------------------------------------------------------------------------

def zamrozone() -> bool:
    if (config.WYNIKI / "podzial_meta.json").exists() and config.REKORDY.exists():
        return True
    print("    [pominięty] brak 2-foldy/results/ albo data/interim/rekordy.csv: uruchom python 2-foldy/uruchom.py")
    return False


def test_zamrozony_podzial_zgodny_z_danymi_i_odtwarzalny():
    if not zamrozone():
        return
    zapisany, meta = wczytaj_przydzial()     # wyjątek, jeśli dane albo plik zmieniły się od zamrożenia
    df = wczytaj_rekordy()
    assert zapisany.sort_index().equals(zbuduj_podzial(df, tabela_pacjentow(df)).sort_index()), \
        "przydział przeliczony w tym środowisku różni się od zamrożonego"
    assert meta["rozstepy_miedzy_foldami"]["udzial_chorych_pacjenci_pp"] < 0.1
    assert meta["rozstepy_miedzy_foldami"]["chorzy_w_oknie_pp"] < 1.5


def test_zamrozone_listy_ukrytych_odtwarzalne():
    if not zamrozone():
        return
    przydzial, _ = wczytaj_przydzial()
    pd.testing.assert_frame_equal(wczytaj_ukrytych(test_koncowy=True),
                                  zbuduj_listy_ukrytych(przydzial, etykiety_pacjentow(wczytaj_rekordy())))
    assert fold_testowy(przydzial) not in set(wczytaj_ukrytych()["fold"])


def test_nazwy_badan_obejmuja_tych_samych_pacjentow():
    """nazwy_badan.csv (#41) ma te same rekordy co rekordy.csv, więc przydział obejmuje tych samych pacjentów."""
    if not config.NAZWY_BADAN.exists():
        print("    [pominięty] brak data/interim/nazwy_badan.csv (dojdzie z #41)")
        return
    if not zamrozone():
        return
    przydzial, _ = wczytaj_przydzial()
    nazwy = pd.read_csv(config.NAZWY_BADAN, usecols=[P, R])
    assert set(nazwy[P]) == set(przydzial.index)
    assert set(nazwy[R]) == set(pd.read_csv(config.REKORDY, usecols=[R])[R])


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
