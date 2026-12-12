"""
Testy XGBoost na profilu pacjenta: ustawienia i lista modeli, powtarzalność modelu (także przy innej liczbie
wątków i procesów), ważność cech, profil bez imputacji, reguła wyboru po strojeniu oraz strojenie z dziennikiem,
które po przerwie wznawia się z tymi samymi próbami. Na danych syntetycznych; ostatni test sprawdza zapisane
wyniki (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/xgb/tests/test_xgb.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xgb import srodowisko  # noqa: E402

srodowisko.przygotuj()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel  # noqa: E402

from etap2 import config as config2  # noqa: E402
from kontrole import modele as kontrole  # noqa: E402
from ocena import config as config_oceny  # noqa: E402
from ocena.przebieg import PROFIL, Model  # noqa: E402
from regresja.modele import nazwa_profilu  # noqa: E402
from xgb import analiza, config, strojenie  # noqa: E402
from xgb.modele import XGB, Budowa, gotowe_parametry, modele, modele_po_strojeniu, parametry, zestawy_xgb  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1]


def _dane(n=3000, ziarno=0):
    """Cechy: a podnosi szansę etykiety 1, c ją obniża, b i INR to szum."""
    rng = np.random.default_rng(ziarno)
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n), "c": rng.standard_normal(n),
                      "INR": rng.standard_normal(n)})
    logit = -3.5 + 2.0 * X["a"] - 1.0 * X["c"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), index=X.index)
    return X, y


def _dane_strojenia(n=1500, ziarno=1):
    """Mały „układ” do strojenia: pacjenci treningu, 3 foldy wewnętrzne, 2 listy ukrytych (30% chorych)."""
    rng = np.random.default_rng(ziarno)
    ids = pd.Index(np.arange(1000, 1000 + n), name=config2.KOL_PACJENT)
    label = (rng.random(n) < 0.12).astype(int)
    X = pd.DataFrame({"a": rng.standard_normal(n) + 1.5 * label, "b": rng.standard_normal(n),
                      "c": rng.standard_normal(n)}, index=ids)
    pac = pd.DataFrame({"label": label, "w_oknie": rng.random(n) < 0.5, "n_rek": rng.integers(1, 3, n),
                        "grupa_brakow": rng.choice(["x", "y"], n)}, index=ids)
    chorzy = ids[label == 1].to_numpy()
    ukryci = pd.DataFrame([(z, i) for z in (0, 1) for i in np.random.default_rng(z).choice(
        chorzy, int(0.3 * len(chorzy)), replace=False)], columns=["seed", config2.KOL_PACJENT])
    fold = rng.integers(0, 3, n)
    foldy = [(ids[fold != i].to_numpy(), ids[fold == i].to_numpy()) for i in range(3)]
    return strojenie.dane_strojenia(X, foldy, pac, ukryci)


def test_wynik_glowny_jak_kontrole_hgb():
    assert config.XGB["n_estimators"] == kontrole.HGB["max_iter"]
    assert config.XGB["learning_rate"] == kontrole.HGB["learning_rate"]
    assert config.XGB["tree_method"] == "hist" and config.XGB["objective"] == "binary:logistic"
    assert config.KONTROLA_TA_SAMA_METODA == f"kontrola: wszystkie skróty ({config.METODA})"
    assert config.KONTROLA_TA_SAMA_METODA not in [k.nazwa for k in kontrole.KONTROLE]


def test_kazdy_wariant_zmienia_jedno_ustawienie():
    assert len(config.WARIANTY) == len(set(config.WARIANTY)) and config.WYNIK_GLOWNY not in config.WARIANTY
    for nazwa, zmiana in config.WARIANTY.items():
        assert len(zmiana) == 1 and set(zmiana) <= {"xgb", "profil", "cechy"}, nazwa
        (rodzaj, ustawienia), = zmiana.items()
        if rodzaj == "cechy":
            assert ustawienia == config.PROFIL_BEZ_IMPUTACJI
        else:
            assert len(ustawienia) == 1, f"{nazwa}: zmienia więcej niż jedno ustawienie"
        if rodzaj == "xgb":
            assert parametry(ustawienia) != config.XGB, f"{nazwa}: to wynik główny"


def test_lista_modeli_i_warianty_profilu():
    lista, profile = modele()
    nazwy = [m.nazwa for m in lista]
    assert nazwy == [config.WYNIK_GLOWNY] + list(config.WARIANTY) + [config.KONTROLA_TA_SAMA_METODA]
    assert lista[0].cechy == PROFIL and lista[0].budowa.parametry == config.XGB
    assert lista[-1].cechy == config.ZESTAW_KONTROLI and lista[-1].budowa.parametry == config.XGB
    assert profile == {nazwa_profilu({"regula": "pierwszy_rekord"}): {"regula": "pierwszy_rekord"},
                       nazwa_profilu({"zestaw": config.ZESTAW_BEZ_NEUT_NRBC}): {"zestaw": config.ZESTAW_BEZ_NEUT_NRBC}}
    assert dict(zip(nazwy, [m.cechy for m in lista]))["xgboost: bez imputacji (braki natywnie)"] == config.PROFIL_BEZ_IMPUTACJI
    assert {m.nazwa for m in lista if m.budowa.shap} == set(config.SHAP_DLA)
    po = modele_po_strojeniu({"model": {0: {"max_depth": 2}}, "kontrola": {0: {"max_depth": 3}}})
    assert [m.nazwa for m in po] == [config.WYNIK_GLOWNY, config.KONTROLA_TA_SAMA_METODA, config.PO_STROJENIU,
                                     config.KONTROLA_PO_STROJENIU]


def test_model_powtarzalny_i_niezalezny_od_watkow():
    X, y = _dane()
    p = parametry({"subsample": 0.7, "colsample_bytree": 0.7})
    a = XGB(p, ziarno=5, watki=1).fit(X, y).predict_proba(X)
    b = XGB(p, ziarno=5, watki=4).fit(X, y).predict_proba(X)
    c = XGB(p, ziarno=6, watki=1).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b), "inna liczba wątków zmienia wynik"
    assert not np.array_equal(a, c), "ziarno nic nie zmienia przy subsample < 1"
    d = XGB(config.XGB, ziarno=5).fit(X, y).predict_proba(X)
    e = XGB(config.XGB, ziarno=6).fit(X, y).predict_proba(X)
    assert np.array_equal(d, e), "wynik główny (subsample = 1) nie powinien zależeć od ziarna"


def test_prawdopodobienstwo_z_marginesu_i_shap():
    X, y = _dane()
    m = XGB(config.XGB, watki=2, shap=True).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1) and ((p > 0) & (p < 1)).all()
    margines = m.margines(X)
    assert (np.argsort(p[:, 1], kind="stable") == np.argsort(margines, kind="stable")).all()
    assert np.allclose(p[:, 1], m.model_.predict_proba(X)[:, 1], atol=1e-6)
    assert m.shap_.idxmax() == "a" and m.zysk_.idxmax() == "a" and abs(m.zysk_.sum() - 1) < 1e-9


def test_balanced_i_ustawienia_po_strojeniu():
    y = np.array([0] * 90 + [1] * 10)
    assert gotowe_parametry({"scale_pos_weight": "balanced"}, y)["scale_pos_weight"] == 9.0
    assert gotowe_parametry(config.XGB, y) == config.XGB
    b = Budowa(parametry_ukladow={0: {"max_depth": 2}, 1: {"max_depth": 3}})
    assert b([0, 4, 1]).parametry["max_depth"] == 3 and b([0, 4, 0]).parametry["max_depth"] == 2
    assert b([0, 4, 1]).parametry["n_estimators"] == config.XGB["n_estimators"]
    assert Budowa()([0, 1, 2]).ziarno != Budowa()([0, 2, 2]).ziarno


def test_waznosc_cech():
    X, y = _dane()
    m = Model("x", PROFIL, Budowa(shap=True))
    for z in range(3):
        m.budowa([0, z, 0]).fit(X, y).predict_proba(X)
    k = Model("k", "wszystkie skróty", Budowa())
    k.budowa([0, 0, 0]).fit(X, y)
    w = analiza.waznosc_cech([m, k]).set_index(["model", "cecha"])
    assert w.loc[("x", "a"), "ranga zysku"] == 1 and w.loc[("x", "a"), "ranga SHAP"] == 1
    assert w.loc[("x", "a"), "dopasowań"] == 3 and abs(w.xs("x")["udział zysku"].sum() - 1) < 1e-9
    assert w.loc[("x", "INR"), "skrót okresu badań"] != "" and w.loc[("x", "b"), "skrót okresu badań"] == ""
    assert np.isnan(w.loc[("k", "a"), "|SHAP| średnio"])


def test_zestawy_xgb_profil_bez_imputacji():
    rekordy = pd.DataFrame({
        config2.KOL_PACJENT: [2, 2, 2, 1], config2.KOL_REKORD: ["r1", "r2", "r3", "r4"],
        config2.KOL_DATA: pd.to_datetime(["2020-01-06", "2020-02-03", "2020-03-02", "2021-05-03"]),
        config2.KOL_ETYKIETA: [0, 0, 0, 1], "patient_age": [50, 50, 51, 70], "patient_sex": [1, 1, 1, 0],
        "HGB": [10.0, np.nan, 14.0, np.nan], "PLT": [np.nan, 200.0, np.nan, 300.0]})
    z = zestawy_xgb(rekordy)
    p = z[config.PROFIL_BEZ_IMPUTACJI]
    assert list(p.index) == [1, 2] and list(p.columns) == ["patient_age", "patient_sex", "HGB", "PLT"]
    assert np.isnan(p.loc[1, "HGB"]) and p.loc[2, "HGB"] == 12.0 and p.loc[2, "PLT"] == 200.0
    assert config.ZESTAW_KONTROLI in z and z[config.ZESTAW_KONTROLI].index.equals(p.index)


def test_regula_jednego_odchylenia():
    t = pd.DataFrame({"numer": [0, 1, 2, 3], "cel": [0.50, 0.60, 0.57, 0.57], "R@5% sd": [0.02, 0.04, 0.01, 0.01],
                      "n_estimators": [300, 900, 200, 100], "max_depth": [6, 8, 3, 4],
                      **{k: [1.0] * 4 for k in config.PRZESTRZEN if k not in ("n_estimators", "max_depth")}})
    w = strojenie.wybierz(t)
    # próg 0,60 − 0,04 = 0,56: kandydaci 1, 2, 3; liście 900·256, 200·8 = 1600, 100·16 = 1600 → remis, wcześniejsza (2)
    assert w["najlepsza próba"] == 1 and abs(w["próg"] - 0.56) < 1e-12 and w["kandydatów"] == 3
    assert w["numer"] == 2 and w["parametry"]["n_estimators"] == 200 and isinstance(w["parametry"]["max_depth"], int)


def test_strojenie_wznawia_sie_z_tymi_samymi_probami():
    dane = _dane_strojenia()
    glowa = strojenie.naglowek("model", "test", {"odcisk": "x"})
    with tempfile.TemporaryDirectory() as tmp:
        caly, przerwany = Path(tmp) / "caly.jsonl", Path(tmp) / "przerwany.jsonl"
        a = strojenie.badanie("model", "test", 0, dane, caly, glowa, proby=5, startowe=3)
        linie = caly.read_text(encoding="utf-8").splitlines()
        przerwany.write_text("\n".join(linie[:3]) + "\n" + linie[3][:25], encoding="utf-8")   # urwany zapis próby 2
        b = strojenie.badanie("model", "test", 0, dane, przerwany, glowa, proby=5, startowe=3)
        assert [(h["parametry"], h["cel"]) for h in a] == [(h["parametry"], h["cel"]) for h in b]
        assert a[0]["parametry"] == strojenie.domyslne(), "próba 0 to ustawienia wyniku głównego"
        assert len({json.dumps(h["parametry"], sort_keys=True) for h in a}) == 5
        assert a[0]["cel"] > 0.2, "cecha a niesie sygnał, więc model powinien być wyraźnie lepszy od losowego (0,05)"
        try:
            strojenie.badanie("model", "test", 0, dane, caly, strojenie.naglowek("model", "inny", {}), proby=5)
        except RuntimeError:
            pass
        else:
            raise AssertionError("dziennik z innym nagłówkiem powinien zatrzymać strojenie")


def test_rownolegle_daje_to_samo_co_po_kolei():
    dane = _dane_strojenia()
    p = parametry({"subsample": 0.8, "n_estimators": 100})
    a = strojenie.ocen(p, dane, 0)
    with Parallel(n_jobs=2, backend="loky") as rownolegle:
        b = strojenie.ocen(p, dane, 0, rownolegle)
    assert a.equals(b)
    assert strojenie.ziarno_samplera(0, "model", 1) not in {strojenie.ziarno_samplera(1, "model", 1),
                                                           strojenie.ziarno_samplera(0, "kontrola", 1),
                                                           strojenie.ziarno_samplera(0, "model", 2)}


def test_zapisane_wyniki_bez_identyfikatorow_i_z_ustawieniami_z_config():
    wyniki, _ = config_oceny.katalogi(FOLDER)
    if not (wyniki / "opis.json").exists():
        print("    [pominięty] brak wyników XGBoost: uruchom python 3-modelowanie/xgb/uruchom.py")
        return
    for plik in list(wyniki.glob("*.csv")) + list(wyniki.glob("po_strojeniu/*.csv")):
        assert config2.KOL_PACJENT not in pd.read_csv(plik, nrows=1).columns, f"{plik.name}: identyfikator pacjenta"
    assert not list(wyniki.rglob("*.parquet")), "predykcje dla pacjentów mają być poza results/"
    opis = json.loads((wyniki / "opis.json").read_text(encoding="utf-8"))
    u = opis["ustawienia_modeli"]
    assert u["xgb"] == config.XGB and u["warianty"] == config.WARIANTY and u["data_zapisu"] == config.DATA_ZAPISU
    s = pd.read_csv(wyniki / "sprawdzian.csv")
    assert set(s["werdykt"]) <= {"pobija", "nie pobija", "nierozstrzygnięte"}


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
