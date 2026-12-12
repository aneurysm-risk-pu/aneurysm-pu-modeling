"""
Testy sprawdzianu (decyzje 7 i 8 w #56): wybór najsilniejszej kontroli, bootstrap w oknie dat i werdykt,
na małych danych syntetycznych oraz na zapisanych kontrolach (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 3-modelowanie/ocena/tests/test_sprawdzian.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ocena  # noqa: E402,F401  (dodaje 2-foldy do ścieżki)
import etap2  # noqa: E402
from etap2.config import KOL_PACJENT  # noqa: E402
from ocena.dane import pacjenci_robocze  # noqa: E402
from ocena.przebieg import LOSOWY  # noqa: E402
from ocena.sprawdzian import (bootstrap_okna, najsilniejsza, przedzial, sprawdzian,  # noqa: E402
                              wczytaj_kontrole, werdykt)


def _dane():
    """2 foldy; w każdym 40 KOR w oknie, 20 KOR poza oknem i 10 chorych w oknie; 2 ziarna, 5 ukrytych
    na fold. Modele: „idealny” daje 1 ukrytym, „kopia” to samo, „losowy” losowo, a „poza oknem” daje
    najwyższy wynik KOR spoza okna (w oknie działa jak idealny)."""
    rng = np.random.default_rng(0)
    pac, ukryci, pred = [], [], []
    pid = 0
    for fold in (0, 1):
        ids = {"kor_okno": list(range(pid, pid + 40)), "kor_poza": list(range(pid + 40, pid + 60)),
               "chorzy": list(range(pid + 60, pid + 70))}
        pid += 70
        for i in ids["kor_okno"]:
            pac.append((i, fold, 1, 0))
        for i in ids["kor_poza"]:
            pac.append((i, fold, 0, 0))
        for i in ids["chorzy"]:
            pac.append((i, fold, 1, 1))
        for z in (0, 1):
            ukr = ids["chorzy"][5 * z:5 * z + 5]
            ukryci += [(z, fold, i) for i in ukr]
            pula = ids["kor_okno"] + ids["kor_poza"] + ukr
            for i in pula:
                h = i in ukr
                pred += [("idealny", z, f"roboczy_{fold}", i, float(h)),
                         ("kopia", z, f"roboczy_{fold}", i, float(h)),
                         ("losowy", z, f"roboczy_{fold}", i, rng.random()),
                         ("poza oknem", z, f"roboczy_{fold}", i, 2.0 if i in ids["kor_poza"] else float(h))]
    pac = pd.DataFrame(pac, columns=[KOL_PACJENT, "fold", "w_oknie", "label"]).set_index(KOL_PACJENT)
    ukryci = pd.DataFrame(ukryci, columns=["seed", "fold", KOL_PACJENT])
    pred = pd.DataFrame(pred, columns=["model", "ziarno", "uklad", KOL_PACJENT, "wynik"])
    return pred, pac, ukryci


def test_wynik_okna_bez_losowania():
    pred, pac, ukryci = _dane()
    # Pula w oknie: 40 KOR + 5 ukrytych na układ, górne 20% = 9 miejsc, więc idealny łapie wszystkich.
    punkt, _ = bootstrap_okna(pred, ["idealny", "poza oknem"], pac, ukryci, liczba=0, q=0.2)
    assert np.allclose(punkt, 1.0), "w oknie liczą się tylko pacjenci z oknem dat (KOR spoza okna odpada)"
    # Górne 5% = 3 miejsca na 5 ukrytych w układzie.
    punkt, _ = bootstrap_okna(pred, ["idealny"], pac, ukryci, liczba=0)
    assert np.allclose(punkt, 0.6)


def test_te_same_modele_daja_zerowa_roznice():
    pred, pac, ukryci = _dane()
    _, proby = bootstrap_okna(pred, ["idealny", "kopia"], pac, ukryci, liczba=50)
    d = proby[:, 0] - proby[:, 1]
    assert np.allclose(d, 0) and werdykt(*przedzial(d)) == "nierozstrzygnięte"


def test_lepszy_model_pobija():
    pred, pac, ukryci = _dane()
    _, proby = bootstrap_okna(pred, ["idealny", "losowy"], pac, ukryci, liczba=200)
    assert werdykt(*przedzial(proby[:, 0] - proby[:, 1])) == "pobija"
    assert werdykt(*przedzial(proby[:, 1] - proby[:, 0])) == "nie pobija"


def test_bootstrap_powtarzalny():
    pred, pac, ukryci = _dane()
    a = bootstrap_okna(pred, ["losowy"], pac, ukryci, liczba=30)[1]
    b = bootstrap_okna(pred, ["losowy"], pac, ukryci, liczba=30)[1]
    assert np.array_equal(a, b)


def test_najsilniejsza_kontrola():
    z = pd.DataFrame({"model": [LOSOWY.nazwa, "a", "a", "b", "b"], "ziarno": [0, 0, 1, 0, 1],
                      "R@5% okno dat": [0.9, 0.5, 0.3, 0.45, 0.45], "R@5%": [0.0, 0.1, 0.1, 0.2, 0.2]})
    assert najsilniejsza(z) == "b", "średnia z ziaren: a 0,40, b 0,45; losowy ranking się nie liczy"
    assert najsilniejsza(z, "R@5%") == "b"


def test_zapisane_kontrole():
    """Bez losowania bootstrap daje dokładnie R@5% w oknie dat z wyników ziaren kontroli, a kontrola
    porównana sama ze sobą jest „nierozstrzygnięta”."""
    try:
        z, pred = wczytaj_kontrole()
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] {e}")
        return
    pac = pacjenci_robocze(etap2.wczytaj_rekordy(), etap2.wczytaj_przydzial()[0])
    modele = list(pred["model"].unique())
    punkt, _ = bootstrap_okna(pred, modele, pac, etap2.wczytaj_ukrytych(), liczba=0)
    ref = z.groupby("model")["R@5% okno dat"].mean()
    assert all(abs(punkt[i] - ref[m]) < 1e-9 for i, m in enumerate(modele))
    k = najsilniejsza(z)
    w = sprawdzian(pred, k, liczba=50)
    assert w["kontrola"] == k and w["różnica"] == 0 and w["werdykt"] == "nierozstrzygnięte"


def test_kontrola_z_przebiegu_dolacza_do_zapisanych():
    """Kontrola policzona w przebiegu modelu (np. tą samą metodą) liczy się także przy wyborze najsilniejszej;
    nazwa zapisanej kontroli jest zabroniona. Kontrola testowa daje 1 ukrytym, więc w oknie ma 100%."""
    try:
        z, pred = wczytaj_kontrole()
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] {e}")
        return
    ukryci = etap2.wczytaj_ukrytych()
    ukr = set(zip(ukryci["seed"], ukryci[KOL_PACJENT]))
    nazwa = "kontrola: idealna (test)"
    p = pred[pred["model"] == LOSOWY.nazwa].assign(model=nazwa)
    p["wynik"] = [float((s, i) in ukr) for s, i in zip(p["ziarno"], p[KOL_PACJENT])]
    zp = z[z["model"] == LOSOWY.nazwa].assign(model=nazwa)
    zp["R@5% okno dat"] = 1.0
    k = najsilniejsza(z)
    w = sprawdzian(pred, k, liczba=20, kontrole_przebiegu=(zp, p))
    assert w["kontrola"] == nazwa and w["wynik kontroli"] == 1.0 and w["werdykt"] == "nie pobija"
    assert sprawdzian(pred, k, liczba=20, kontrola=k, kontrole_przebiegu=(zp, p))["różnica"] == 0
    try:
        sprawdzian(pred, k, liczba=1, kontrole_przebiegu=(z[z["model"] == k], pred[pred["model"] == k]))
    except AssertionError:
        return
    raise AssertionError("kontrola przebiegu o nazwie zapisanej kontroli powinna zatrzymać sprawdzian")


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
