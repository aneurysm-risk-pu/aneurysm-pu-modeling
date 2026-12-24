from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

KATALOG_MODELU = Path(__file__).resolve().parent
KATALOG_ETAPU = KATALOG_MODELU.parent
REPO_ROOT = KATALOG_ETAPU.parent

sys.path.insert(0, str(REPO_ROOT / "2-foldy"))
sys.path.insert(0, str(KATALOG_ETAPU))
sys.path.insert(0, str(KATALOG_MODELU))

import etap2
from kontrole.cechy import zestawy_cech  # noqa: E402
from model import buduj_autogluon  # noqa: E402
from ocena import config # noqa: E402
from ocena.przebieg import PROFIL, Model, przebieg, wyniki_ziaren, zapisz # noqa: E402
from ocena.sprawdzian import porownanie, sprawdzian, wczytaj_kontrole # noqa: E402



def main() -> None:
    parser = argparse.ArgumentParser(description="Etap 3: AutoGluon na profilu pacjenta (#65)")
    parser.add_argument("--presets", default="medium_quality", help="Preset AutoGluon (np. medium_quality, good_quality)")
    parser.add_argument("--time-limit", type=int, default=120, help="Limit czasu na jeden trening (w sekundach)")
    parser.add_argument("--eval-metric", default="roc_auc", help="Metryka optymalizacji AutoGluona")
    parser.add_argument("--num-bag-folds", type=int, default=5, help="Liczba foldów baggingu wewnątrz treningu (0 = wyłączony)")
    parser.add_argument("--szybki", action="store_true", help="Tryb szybki: 1 ziarno, 30s na trening (do testu potoku)")
    args = parser.parse_args()

    time_limit = 30 if args.szybki else args.time_limit
    presets = "medium_quality" if args.szybki else args.presets

    # Wykluczenie ciężkich modeli opcjonalnych przy szybkim teście
    extra_kwargs = {}
    if args.szybki:
        extra_kwargs["excluded_model_types"] = ["NN_TORCH", "FASTAI", "CAT"]

    budowa = buduj_autogluon(
        presets=presets,
        eval_metric=args.eval_metric,
        time_limit=time_limit,
        num_bag_folds=args.num_bag_folds,
        extra_fit_kwargs=extra_kwargs,
    )

    modele = [
        Model("autogluon: wynik główny", PROFIL, budowa),
        Model("kontrola: wszystkie skróty (AutoGluon)", "wszystkie skróty", budowa),
    ]

    miary, predykcje, opis = przebieg(
        modele,
        zestawy=zestawy_cech,
        postep=print,
    )

    zapisz(miary, predykcje, opis, *config.katalogi(KATALOG_MODELU), "ag")
    print(f"Zapisano wyniki do: {KATALOG_MODELU / 'results'}")

    # wypisz sprawdzian (werdykt względem najsilniejszej kontroli i własnej kontroli)
    z = wyniki_ziaren(miary)
    k = "kontrola: wszystkie skróty (AutoGluon)"
    wlasne = (z[z["model"] == k], predykcje[predykcje["model"] == k])
    print("\n--- Sprawdzian (vs najsilniejsza kontrola w oknie dat) ---")
    print(sprawdzian(predykcje, "autogluon: wynik główny", kontrole_przebiegu=wlasne))
    print("\n--- Sprawdzian (vs ta sama metoda: AutoGluon na skrótach) ---")
    print(sprawdzian(predykcje, "autogluon: wynik główny", kontrola=k, kontrole_przebiegu=wlasne))

    results_dir = KATALOG_MODELU / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # wypisz i zapisz sprawdzian.csv
    z = wyniki_ziaren(miary)
    model_glowny = "autogluon: wynik główny"
    k = "kontrola: wszystkie skróty (AutoGluon)"
    z_modelu = z[z["model"] == model_glowny]
    z_kontroli = z[z["model"] == k]
    wlasne = (z_kontroli, predykcje[predykcje["model"] == k])

    s_hgb = sprawdzian(predykcje, model_glowny, kontrole_przebiegu=wlasne)
    s_ag = sprawdzian(predykcje, model_glowny, kontrola=k, kontrole_przebiegu=wlasne)

    print("\n--- Sprawdzian (vs najsilniejsza kontrola w oknie dat) ---")
    print(s_hgb)
    print("\n--- Sprawdzian (vs ta sama metoda: AutoGluon na skrótach) ---")
    print(s_ag)

    pd.DataFrame([s_hgb, s_ag]).to_csv(results_dir / "sprawdzian.csv", index=False)

    # zapisz porownanie.csv (używając dokładnej sygnatury porownanie(z_modelu, model, z_kontroli, metoda))
    df_porownanie = porownanie(z_modelu, model_glowny, z_kontroli, metoda="AutoGluon")
    df_porownanie.to_csv(results_dir / "porownanie.csv", index=False)

    # zapisz waznosc_cech.csv (jednorazowy trening na roboczy_0 z Twoim adapterem)
    trening, ocena = etap2.wczytaj_uklad("roboczy_0")
    df_tr = etap2.profil(trening)
    df_val = etap2.profil(ocena)
    cechy = [c for c in df_tr.columns if c not in {etap2.KOL_PACJENT, etap2.KOL_ETYKIETA}]

    ids_tr = df_tr[etap2.KOL_PACJENT] if etap2.KOL_PACJENT in df_tr.columns else df_tr.index
    ids_val = df_val[etap2.KOL_PACJENT] if etap2.KOL_PACJENT in df_val.columns else df_val.index
    y_tr = trening.groupby(etap2.KOL_PACJENT)[etap2.KOL_ETYKIETA].max().loc[ids_tr].values
    y_val = ocena.groupby(etap2.KOL_PACJENT)[etap2.KOL_ETYKIETA].max().loc[ids_val].values

    fi_adapter = budowa(ziarno=42)
    fi_adapter.fit(df_tr[cechy], y_tr)
    fi = fi_adapter.feature_importance(df_val[cechy], y_val)
    fi.to_csv(results_dir / "waznosc_cech.csv")
    fi_adapter.cleanup()

    print(f"Zapisano sprawdzian.csv, porownanie.csv oraz waznosc_cech.csv do: {results_dir}")


if __name__ == "__main__":
    main()