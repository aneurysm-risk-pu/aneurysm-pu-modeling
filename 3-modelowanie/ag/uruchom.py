from __future__ import annotations

import argparse
import sys
from pathlib import Path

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


if __name__ == "__main__":
    main()