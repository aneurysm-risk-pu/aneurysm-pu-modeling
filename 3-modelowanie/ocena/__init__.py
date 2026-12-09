"""
Wspólna ocena modeli etapu 3: każdy model (kontrolny czy właściwy) jest oceniany tu w ten sam sposób.

  dane.py      etykiety PU w treningu i pula oceny (#29)
  miary.py     RecallHidden@q, oceny bez skrótów, łączenie foldów w wynik ziarna (#29, #33)
  przebieg.py  Model(nazwa, cechy, budowa) i przebieg listy modeli po układach roboczych × listach ukrytych
  config.py    zasady oceny i ścieżki wyjścia

Pakiet czyta dane wyłącznie przez etap2 (2-foldy/etap2) i nie zna żadnego konkretnego modelu. Modele
(kontrole w 3-modelowanie/kontrole/, później modele właściwe) przekazują się do przebieg() jako lista.
"""

import sys
from pathlib import Path

_ETAP2 = Path(__file__).resolve().parents[2] / "2-foldy"
if str(_ETAP2) not in sys.path:
    sys.path.insert(0, str(_ETAP2))
