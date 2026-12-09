"""
Etap 3: modelowanie na zamrożonych wynikach etapów 1 i 2.

Pierwsza część to ocena, czyli wszystko, co trzeba ustalić przed pierwszym modelem (#29, #31, #33):
  - etykiety PU i pula oceny w każdym układzie i ziarnie (dane.py),
  - miara RecallHidden@q, oceny bez skrótów i łączenie foldów w wynik ziarna (ocena.py),
  - modele kontrolne, czyli poprzeczka do pobicia (kontrole.py),
  - jeden przebieg dla dowolnej listy modeli (przebieg.py).

    python 3-modelowanie/uruchom.py       # z katalogu głównego repo

Etap czyta dane wyłącznie przez pakiet etap2 (2-foldy/etap2), więc nie liczy własnych foldów, list ukrytych
ani profilu pacjenta. Szczegóły: 3-modelowanie/README.md i docs/3-modelowanie.md.
"""

import sys
from pathlib import Path

_ETAP2 = Path(__file__).resolve().parents[2] / "2-foldy"
if str(_ETAP2) not in sys.path:
    sys.path.insert(0, str(_ETAP2))
