"""Regresja dla doboru tygodnia i porównania identycznych zestawów skrótów."""

import unittest
import pandas as pd

from uruchom import OD, DO, zestawy, wizyta


class TestCech(unittest.TestCase):
    def setUp(self):
        self.rekordy = pd.DataFrame({
            "patient_id": [1, 1, 2, 1, 3], "custom_id": range(5), "label": [1, 1, 0, 1, 0],
            "examination_date": pd.to_datetime(["2020-03-01", "2018-01-01", DO, OD, "2022-01-02"]),
            "patient_age": [51, 49, 37, 50, 26], "patient_sex": [1, 1, 0, 1, 0],
            "HGB": [100, 200, 3, 5, 1], "CRP": [8, 5, 1, None, 2]})

    def test_pierwszy_tydzien_w_granicach(self):
        z = wizyta.zestawy(self.rekordy, OD, DO)
        self.assertEqual(list(z["profil"].index), [1, 2])
        self.assertEqual(z["profil"].at[1, "HGB"], 5)
        self.assertTrue(pd.isna(z["profil"].at[1, "CRP"]))
        self.assertEqual(z["skróty"].at[1, "zmierzono CRP"], 0)
        self.assertEqual(z["skróty"].at[1, "dzien"], 0)

    def test_fold_testowy_zatrzymuje_analize(self):
        pac = pd.DataFrame({"fold": [0, 3, 1]}, index=pd.Index([1, 2, 3], name="patient_id"))
        wizyta.sprawdz_robocze(self.rekordy, pac, fold_test=4)
        with self.assertRaises(PermissionError):
            wizyta.sprawdz_robocze(self.rekordy, pac.assign(fold=[0, 4, 1]), fold_test=4)
        with self.assertRaises(PermissionError):
            wizyta.sprawdz_robocze(self.rekordy, pac.drop(index=3), fold_test=4)

    def test_dodanie_wartosci_zachowuje_kontrole(self):
        historia = zestawy(self.rekordy)
        tydzien = wizyta.zestawy(self.rekordy, OD, DO)
        for kontrola, razem in [(historia["wszystkie skróty"], historia["skróty i wartości badań"]),
                                (tydzien["skróty"], tydzien["razem"])]:
            pd.testing.assert_frame_equal(razem.drop(columns=["CRP", "HGB"]), kontrola)
            self.assertTrue(set(razem.columns).isdisjoint({"label", "patient_id", "custom_id"}))


if __name__ == "__main__":
    unittest.main()
