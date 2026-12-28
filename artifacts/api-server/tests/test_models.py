"""Real football-data.co.uk CSVs (2022/23 and 2023/24), no synthetic matches."""
import csv
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src" / "football"))
import models as M  # noqa: E402

COLUMNS = {
    "FTHG": "homeGoals", "FTAG": "awayGoals", "HTHG": "halfHomeGoals", "HTAG": "halfAwayGoals",
    "HS": "homeShots", "AS": "awayShots", "HST": "homeShotsOnTarget", "AST": "awayShotsOnTarget",
    "HC": "homeCorners", "AC": "awayCorners", "HY": "homeYellowCards", "AY": "awayYellowCards",
    "HR": "homeRedCards", "AR": "awayRedCards",
}


def load():
    records = []
    for season in ["2223", "2324"]:
        with open(HERE / "fixtures" / f"E0_{season}.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not row["HomeTeam"]:
                    continue
                day, month, year = row["Date"].split("/")
                record = {new: float(row[old]) for old, new in COLUMNS.items()}
                record.update(id=len(records) + 1, season=season, date=f"{year}-{month}-{day}", homeTeam=row["HomeTeam"], awayTeam=row["AwayTeam"])
                records.append(record)
    return records


RECORDS = load()
FRAME = M.prepare(RECORDS)


class SumsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = M.analyze({"matches": RECORDS, "homeTeam": "Arsenal", "awayTeam": "Chelsea"})
        cls.p = {(m["market"], m["selection"]): m["probability"] for m in cls.report["markets"]}

    def test_three_way_markets_sum_to_one(self):
        for market in ["1X2", "1X2 segundo modelo (logística)", "Resultado al descanso"]:
            self.assertAlmostEqual(sum(v for (m, _), v in self.p.items() if m == market), 1, places=9)

    def test_complements_sum_to_one(self):
        pairs = 0
        for (market, selection), value in self.p.items():
            if selection.startswith("Más"):
                self.assertAlmostEqual(value + self.p[(market, "Menos" + selection[3:])], 1, places=9)
                pairs += 1
        self.assertGreater(pairs, 20)
        self.assertAlmostEqual(self.p[("Ambos marcan", "Sí")] + self.p[("Ambos marcan", "No")], 1, places=9)
        self.assertAlmostEqual(sum(v for (m, _), v in self.p.items() if m == "Doble oportunidad"), 2, places=9)

    def test_distributions_and_ranges(self):
        model = M.Model(FRAME, pd.Timestamp("2024-06-01"))
        out = model.predict("Arsenal", "Chelsea")
        self.assertAlmostEqual(out["matrix"].sum(), 1, places=9)
        for dist in out["dists"].values():
            self.assertAlmostEqual(dist.sum(), 1, places=9)
        for market in self.report["markets"]:
            self.assertTrue(0 <= market["probability"] <= 1)
            if market["rangeLow"] is not None:
                self.assertTrue(0 <= market["rangeLow"] <= market["rangeHigh"] <= 1)

    def test_never_formats_zero_or_hundred(self):
        for value in [0, 1e-9, 0.99999999, 1]:
            self.assertNotIn(M.pct(value), {"0.0 %", "100.0 %"})


class LeakageTest(unittest.TestCase):
    def test_future_results_do_not_change_past_predictions(self):
        cutoff = pd.Timestamp("2024-01-01")
        changed = FRAME.copy()
        future = changed["day"] >= cutoff
        self.assertGreater(future.sum(), 100)
        for column in [c for pair in M.METRICS.values() for c in pair]:
            changed.loc[future, column] = changed.loc[future, column] + 7

        def january(frame):
            out = {}
            for r, train, _, pred in M.walk_forward(frame, ["2324"]):
                if r["day"] >= cutoff + pd.offsets.MonthBegin(1):
                    break
                if r["day"] >= cutoff:
                    self.assertLess(train["day"].max(), cutoff)
                    out[(r["homeTeam"], r["awayTeam"])] = [p for *_, p in pred["markets"]]
            return out

        original, altered = january(FRAME), january(changed)
        self.assertGreater(len(original), 10)
        for match, values in original.items():
            np.testing.assert_array_equal(values, altered[match])

    def test_reference_uses_only_earlier_matches(self):
        early = M.collect(FRAME[FRAME["day"] < "2023-09-01"].reset_index(drop=True), ["2324"])
        full = M.collect(FRAME, ["2324"])
        name = "Total de goles · Más de 2.5"
        for a, b in zip(early[name], full[name]):
            self.assertEqual(a[2], b[2])
            self.assertEqual(a[0], b[0])

    def test_market_odds_are_not_model_inputs(self):
        with_odds = [dict(r, avgCloseHome=1.01, avgCloseDraw=50, avgCloseAway=90, avgCloseOver25=1.1, avgCloseUnder25=9) for r in RECORDS]
        model = lambda records: M.Model(M.prepare(records), pd.Timestamp("2024-06-01")).predict("Arsenal", "Chelsea")["markets"]
        self.assertEqual(model(RECORDS), model(with_odds))


if __name__ == "__main__":
    unittest.main()
