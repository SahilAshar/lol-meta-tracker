"""Draft order and series grouping. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch  # noqa: E402

from draft_dataset import (  # noqa: E402
    detect_fearless, draft_sequence, first_pick_sides, series_ids,
)
from draft_transformer import slot_is_blue  # noqa: E402


def team_rows(games):
    """games: (gameid, date, game number, first-pick side)"""
    return pd.DataFrame([
        {"gameid": g, "date": pd.Timestamp(d), "game": n, "league": "LPL",
         "teamname": team, "side": side, "firstPick": float(side == first)}
        for g, d, n, first in games for team, side in (("A", "Blue"), ("B", "Red"))
    ])


class DraftOrder(unittest.TestCase):
    def test_red_first_mirrors_blue_first(self):
        blue, red = draft_sequence("Blue"), draft_sequence("Red")
        self.assertEqual([s for _, d, s, _ in red if d == "pick"],
                         ["Red", "Blue", "Blue", "Red", "Red", "Blue",
                          "Blue", "Red", "Red", "Blue"])
        for b, r in zip(blue, red):
            self.assertEqual((b[0], b[1], b[3]), (r[0], r[1], r[3]))
            self.assertNotEqual(b[2], r[2])

    def test_each_side_takes_each_turn_once(self):
        for first in ("Blue", "Red"):
            turns = {(d, s, n) for _, d, s, n in draft_sequence(first)}
            self.assertEqual(len(turns), 20)

    def test_first_pick_read_from_flag(self):
        t = team_rows([("g1", "2026-05-01", 1, "Red"), ("g2", "2026-05-01", 2, "Blue")])
        self.assertEqual(first_pick_sides(t), {"g1": "Red", "g2": "Blue"})

    def test_missing_or_double_flag_fails_loudly(self):
        t = team_rows([("g1", "2026-05-01", 1, "Red")])
        for bad in (0.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                first_pick_sides(t.assign(firstPick=bad))

    def test_model_sees_the_side_that_acts(self):
        got = slot_is_blue(torch.tensor([1, 0]))
        for row, first in zip(got.tolist(), ("Blue", "Red")):
            self.assertEqual(row, [int(s == "Blue") for _, _, s, _ in draft_sequence(first)])


class SeriesGrouping(unittest.TestCase):
    def test_two_matches_on_one_day_are_two_series(self):
        s = series_ids(team_rows([("g1", "2025-03-26 08:00", 1, "Blue"),
                                  ("g2", "2025-03-26 12:00", 1, "Blue")]))
        self.assertNotEqual(s["g1"], s["g2"])

    def test_series_crossing_midnight_stays_together(self):
        s = series_ids(team_rows([("g1", "2026-02-01 23:10", 1, "Red"),
                                  ("g2", "2026-02-02 00:05", 2, "Blue")]))
        self.assertEqual(s["g1"], s["g2"])

    def test_later_match_with_missing_game_one_is_new(self):
        s = series_ids(team_rows([("g1", "2026-02-01", 1, "Red"),
                                  ("g2", "2026-02-20", 2, "Blue")]))
        self.assertNotEqual(s["g1"], s["g2"])

    def test_repeat_across_same_day_matches_is_not_a_fearless_break(self):
        t = team_rows([("g1", "2025-03-26 08:00", 1, "Blue"),
                       ("g2", "2025-03-26 12:00", 1, "Blue")])
        p = t.assign(champion="Ahri", day=t.date.dt.normalize())
        self.assertEqual(detect_fearless(p, series_ids(t)), {("LPL", 2025)})


if __name__ == "__main__":
    unittest.main()
