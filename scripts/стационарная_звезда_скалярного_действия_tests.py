"""Проверки стационарной ветви текущего скалярного действия."""

import unittest

from стационарная_звезда_скалярного_действия import solve_sequence


class StationaryScalarStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = solve_sequence([0.05, 0.1, 0.15, 0.2])

    def test_states_are_localized_and_without_nodes(self):
        for state in self.states:
            self.assertEqual(state["nodes"], 0)
            self.assertGreater(state["frequency"], 0)
            self.assertLess(state["frequency"], 1)
            self.assertGreater(state["exterior_strength"], 0)

    def test_prescribed_central_slowing_is_reproduced(self):
        for state in self.states:
            expected = (1-state["central_q"])/(1+state["central_q"])
            self.assertAlmostEqual(state["central_s"], expected, places=11)

    def test_stronger_state_has_more_energy_and_charge(self):
        self.assertGreater(self.states[-1]["energy"], self.states[0]["energy"])
        self.assertGreater(self.states[-1]["charge"], self.states[0]["charge"])

    def test_invalid_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_sequence([0.2, 0.1])

    def test_invalid_grid_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_sequence([0.1], outer=1)
        with self.assertRaises(ValueError):
            solve_sequence([0.1], points=99)

    def test_clustered_grid_reaches_strong_branch(self):
        states = solve_sequence([0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99])
        strong = states[-1]
        self.assertLess(strong["central_s"], 0.006)
        self.assertEqual(strong["nodes"], 0)
        self.assertGreater(strong["energy"], 0)


if __name__ == "__main__":
    unittest.main()
