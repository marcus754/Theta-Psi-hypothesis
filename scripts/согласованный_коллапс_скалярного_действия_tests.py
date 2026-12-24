"""Проверки согласованного начального слоя и его наблюдаемых."""

import unittest

from согласованный_коллапс_скалярного_действия import (
    charge_quantiles,
    consistent_initial_state,
    evolve_consistent,
    oriented_charge,
)
from сферическая_эволюция_скалярного_действия import RadialAction


class ConsistentCollapseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RadialAction(cells=128, outer=24)
        cls.state, cls.data = consistent_initial_state(
            cls.model, amplitude=0.04,
        )

    def test_initial_field_is_positive_and_has_exterior_tail(self):
        self.assertGreater(self.data["central_q"], 0)
        self.assertLess(self.data["maximum_q"], 1)
        self.assertGreater(self.data["exterior_strength"], 0)
        self.assertLess(abs(self.data["robin_residual"]), 1e-9)

    def test_charge_quantiles_are_ordered_and_have_positive_rate(self):
        rows = charge_quantiles(self.model, self.state)
        radii = [row["radius"] for row in rows.values()]
        self.assertEqual(radii, sorted(radii))
        for row in rows.values():
            self.assertGreater(row["rate"], 0)

    def test_initial_charge_has_one_orientation(self):
        _, opposite_fraction = oriented_charge(self.model, self.state)
        self.assertLess(opposite_fraction, 1e-14)

    def test_short_evolution_conserves_energy_and_charge(self):
        result = evolve_consistent(
            cells=96, outer=24, end=0.2, amplitude=0.04,
            samples=3, rtol=2e-7,
        )
        self.assertLess(result["energy_error"], 1e-8)
        self.assertLess(result["charge_error"], 1e-8)

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            consistent_initial_state(self.model, amplitude=0)


if __name__ == "__main__":
    unittest.main()
