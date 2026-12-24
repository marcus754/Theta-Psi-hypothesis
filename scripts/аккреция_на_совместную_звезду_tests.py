"""Проверки аккреции на стационарную совместную звезду."""

import unittest

from аккреция_на_совместную_звезду import (
    add_ingoing_shell,
    prepare_accretion,
)


class AccretionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.state, cls.data = prepare_accretion(
            star_amplitude=0.08,
            shell_amplitude=0.006,
            cells=160,
            outer=24,
        )

    def test_shell_adds_mass_and_same_oriented_charge(self):
        self.assertGreater(self.data["added_mass"], 0)
        star_charge = self.data["star"]["charge"]
        added_charge = self.data["added_charge"]
        self.assertGreater(star_charge*added_charge, 0)

    def test_combined_state_remains_regular(self):
        result = self.data["combined"]
        self.assertTrue(result["finite"])
        self.assertGreater(result["minimum_rate"], 0)
        self.assertLess(result["maximum_compactness"], 1)

    def test_invalid_shell_is_rejected(self):
        with self.assertRaises(ValueError):
            add_ingoing_shell(
                self.model, self.state, amplitude=-1,
            )


if __name__ == "__main__":
    unittest.main()
