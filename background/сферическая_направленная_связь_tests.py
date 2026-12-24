"""Проверки направленного статического расширения."""

import unittest

import sympy as sp

from сферическая_направленная_связь import (
    coefficient_selection,
    directional_equation,
    dynamic_completion_checks,
    fluid_directional_identity,
    moving_surface_conditions,
    radial_relabeling_identity,
    vacuum_mass_identities,
)


class DirectionalCompletionTests(unittest.TestCase):
    def test_isotropic_matching_selects_coefficients_in_chosen_class(self):
        result = coefficient_selection()
        self.assertEqual(
            result["coefficient_solution"],
            [{sp.Symbol("A", real=True, finite=True): 2,
              sp.Symbol("B", real=True, finite=True): 2,
              sp.Symbol("C", real=True, finite=True): 4,
              sp.Symbol("H", real=True, finite=True): 4}],
        )
        self.assertEqual(result["isotropic_identity"], 0)

    def test_independent_variation_keeps_old_isotropic_action(self):
        self.assertEqual(
            directional_equation()["isotropic_identity"], 0,
        )

    def test_extra_vacuum_charge_is_excluded(self):
        result = directional_equation()
        symbols = result["symbols"]
        self.assertEqual(
            sp.simplify(
                result["exterior_directional_equation"]
                -4*(symbols["a"]+symbols["b"])/symbols["R"],
            ),
            0,
        )
        self.assertEqual(result["physical_branch"], 0)

    def test_fluid_variation_is_existing_stellar_constraint(self):
        result = fluid_directional_identity()
        self.assertEqual(result["identity_residual"], 0)

    def test_dynamic_and_matter_blocks_reduce_to_old_action(self):
        result = dynamic_completion_checks()
        self.assertEqual(result["isotropic_kinetic_residual"], 0)
        self.assertEqual(result["isotropic_matter_time_residual"], 0)
        self.assertEqual(result["isotropic_matter_space_residual"], 0)
        self.assertEqual(result["isotropic_matter_mass_residual"], 0)

    def test_dynamic_exterior_excludes_arbitrary_clock_charge(self):
        result = dynamic_completion_checks()
        symbols = result["symbols"]
        clock_charge = sp.Function("b")(symbols["t"])
        self.assertEqual(result["exterior_kinetic"], 0)
        self.assertEqual(
            sp.simplify(
                result["exterior_directional_equation"]
                -4*(symbols["a"]+clock_charge)/symbols["R"]
            ),
            0,
        )

    def test_full_vacuum_has_one_conserved_mass_for_any_transfer(self):
        result = vacuum_mass_identities()
        self.assertEqual(result["radial_identity_residual"], 0)
        self.assertEqual(result["time_identity_residual"], 0)

    def test_stationary_external_branch_solves_all_field_equations(self):
        result = vacuum_mass_identities()
        symbols = result["symbols"]
        radius = symbols["R"]
        mass_charge = sp.Symbol("a", positive=True)
        profiles = {
            symbols["s"]: (radius-mass_charge)/(radius+mass_charge),
            symbols["L"]: (1+mass_charge/radius)**2,
            symbols["rho"]: radius*(1+mass_charge/radius)**2,
            symbols["w"]: 0,
        }
        for equation in result["field_equations"]:
            self.assertEqual(
                sp.factor(equation.subs(profiles).doit()),
                0,
            )

    def test_nonzero_transfer_can_be_radial_relabeling(self):
        result = radial_relabeling_identity()
        self.assertEqual(result["radial_rate_residual"], 0)
        self.assertEqual(result["tangential_rate_residual"], 0)
        self.assertEqual(result["spatial_density_residual"], 0)
        self.assertEqual(result["exterior_mass_residual"], 0)

    def test_fluid_surface_has_no_delta_source(self):
        result = moving_surface_conditions()
        self.assertEqual(result["surface_pressure"], 0)
        self.assertEqual(result["surface_density"], 0)
        self.assertEqual(result["surface_energy"], 0)
        self.assertEqual(result["current_identity"], 0)

    def test_surface_motion_and_clock_boundary_flux(self):
        result = moving_surface_conditions()
        symbols = result["symbols"]
        self.assertEqual(
            sp.simplify(
                result["surface_conservation"]
                -symbols["A"]*(
                    symbols["n_t"]
                    +symbols["v"]*symbols["n_r"]
                )
            ),
            0,
        )
        self.assertEqual(
            result["clock_boundary_flux"],
            4*symbols["rho"]*symbols["rho_r"]/symbols["L"],
        )
