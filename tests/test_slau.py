"""
Модульные тесты для проверки корректности решения усечённой СЛАУ и упругих полей.
Поддерживает запуск как через unittest (стандартная библиотека), так и через pytest.
"""

import unittest
import numpy as np
from src.config import ProblemParameters
from src.slae_solver import SLAESolver, beta_jn, gamma_n, calculate_integrals_I_J
from src.fields import ElasticFields
from src.energy import EnergyFlux


class TestSLAE(unittest.TestCase):
    def test_beta_jn_branches(self):
        """Проверка правильности выбора ветвей квадратного корня beta_jn."""
        k = 2.0
        # 1. Затухающая мода (|L| >= k) -> чисто мнимая с Im > 0
        L_evanescent = 3.0
        b_evan = beta_jn(k, L_evanescent)
        self.assertAlmostEqual(b_evan.real, 0.0, places=7)
        self.assertGreater(b_evan.imag, 0.0)
        self.assertAlmostEqual(b_evan.imag, np.sqrt(3.0**2 - 2.0**2), places=7)

        # 2. Бегущая мода (|L| < k) -> отрицательная вещественная
        L_propagating = 1.0
        b_prop = beta_jn(k, L_propagating)
        self.assertAlmostEqual(b_prop.imag, 0.0, places=7)
        self.assertLess(b_prop.real, 0.0)
        self.assertAlmostEqual(b_prop.real, -np.sqrt(2.0**2 - 1.0**2), places=7)

    def test_integrals_I_and_J_properties(self):
        """Проверка фундаментальных свойств интегралов Ik и Jk."""
        l = 2.0 * np.pi
        a, b = 0.0, np.pi / 2.0
        k_arr = np.arange(-10, 11)

        I_dict, J_dict = calculate_integrals_I_J(k_arr, l, a, b)

        # I_0 = b - a
        self.assertAlmostEqual(I_dict[0].real, b - a, places=7)
        self.assertAlmostEqual(I_dict[0].imag, 0.0, places=7)

        # J_0 = l - I_0
        self.assertAlmostEqual(J_dict[0].real, l - (b - a), places=7)
        self.assertAlmostEqual(J_dict[0].imag, 0.0, places=7)

        # Для k != 0: J_k = -I_k
        for k in k_arr:
            if k != 0:
                self.assertAlmostEqual(J_dict[k].real, -I_dict[k].real, places=7)
                self.assertAlmostEqual(J_dict[k].imag, -I_dict[k].imag, places=7)

    def test_slae_dimensions_and_condition_number(self):
        """Проверка размерности матрицы и числа обусловленности СЛАУ при N=7."""
        params = ProblemParameters(N=7, rhs_mode="dissertation")
        solver = SLAESolver(params)
        res = solver.solve()

        self.assertEqual(res.A_matrix.shape, (15, 15))
        self.assertEqual(len(res.b_vector), 15)
        self.assertEqual(len(res.C_star), 15)
        self.assertEqual(len(res.C_n), 15)
        self.assertEqual(len(res.A_n), 15)
        self.assertLess(res.condition_number, 1e3)

    def test_boundary_condition_uy_zero(self):
        """Проверка тождественного обращения в ноль нормального перемещения uy_tot(x, 0)."""
        params = ProblemParameters(N=7)
        solver = SLAESolver(params)
        res = solver.solve()

        fields = ElasticFields(params, res.A_n, res.C_n)
        b_res = fields.verify_boundary_conditions(num_points=100)

        self.assertLess(b_res.uy_tot_max, 1e-12)

    def test_single_element_rhs_mode(self):
        """Проверка режима правой части single_element (только элемент s отличен от нуля)."""
        params = ProblemParameters(N=3, s=0, rhs_mode="single_element")
        solver = SLAESolver(params)
        A, b, _, _, _, _ = solver.build_matrix_and_rhs()

        s_idx = params.s + params.N
        for i in range(len(b)):
            if i == s_idx:
                self.assertGreater(abs(b[i]), 0.0)
            else:
                self.assertAlmostEqual(abs(b[i]), 0.0, places=7)

    def test_energy_flux_positivity(self):
        """Проверка физического закона: уходящие волны переносят неотрицательную энергию."""
        params = ProblemParameters(N=7)
        solver = SLAESolver(params)
        res = solver.solve()

        energy = EnergyFlux(params, res.A_n, res.C_n).calculate()
        self.assertLess(energy.P_incident, 0.0)
        self.assertGreaterEqual(energy.P_diffracted_total, 0.0)

    def test_theorem_3_1_full_rigid_contact(self):
        """Теорема 3.1 (полный жесткий контакт): An = Cn = 0 при n != s и точные As, Cs."""
        params = ProblemParameters(
            defect_a=0.0,
            defect_b=0.0,
            s=0,
            Bs=1.5 + 0.2j,
            Ds=0.8 - 0.5j,
            N=7,
        )
        res = SLAESolver(params).solve()

        Ls = params.L_n(params.s)
        b1s = beta_jn(params.k1, Ls)
        b2s = beta_jn(params.k2, Ls)
        denom = Ls**2 + b1s * b2s
        Cs_expected = (2.0 * params.Bs * Ls * b1s + params.Ds * (Ls**2 - b1s * b2s)) / denom
        As_expected = (params.Bs * (Ls**2 - b1s * b2s) - 2.0 * params.Ds * Ls * b2s) / denom

        for idx, n in enumerate(res.n_indices):
            if n == params.s:
                self.assertAlmostEqual(abs(res.C_n[idx] - Cs_expected), 0.0, places=12)
                self.assertAlmostEqual(abs(res.A_n[idx] - As_expected), 0.0, places=12)
            else:
                self.assertAlmostEqual(abs(res.C_n[idx]), 0.0, places=12)
                self.assertAlmostEqual(abs(res.A_n[idx]), 0.0, places=12)

        b_res = ElasticFields(params, res.A_n, res.C_n).verify_boundary_conditions(num_points=100)
        self.assertLess(b_res.uy_tot_max, 1e-12)
        self.assertLess(b_res.ux_rigid_max, 1e-12)

        energy = EnergyFlux(params, res.A_n, res.C_n).calculate()
        self.assertAlmostEqual(energy.energy_balance_ratio, 1.0, places=12)

    def test_theorem_3_1_full_frictionless_slip(self):
        """Теорема 3.1 (полное скольжение без трения): An = Cn = 0 при n != s, Cs = Ds, As = -Bs."""
        l_per = 2.0 * np.pi
        params = ProblemParameters(
            l_period=l_per,
            defect_a=0.0,
            defect_b=l_per,
            s=0,
            Bs=1.5 + 0.2j,
            Ds=0.8 - 0.5j,
            N=7,
        )
        res = SLAESolver(params).solve()

        for idx, n in enumerate(res.n_indices):
            if n == params.s:
                self.assertAlmostEqual(abs(res.C_n[idx] - params.Ds), 0.0, places=12)
                self.assertAlmostEqual(abs(res.A_n[idx] + params.Bs), 0.0, places=12)
            else:
                self.assertAlmostEqual(abs(res.C_n[idx]), 0.0, places=12)
                self.assertAlmostEqual(abs(res.A_n[idx]), 0.0, places=12)

        b_res = ElasticFields(params, res.A_n, res.C_n).verify_boundary_conditions(num_points=100)
        self.assertLess(b_res.uy_tot_max, 1e-12)
        self.assertLess(b_res.tau_defect_max, 1e-8)

        energy = EnergyFlux(params, res.A_n, res.C_n).calculate()
        self.assertAlmostEqual(energy.energy_balance_ratio, 1.0, places=12)

    def test_energy_conservation_and_defect_tau(self):
        """Проверка закона сохранения энергии и зануления tau внутри дефекта при N=25."""
        params = ProblemParameters(N=25)
        res = SLAESolver(params).solve()

        energy = EnergyFlux(params, res.A_n, res.C_n).calculate()
        self.assertAlmostEqual(energy.energy_balance_ratio, 1.0, delta=0.05)

        fields = ElasticFields(params, res.A_n, res.C_n)
        x_def = np.linspace(0.35 * params.defect_b, 0.65 * params.defect_b, 50)
        x_con = np.linspace(params.defect_b + 0.5, params.l_period - 0.5, 50)
        tau_def_mid = float(np.mean(np.abs(fields.total_fields(x_def, np.zeros_like(x_def)).tau)))
        tau_con_mid = float(np.mean(np.abs(fields.total_fields(x_con, np.zeros_like(x_con)).tau)))

        self.assertLess(tau_def_mid, 0.35 * tau_con_mid)


if __name__ == "__main__":
    unittest.main()