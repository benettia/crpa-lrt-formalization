"""Deterministic verification suite for crpa_lrt_bridge.py.

Run with:  pytest test_bridge.py -v
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from crpa_lrt_bridge import (
    BridgeSymbols,
    build_site_maps,
    derive_bridge,
    derive_dyson_from_crpa,
    direct_eq5_einsum,
    from_pair_matrix,
    to_pair_matrix,
    to_tensor_latex,
)


def _eval_nc_expr(expr: sp.Expr, env: dict[sp.Symbol, sp.Matrix]) -> sp.Matrix:
    """Evaluate a non-commutative SymPy operator expression on concrete exact-rational matrices."""
    if isinstance(expr, sp.Symbol):
        return env[expr]
    if isinstance(expr, sp.Pow) and expr.exp == -1:
        return _eval_nc_expr(expr.base, env).inv()
    if isinstance(expr, sp.Add):
        return sum((_eval_nc_expr(a, env) for a in expr.args[1:]), _eval_nc_expr(expr.args[0], env))
    if isinstance(expr, sp.Mul):
        res = _eval_nc_expr(expr.args[0], env)
        for factor in expr.args[1:]:
            res = res * _eval_nc_expr(factor, env)
        return res
    raise TypeError(f"Unsupported expression node: {type(expr)}")


def test_symbolic_derivation_and_latex() -> None:
    """Verify Steps 0-2 mechanically derive Eq. 5, U_cRPA + Delta U, and exact 8-index LaTeX."""
    s = BridgeSymbols()
    assert derive_dyson_from_crpa(s)["dyson_residual"] == 0

    res = derive_bridge(s)
    assert res["eq5"] == s.chi0_t**-1 * s.C * s.chi0 * s.W_R * s.chi * s.C_T * s.chi_t**-1
    assert res["u_crpa"] == s.A * s.W_R * s.A_T
    assert len(sp.Add.make_args(res["delta_u"])) == 3

    eq5_tex = to_tensor_latex(res["eq5"], "I", "I")
    assert r"(\chi_0^{\mathcal{D}})_{zzpo}^{ZZPO}" in eq5_tex
    assert r"(W^{\mathcal{R}})_{opqs}^{OPQS}" in eq5_tex
    assert r"(\chi^{\mathcal{D}})_{sqtt}^{SQTT}" in eq5_tex
    assert to_tensor_latex(res["u_crpa"], "I", "I") == r"\frac{1}{(N^{I})^2} \sum_{i,j} (W^{\mathcal{R}})_{iijj}^{IIII}"

    # Restored f_xc splits cleanly into 2 isotropic + 6 non-isotropic terms
    res_xc = derive_bridge(s, include_xc=True)
    assert res_xc["u_crpa"] == s.A * s.W_R * s.A_T + s.A * s.f_xc * s.A_T
    assert len(sp.Add.make_args(res_xc["delta_u"])) == 6


def test_exact_rational_arithmetic_zero_residual() -> None:
    """Exact Q verification (residual == 0, no floating point) on an asymmetric N=[2,2] system."""
    s = BridgeSymbols()
    res = derive_bridge(s)

    rng = np.random.default_rng(42)
    C_np, A_np = build_site_maps((2, 2))
    C = sp.Matrix([[sp.Rational(int(round(2 * v)), 2) for v in row] for row in C_np])
    A = sp.Matrix([[sp.Rational(int(round(2 * v)), 2) for v in row] for row in A_np])

    # Asymmetric invertible rational matrices chi0 (16x16) and W^R (16x16)
    chi0 = -5 * sp.eye(16) + sp.Matrix(rng.integers(-1, 2, size=(16, 16)).tolist()) * sp.Rational(1, 7)
    W_R = 2 * sp.eye(16) + sp.Matrix(rng.integers(-1, 2, size=(16, 16)).tolist()) * sp.Rational(1, 5)
    chi = (chi0.inv() - W_R).inv()

    chi0_t, chi_t = C * chi0 * C.T, C * chi * C.T
    env = {
        s.C: C, s.C_T: C.T, s.A: A, s.A_T: A.T,
        s.chi0: chi0, s.chi: chi, s.W_R: W_R,
        s.chi0_t: chi0_t, s.chi_t: chi_t,
        s.dchi0: chi0 - A.T * chi0_t * A,
        s.dchi: chi - A.T * chi_t * A,
    }

    u_lrt = chi0_t.inv() - chi_t.inv()
    assert u_lrt - _eval_nc_expr(res["eq5"], env) == sp.zeros(2, 2)
    assert u_lrt - _eval_nc_expr(res["full_decomp"], env) == sp.zeros(2, 2)


def test_direct_8index_einsum_and_extensions() -> None:
    """Check direct 8-index einsum of Eq. 5 against U_LRT, U_cRPA + Delta U, V^{IJ}, and f_xc."""
    rng = np.random.default_rng(7)
    orb_counts = (5, 3)  # d-p toy system (8 orbitals, 64 orbital pairs)
    n_orb = sum(orb_counts)
    C, A = build_site_maps(orb_counts)

    G0, GW, Gf = (rng.normal(size=(n_orb**2, n_orb**2)) for _ in range(3))
    chi0 = -(G0 @ G0.T) / 100.0 - 0.5 * np.eye(n_orb**2)
    W_R = (GW @ GW.T) / 200.0 + 0.3 * np.eye(n_orb**2)
    f_xc = -(Gf @ Gf.T) / 800.0

    for K in (W_R, W_R + f_xc):
        chi = np.linalg.inv(np.linalg.inv(chi0) - K)
        chi0_t, chi_t = C @ chi0 @ C.T, C @ chi @ C.T
        u_lrt = np.linalg.inv(chi0_t) - np.linalg.inv(chi_t)

        # Direct 8-index einsum (completely independent of pair-matrix algebra)
        chi0_T4, K_T4, chi_T4 = from_pair_matrix(chi0, n_orb), from_pair_matrix(K, n_orb), from_pair_matrix(chi, n_orb)
        assert np.max(np.abs(u_lrt - direct_eq5_einsum(orb_counts, chi0_T4, K_T4, chi_T4))) < 1e-13

        # Isotropic + non-isotropic split (verifies diagonal U^I and intersite V^{IJ})
        dchi0, dchi = chi0 - A.T @ chi0_t @ A, chi - A.T @ chi_t @ A
        delta_u = (
            A @ K @ dchi @ C.T @ np.linalg.inv(chi_t)
            + np.linalg.inv(chi0_t) @ C @ dchi0 @ K @ A.T
            + np.linalg.inv(chi0_t) @ C @ dchi0 @ K @ dchi @ C.T @ np.linalg.inv(chi_t)
        )
        assert np.max(np.abs(u_lrt - (A @ K @ A.T + delta_u))) < 1e-13
        assert np.allclose(to_pair_matrix(K_T4), K)


def test_real_wannier_nullspace_exchange_and_upper_bound() -> None:
    """Verify active-subspace inversion on rank-deficient real-Wannier tensors, exchange, and upper bound."""
    rng = np.random.default_rng(11)
    orb_counts = (5, 3)
    n_orb = sum(orb_counts)
    C, A = build_site_maps(orb_counts)

    # Orthonormal basis of symmetric orbital pairs (dim = n(n+1)/2 = 36)
    cols = []
    for i in range(n_orb):
        for j in range(i, n_orb):
            v = np.zeros(n_orb * n_orb)
            v[i * n_orb + j] = v[j * n_orb + i] = 1.0 if i == j else 1.0 / np.sqrt(2.0)
            cols.append(v)
    R_plus = np.column_stack(cols)

    # Rank-deficient real-Wannier chi0 with orbital 0 completely Pauli-blocked
    G = rng.normal(size=(R_plus.shape[1], R_plus.shape[1]))
    chi0_sym = -(G @ G.T) / 40.0 - 0.2 * np.eye(R_plus.shape[1])
    chi0_sym[0, :] = chi0_sym[:, 0] = 0.0
    chi0_full = R_plus @ chi0_sym @ R_plus.T

    # Diagonal repulsion vs. adding local Hund's exchange + pair-hopping (W_{oppo} = W_{opop} = J)
    W_base_T4 = np.zeros((n_orb, n_orb, n_orb, n_orb))
    for i in range(n_orb):
        for j in range(n_orb):
            W_base_T4[i, i, j, j] = 8.0 if i == j else 6.0
    W_ex_T4 = W_base_T4.copy()
    for i in range(5):
        for j in range(5):
            if i != j:
                W_ex_T4[i, j, j, i] = W_ex_T4[i, j, i, j] = 0.8

    def solve_active(W_T4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        W_full = to_pair_matrix(W_T4)
        eigvals, eigvecs = np.linalg.eigh(chi0_full)
        active = eigvals < -1e-10
        Q = eigvecs[:, active]  # active subspace (excludes antisymmetric + Pauli-blocked modes)
        chi_full = Q @ np.linalg.inv(np.diag(1.0 / eigvals[active]) - Q.T @ W_full @ Q) @ Q.T
        chi0_t, chi_t = C @ chi0_full @ C.T, C @ chi_full @ C.T
        B = np.linalg.solve(chi0_t, C @ chi0_full)
        return np.linalg.inv(chi0_t) - np.linalg.inv(chi_t), B @ W_full @ B.T

    u_no_ex, bound_no_ex = solve_active(W_base_T4)
    u_with_ex, bound_with_ex = solve_active(W_ex_T4)

    assert np.max(np.linalg.eigvalsh(u_no_ex - bound_no_ex)) <= 1e-12
    assert np.max(np.linalg.eigvalsh(u_with_ex - bound_with_ex)) <= 1e-12
    assert np.allclose(A @ to_pair_matrix(W_base_T4) @ A.T, A @ to_pair_matrix(W_ex_T4) @ A.T)
    assert u_with_ex[0, 0] > u_no_ex[0, 0] + 1e-4
