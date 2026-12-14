#!/usr/bin/env python3
"""Shift+Enter symbolic derivation and tensor verification of the cRPA-LRT Hubbard U bridge.

Given the four axioms of Carta et al. (arXiv:2505.03698 / PRL 2026) on an isolated
Wannier subspace D, this self-contained script mechanically derives:
  0. Subspace Dyson equation:  W^R = chi0^{-1} - chi^{-1}  from the cRPA split
  1. Master Bridge (Eq. 5):    U_LRT = chi0_tilde^{-1} C chi0 W^R chi C^T chi_tilde^{-1}
  2. Isotropic split:          U_LRT = U_cRPA + Delta U  (with exact 8-index LaTeX)

Key idea: reshape every 4-index kernel T_{ijkl}^{IJKL} into a matrix over orbital pairs
with the right index pair reversed: M[(I,i,J,j), (L,l,K,k)] = T_{ijkl}^{IJKL}. Then
matrix multiplication reproduces every 4-index contraction, Hermitian kernels stay
Hermitian, and coarse-graining is simply chi_tilde = C chi C^T.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp


# =============================================================================
# 1. Symbolic Algebra (Pure Stock SymPy — Zero Custom Rewriters)
# =============================================================================


@dataclass(frozen=True)
class BridgeSymbols:
    """Non-commutative operator symbols for orbital-pair (D x D) and site (M x M) spaces."""

    V: sp.Symbol = sp.Symbol("V", commutative=False)
    P_R: sp.Symbol = sp.Symbol("P_R", commutative=False)
    W_full: sp.Symbol = sp.Symbol("W_full", commutative=False)
    W_R: sp.Symbol = sp.Symbol("W_R", commutative=False)
    f_xc: sp.Symbol = sp.Symbol("f_xc", commutative=False)
    chi0: sp.Symbol = sp.Symbol("chi0", commutative=False)
    chi: sp.Symbol = sp.Symbol("chi", commutative=False)
    dchi0: sp.Symbol = sp.Symbol("dchi0", commutative=False)
    dchi: sp.Symbol = sp.Symbol("dchi", commutative=False)
    chi0_t: sp.Symbol = sp.Symbol("chi0_tilde", commutative=False)
    chi_t: sp.Symbol = sp.Symbol("chi_tilde", commutative=False)
    C: sp.Symbol = sp.Symbol("C", commutative=False)      # site sum:     (C rho)_I = sum_i rho_{Ii,Ii}
    C_T: sp.Symbol = sp.Symbol("C^T", commutative=False)
    A: sp.Symbol = sp.Symbol("A", commutative=False)      # site average: (A rho)_I = (1/N^I) sum_i rho_{Ii,Ii}
    A_T: sp.Symbol = sp.Symbol("A^T", commutative=False)


def derive_dyson_from_crpa(s: BridgeSymbols) -> dict[str, sp.Expr]:
    """Step 0: Derive the isolated-subspace Dyson equation W^R = chi0^{-1} - chi^{-1}."""
    # Axioms: (W^R)^{-1} = V^{-1} - P^R  and  W^{-1} = V^{-1} - (chi0 + P^R)
    inv_diff = sp.expand((s.V**-1 - s.P_R) - (s.V**-1 - s.chi0 - s.P_R))  # = chi0
    two_step_W = s.W_R * inv_diff * s.W_full                   # = W - W^R

    # Verify (chi0^{-1} - W^R)(chi0 + chi0 W chi0) == 1 using W^R chi0 W = W - W^R
    lhs = sp.expand((s.chi0**-1 - s.W_R) * (s.chi0 + s.chi0 * s.W_full * s.chi0))
    residual = sp.expand((lhs - 1).subs(two_step_W, s.W_full - s.W_R))
    return {"inv_diff": inv_diff, "two_step_W": two_step_W, "dyson_residual": residual}


def derive_bridge(s: BridgeSymbols, include_xc: bool = False) -> dict[str, sp.Expr]:
    """Steps 1 & 2: Mechanically derive Eq. 5 and U_LRT = U_cRPA + Delta U from the axioms."""
    K = s.W_R + s.f_xc if include_xc else s.W_R

    # Step 1 (Master Bridge, Eq. 5): start from U_LRT = chi0_t^{-1} - chi_t^{-1}
    u_lrt = s.chi0_t**-1 - s.chi_t**-1
    resolvent = s.chi0_t**-1 * (s.chi_t - s.chi0_t) * s.chi_t**-1
    assert sp.expand(resolvent - u_lrt) == 0

    # Apply coarse-graining (chi_t - chi0_t = C(chi - chi0)C^T) and Dyson (chi - chi0 = chi0 K chi)
    eq5 = (
        resolvent
        .xreplace({s.chi_t - s.chi0_t: s.C * (s.chi - s.chi0) * s.C_T})
        .xreplace({s.chi - s.chi0: s.chi0 * K * s.chi})
    )

    # Step 2 (Isotropic / non-isotropic split): substitute chi0 = A^T chi0_t A + dchi0, chi = A^T chi_t A + dchi
    # Stock SymPy handles inverse cancellation automatically once we supply C A^T = 1 and A C^T = 1.
    full_decomp = (
        eq5.subs({s.chi0: s.A_T * s.chi0_t * s.A + s.dchi0, s.chi: s.A_T * s.chi_t * s.A + s.dchi})
        .expand()
        .subs({s.C * s.A_T: 1, s.A * s.C_T: 1})
    )

    terms = sp.Add.make_args(full_decomp)
    u_crpa = sp.Add(*(t for t in terms if s.dchi0 not in t.free_symbols and s.dchi not in t.free_symbols))
    delta_u = sp.Add(*(t for t in terms if s.dchi0 in t.free_symbols or s.dchi in t.free_symbols))
    return {"eq5": eq5, "u_crpa": u_crpa, "delta_u": delta_u, "full_decomp": full_decomp}


# =============================================================================
# 2. Functorial Lowering: Pair-Space Product -> Carta et al. 8-Index LaTeX
# =============================================================================

_KERNEL_TEX = {
    "chi0": r"\chi_0^{\mathcal{D}}",
    "chi": r"\chi^{\mathcal{D}}",
    "dchi0": r"\delta\chi_0^{\mathcal{D}}",
    "dchi": r"\delta\chi^{\mathcal{D}}",
    "W_R": r"W^{\mathcal{R}}",
    "f_xc": r"f_{\mathrm{xc}}^{\mathcal{D}}",
}


def _lower_term(term: sp.Expr, left_site: str, right_site: str) -> str:
    """Lower a single operator product (site -> pairs -> site) into 8-index Einstein LaTeX."""
    factors = list(sp.Mul.make_args(term))
    prefactors, pieces, summed_sites, summed_orbs = [], [], [], []

    # Left boundary: either (chi0_tilde^{-1}, C) or A
    if factors[0] == sp.Symbol("chi0_tilde", commutative=False) ** -1:
        pieces.append(rf"(\tilde{{\chi}}_0^{{-1}})^{{{left_site}Z}}")
        summed_sites.append("Z")
        summed_orbs.append("z")
        left_bond = (("Z", "z"), ("Z", "z"))
        kernels = factors[2:]
    else:
        prefactors.append(rf"\frac{{1}}{{N^{{{left_site}}}}}")
        summed_orbs.append("i")
        left_bond = ((left_site, "i"), (left_site, "i"))
        kernels = factors[1:]

    # Right boundary: either (C^T, chi_tilde^{-1}) or A^T
    right_inv: list[str] = []
    if kernels[-1] == sp.Symbol("chi_tilde", commutative=False) ** -1:
        right_inv.append(rf"(\tilde{{\chi}}^{{-1}})^{{T{right_site}}}")
        summed_sites.append("T")
        summed_orbs.append("t")
        right_bond = (("T", "t"), ("T", "t"))
        kernels = kernels[:-2]
    else:
        prefactors.append(rf"\frac{{1}}{{N^{{{right_site}}}}}")
        summed_orbs.append("j")
        right_bond = ((right_site, "j"), (right_site, "j"))
        kernels = kernels[:-1]

    # Internal pair bonds between consecutive kernels: each contraction reverses its right index pair
    pool = iter([(("O", "o"), ("P", "p")), (("S", "s"), ("Q", "q")), (("U", "u"), ("V", "v"))])
    internal = [next(pool) for _ in range(len(kernels) - 1)]
    for (Sa, oa), (Sb, ob) in internal:
        summed_sites.extend([Sa, Sb])
        summed_orbs.extend([oa, ob])

    bonds = [left_bond, *internal, right_bond]
    for kernel, ((S1, o1), (S2, o2)), ((S4, o4), (S3, o3)) in zip(kernels, bonds, bonds[1:]):
        pieces.append(rf"({_KERNEL_TEX[kernel.name]})_{{{o1}{o2}{o3}{o4}}}^{{{S1}{S2}{S3}{S4}}}")
    pieces.extend(right_inv)

    # Format prefactor and summation sign cleanly
    if len(prefactors) == 2 and prefactors[0] == prefactors[1]:
        pref = rf"\frac{{1}}{{(N^{{{left_site}}})^2}} "
    else:
        pref = " ".join(prefactors) + (" " if prefactors else "")
    sup = f"^{{{','.join(summed_sites)}}}" if summed_sites else ""
    sub = f"_{{{','.join(summed_orbs)}}}" if summed_orbs else ""
    return f"{pref}\\sum{sub}{sup} " + " ".join(pieces)


def to_tensor_latex(expr: sp.Expr, left_site: str = "I", right_site: str = "I") -> str:
    """Convert any derived bridge expression into readable 8-index Einstein LaTeX."""
    return " + ".join(_lower_term(t, left_site, right_site) for t in sp.Add.make_args(expr))


# =============================================================================
# 3. Concrete 4-Index Tensor <-> Pair-Matrix Reshape & Direct Einsum Check
# =============================================================================


def build_site_maps(orb_counts: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Build the site-summing matrix C and site-averaging matrix A for given site orbital counts."""
    n_orb = sum(orb_counts)
    C = np.zeros((len(orb_counts), n_orb * n_orb))
    A = np.zeros_like(C)
    offset = 0
    for site, n_i in enumerate(orb_counts):
        idx = np.arange(offset, offset + n_i)
        C[site, idx * n_orb + idx] = 1.0
        A[site, idx * n_orb + idx] = 1.0 / n_i
        offset += n_i
    return C, A


def to_pair_matrix(T4: np.ndarray) -> np.ndarray:
    """Reshape 4-index tensor T_{ijkl} -> pair matrix M[(i,j), (l,k)] (right-pair reversed)."""
    n = T4.shape[0]
    return T4.transpose(0, 1, 3, 2).reshape(n * n, n * n)


def from_pair_matrix(M: np.ndarray, n_orb: int) -> np.ndarray:
    """Inverse reshape: pair matrix M[(i,j), (l,k)] -> 4-index tensor T_{ijkl}."""
    return M.reshape(n_orb, n_orb, n_orb, n_orb).transpose(0, 1, 3, 2)


def direct_eq5_einsum(orb_counts: tuple[int, ...], chi0_T4: np.ndarray, W_T4: np.ndarray, chi_T4: np.ndarray) -> np.ndarray:
    """Evaluate Carta et al. Eq. 5 directly in 8-index form (zero matrix-reshape shortcuts)."""
    C, _ = build_site_maps(orb_counts)
    site_mask = C.reshape(len(orb_counts), sum(orb_counts), sum(orb_counts))
    chi0_t = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi0_T4, site_mask)
    chi_t = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi_T4, site_mask)
    inner = np.einsum("Zzz,zzpo,opqs,sqtt,Ttt->ZT", site_mask, chi0_T4, W_T4, chi_T4, site_mask)
    return np.linalg.inv(chi0_t) @ inner @ np.linalg.inv(chi_t)


if __name__ == "__main__":
    sym = BridgeSymbols()
    p0 = derive_dyson_from_crpa(sym)
    res = derive_bridge(sym)
    assert p0["dyson_residual"] == 0

    print("=== Step 0: Subspace Dyson Equation ===")
    print("  (W^R)^{-1} - W^{-1} =", p0["inv_diff"])
    print("  (chi0^{-1} - W^R)(chi0 + chi0 W chi0) - 1 =", p0["dyson_residual"])
    print("\n=== Step 1: Master Bridge (Eq. 5) ===")
    print("  Operator form:", res["eq5"])
    print("  LaTeX:        U_{\\mathrm{LRT}}^I =", to_tensor_latex(res["eq5"]))
    print("\n=== Step 2: Isotropic / Non-Isotropic Split ===")
    print("  U_cRPA:      ", res["u_crpa"], "  ->", to_tensor_latex(res["u_crpa"]))
    print("  Delta U:     ", res["delta_u"])
    print("  Delta U TeX: ", to_tensor_latex(res["delta_u"]))
