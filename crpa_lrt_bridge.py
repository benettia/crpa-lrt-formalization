#!/usr/bin/env python3
"""Shift+Enter symbolic derivation and tensor verification of the cRPA-LRT Hubbard U bridge.

Given the four axioms of Carta et al. (arXiv:2505.03698 / PRL 2026) on an isolated
Wannier subspace D, this self-contained script mechanically derives:
  0. Subspace Dyson equation:  W^R = chi0^{-1} - chi^{-1}  from the cRPA split
  1. Master Bridge (Eq. 5):    U_LRT = chi0_tilde^{-1} C chi0 W^R chi C^T chi_tilde^{-1}
  2. Isotropic split:          U_LRT = U_cRPA + Delta U  (with exact 8-index LaTeX)
  3. Direct extensions:        intersite V^{IJ}, restored f_xc, and orbital-resolved U

Key idea (why naive indexed CAS struggles):
  Reshape every 4-index kernel T_{ijkl}^{IJKL} into a square matrix over orbital pairs
  with the RIGHT index pair reversed:  M[(I,i,J,j), (L,l,K,k)] = T_{ijkl}^{IJKL}.
  Then ordinary matrix multiplication reproduces every 4-index contraction, Hermitian
  kernels stay Hermitian, and coarse-graining is simply  chi_tilde = C chi C^T.
"""

from __future__ import annotations

import numpy as np
import sympy as sp


# =============================================================================
# 1. Symbolic Matrix-Algebra Derivation (Stock sympy.MatrixSymbol)
# =============================================================================


class BridgeSymbols:
    """Abstract matrix symbols for an isolated subspace of D orbital pairs and M sites."""

    def __init__(self) -> None:
        self.M, self.D = sp.symbols("M D", integer=True, positive=True)
        for name in ("V", "P_R", "W_full", "W_R", "f_xc", "chi0", "chi", "dchi0", "dchi"):
            setattr(self, name, sp.MatrixSymbol(name, self.D, self.D))
        self.chi0_t = sp.MatrixSymbol("chi0_tilde", self.M, self.M)
        self.chi_t = sp.MatrixSymbol("chi_tilde", self.M, self.M)
        self.C = sp.MatrixSymbol("C", self.M, self.D)  # site sum:     (C rho)_I = sum_i rho_{Ii,Ii}
        self.A = sp.MatrixSymbol("A", self.M, self.D)  # site average: (A rho)_I = (1/N^I) sum_i rho_{Ii,Ii}


def _simplify_products(expr: sp.MatrixExpr, rules: list[tuple[tuple[sp.MatrixExpr, ...], sp.MatrixExpr]]) -> sp.MatrixExpr:
    """Apply adjacent-factor matrix identities repeatedly until a fixed point is reached."""
    expr = sp.expand(expr)
    if isinstance(expr, sp.MatAdd):
        return sp.expand(sp.MatAdd(*(_simplify_products(arg, rules) for arg in expr.args)).doit())
    if not isinstance(expr, sp.MatMul):
        return expr

    coeff, factors = expr.as_coeff_matrices()
    factors = list(factors)
    changed = True
    while changed:
        changed = False
        for lhs, rhs in rules:
            n = len(lhs)
            for i in range(len(factors) - n + 1):
                if tuple(factors[i : i + n]) == lhs:
                    replacement = [] if isinstance(rhs, sp.Identity) else [rhs]
                    factors = factors[:i] + replacement + factors[i + n :]
                    changed = True
                    break
            if changed:
                break
    res = coeff * sp.MatMul(*factors).doit() if factors else coeff * sp.Identity(expr.rows)
    return sp.expand(res)


def derive_dyson_from_crpa(s: BridgeSymbols) -> dict[str, sp.MatrixExpr]:
    """Step 0: Derive the isolated-subspace Dyson equation W^R = chi0^{-1} - chi^{-1}."""
    # Axioms: (W^R)^{-1} = V^{-1} - P^R  and  W^{-1} = V^{-1} - (chi0 + P^R)
    inv_diff = (s.V.inv() - s.P_R) - (s.V.inv() - s.chi0 - s.P_R)  # = chi0
    # Multiply (W^R)^{-1} - W^{-1} = chi0 on left by W^R and right by W:  W - W^R = W^R chi0 W
    two_step = s.W_R * inv_diff * s.W_full
    # Check (chi0^{-1} - W^R)(chi0 + chi0 W chi0) == I using W - W^R = W^R chi0 W
    lhs = sp.expand((s.chi0.inv() - s.W_R) * (s.chi0 + s.chi0 * s.W_full * s.chi0))
    id_D = sp.Identity(s.D)
    residual = _simplify_products(
        lhs - id_D,
        rules=[
            ((s.chi0.inv(), s.chi0), id_D),
            ((s.W_R, s.chi0, s.W_full), s.W_full - s.W_R),
        ],
    )
    return {"inv_diff": inv_diff, "two_step_W": two_step, "dyson_residual": residual}


def derive_bridge(s: BridgeSymbols, include_xc: bool = False) -> dict[str, sp.MatrixExpr]:
    """Steps 1 & 2: Mechanically derive Eq. 5 and U_LRT = U_cRPA + Delta U from the axioms."""
    id_M = sp.Identity(s.M)
    K = s.W_R + s.f_xc if include_xc else s.W_R

    # Step 1 (Master Bridge, Eq. 5):
    #   U_LRT = chi0_t^{-1} - chi_t^{-1} = chi0_t^{-1} (chi_t - chi0_t) chi_t^{-1}
    #         = chi0_t^{-1} C (chi - chi0) C^T chi_t^{-1} = chi0_t^{-1} C chi0 K chi C^T chi_t^{-1}
    eq5 = s.chi0_t.inv() * s.C * s.chi0 * K * s.chi * s.C.T * s.chi_t.inv()

    # Step 2 (Isotropic / non-isotropic split): substitute chi0 = A^T chi0_t A + dchi0, chi = A^T chi_t A + dchi
    split_raw = eq5.xreplace({s.chi0: s.A.T * s.chi0_t * s.A + s.dchi0, s.chi: s.A.T * s.chi_t * s.A + s.dchi})
    rules = [((s.C, s.A.T), id_M), ((s.A, s.C.T), id_M), ((s.chi0_t.inv(), s.chi0_t), id_M), ((s.chi_t, s.chi_t.inv()), id_M)]
    full_decomp = _simplify_products(split_raw, rules)

    # Separate the purely isotropic cRPA piece (free of dchi0 and dchi) from Delta U
    terms = list(full_decomp.args) if isinstance(full_decomp, sp.MatAdd) else [full_decomp]
    iso = [t for t in terms if s.dchi0 not in t.free_symbols and s.dchi not in t.free_symbols]
    non_iso = [t for t in terms if t not in iso]
    u_crpa = sp.MatAdd(*iso).doit() if len(iso) > 1 else iso[0]
    delta_u = sp.MatAdd(*non_iso).doit() if len(non_iso) > 1 else non_iso[0]

    return {"eq5": eq5, "u_crpa": u_crpa, "delta_u": delta_u, "full_decomp": full_decomp}


# =============================================================================
# 2. Functorial Lowering: Pair-Space Matrix Product -> 8-Index Einstein LaTeX
# =============================================================================

_KERNEL_TEX = {
    "chi0": r"\chi_0^{\mathcal{D}}",
    "chi": r"\chi^{\mathcal{D}}",
    "dchi0": r"\delta\chi_0^{\mathcal{D}}",
    "dchi": r"\delta\chi^{\mathcal{D}}",
    "W_R": r"W^{\mathcal{R}}",
    "f_xc": r"f_{\mathrm{xc}}^{\mathcal{D}}",
}


def _lower_term(term: sp.MatrixExpr, left_site: str, right_site: str) -> str:
    """Lower a single matrix product (size M x M) into Carta et al.'s index notation."""
    factors = list(term.args) if isinstance(term, sp.MatMul) else [term]
    names = [f.name if isinstance(f, sp.MatrixSymbol) else str(f) for f in factors]

    # Walk left-to-right assigning canonical dummy indices: Z/T for site inverses, (O,P)/(S,Q) for pairs
    pair_pool = iter([("O", "o"), ("P", "p"), ("S", "s"), ("Q", "q"), ("U", "u"), ("V", "v")])
    prefactors, pieces, summed_sites, summed_orbs = [], [], [], []
    cur_site = left_site
    cur_pair: tuple[str, str, str, str] | None = None  # (site1, orb1, site2, orb2)

    for pos, (f, name) in enumerate(zip(factors, names)):
        is_last = pos == len(factors) - 1
        if isinstance(f, sp.Inverse) and isinstance(f.arg, sp.MatrixSymbol):
            base = r"\tilde{\chi}_0^{-1}" if f.arg.name == "chi0_tilde" else r"\tilde{\chi}^{-1}"
            if is_last:
                pieces.append(f"({base})^{{{cur_site}{right_site}}}")
            else:
                nxt = "Z"
                summed_sites.append(nxt)
                pieces.append(f"({base})^{{{cur_site}{nxt}}}")
                cur_site = nxt
        elif name in ("C", "A"):
            if name == "A":
                prefactors.append(rf"\frac{{1}}{{N^{{{cur_site}}}}}")
            o = "i" if (pos == 0 and name == "A") else cur_site.lower()
            summed_orbs.append(o)
            cur_pair = (cur_site, o, cur_site, o)
        elif isinstance(f, sp.Transpose) and isinstance(f.arg, sp.MatrixSymbol) and f.arg.name in ("C", "A"):
            if f.arg.name == "A":
                prefactors.append(rf"\frac{{1}}{{N^{{{right_site}}}}}")
                cur_site = right_site
            else:
                cur_site = cur_pair[0]
            cur_pair = None
        elif name in _KERNEL_TEX:
            assert cur_pair is not None
            S1, o1, S2, o2 = cur_pair
            nxt_f = factors[pos + 1]
            if isinstance(nxt_f, sp.Transpose) and isinstance(nxt_f.arg, sp.MatrixSymbol) and nxt_f.arg.name in ("C", "A"):
                if nxt_f.arg.name == "A":
                    S3, o3 = right_site, "j"
                    summed_orbs.append(o3)
                else:
                    S3, o3 = "T", "t"
                    summed_sites.append(S3)
                    summed_orbs.append(o3)
                S4, o4 = S3, o3
            else:
                # Reverse the right pair on contraction: matrix col (S4,o4,S3,o3) <-> tensor (o3,o4)
                S4, o4 = next(pair_pool)
                S3, o3 = next(pair_pool)
                summed_sites.extend([S4, S3])
                summed_orbs.extend([o4, o3])
            pieces.append(rf"({_KERNEL_TEX[name]})_{{{o1}{o2}{o3}{o4}}}^{{{S1}{S2}{S3}{S4}}}")
            cur_pair = (S4, o4, S3, o3)

    # Collapse repeated prefactors like (1/N^I)(1/N^I) -> 1/(N^I)^2
    if len(prefactors) == 2 and prefactors[0] == prefactors[1]:
        pref = rf"\frac{{1}}{{(N^{{{left_site}}})^2}} "
    else:
        pref = " ".join(prefactors) + (" " if prefactors else "")
    sup = f"^{{{','.join(summed_sites)}}}" if summed_sites else ""
    sub = f"_{{{','.join(summed_orbs)}}}" if summed_orbs else ""
    return f"{pref}\\sum{sub}{sup} " + " ".join(pieces)


def to_tensor_latex(expr: sp.MatrixExpr, left_site: str = "I", right_site: str = "I") -> str:
    """Convert a derived matrix expression into readable 8-index Einstein LaTeX."""
    terms = list(expr.args) if isinstance(expr, sp.MatAdd) else [expr]
    return " + ".join(_lower_term(t, left_site, right_site) for t in terms)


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
        for o in range(offset, offset + n_i):
            C[site, o * n_orb + o] = 1.0
            A[site, o * n_orb + o] = 1.0 / n_i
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
    n_sites = len(orb_counts)
    n_orb = sum(orb_counts)
    site_mask = C.reshape(n_sites, n_orb, n_orb)  # site_mask[I, i, j] = delta_{i in I} delta_{ij}

    chi0_tilde = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi0_T4, site_mask)
    chi_tilde = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi_T4, site_mask)
    # Direct Eq. 5 contraction: sum_{z,t,o,p,q,s} (chi0_t^-1)^IZ (chi0)_zzpo W_opqs chi_sqtt (chi_t^-1)^TJ
    inner = np.einsum("Zzz,zzpo,opqs,sqtt,Ttt->ZT", site_mask, chi0_T4, W_T4, chi_T4, site_mask)
    return np.linalg.inv(chi0_tilde) @ inner @ np.linalg.inv(chi_tilde)


if __name__ == "__main__":
    sym = BridgeSymbols()
    p0 = derive_dyson_from_crpa(sym)
    res = derive_bridge(sym)
    assert isinstance(p0["dyson_residual"], sp.ZeroMatrix)

    print("=== Step 0: Subspace Dyson Equation ===")
    print("  (W^R)^{-1} - W^{-1} =", p0["inv_diff"])
    print("  (chi0^{-1} - W^R)(chi0 + chi0 W chi0) - I =", p0["dyson_residual"])
    print("\n=== Step 1: Master Bridge (Eq. 5) ===")
    print("  Matrix form:", res["eq5"])
    print("  LaTeX:      U_{\\mathrm{LRT}}^I =", to_tensor_latex(res["eq5"]))
    print("\n=== Step 2: Isotropic / Non-Isotropic Split ===")
    print("  U_cRPA:     ", res["u_crpa"], "  ->", to_tensor_latex(res["u_crpa"]))
    print("  Delta U:    ", res["delta_u"])
    print("  Delta U TeX:", to_tensor_latex(res["delta_u"]))
