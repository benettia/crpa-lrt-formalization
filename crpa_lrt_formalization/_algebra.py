"""Symbolic non-commutative operator derivation of the cRPA-LRT Hubbard U bridge."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp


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
    C: sp.Symbol = sp.Symbol("C", commutative=False)  # site sum:     (C rho)_I = sum_i rho_{Ii,Ii}
    C_T: sp.Symbol = sp.Symbol("C^T", commutative=False)
    A: sp.Symbol = sp.Symbol("A", commutative=False)  # site average: (A rho)_I = (1/N^I) sum_i rho_{Ii,Ii}
    A_T: sp.Symbol = sp.Symbol("A^T", commutative=False)


def derive_dyson_from_crpa(s: BridgeSymbols) -> dict[str, sp.Expr]:
    """Step 0: Derive the isolated-subspace Dyson equation W^R = chi0^{-1} - chi^{-1}."""
    # Axioms: (W^R)^{-1} = V^{-1} - P^R  and  W^{-1} = V^{-1} - (chi0 + P^R)
    inv_diff = sp.expand((s.V**-1 - s.P_R) - (s.V**-1 - s.chi0 - s.P_R))  # = chi0
    two_step_W = s.W_R * inv_diff * s.W_full  # = W - W^R

    # Verify (chi0^{-1} - W^R)(chi0 + chi0 W chi0) == 1 using W^R chi0 W = W - W^R
    lhs = sp.expand((s.chi0**-1 - s.W_R) * (s.chi0 + s.chi0 * s.W_full * s.chi0))
    residual = sp.expand((lhs - 1).subs(two_step_W, s.W_full - s.W_R))
    return {"inv_diff": inv_diff, "two_step_W": two_step_W, "dyson_residual": residual}


def derive_bridge(s: BridgeSymbols, *, include_xc: bool = False) -> dict[str, sp.Expr]:
    """Steps 1 & 2: Mechanically derive Eq. 5 and U_LRT = U_cRPA + Delta U from the axioms."""
    K = s.W_R + s.f_xc if include_xc else s.W_R

    # Step 1 (Master Bridge, Eq. 5): start from U_LRT = chi0_t^{-1} - chi_t^{-1}
    u_lrt = s.chi0_t**-1 - s.chi_t**-1
    resolvent = s.chi0_t**-1 * (s.chi_t - s.chi0_t) * s.chi_t**-1
    if sp.expand(resolvent - u_lrt) != 0:
        raise ValueError("Resolvent identity check failed.")

    # Apply coarse-graining (chi_t - chi0_t = C(chi - chi0)C^T) and Dyson (chi - chi0 = chi0 K chi)
    eq5 = resolvent.xreplace({s.chi_t - s.chi0_t: s.C * (s.chi - s.chi0) * s.C_T}).xreplace(
        {s.chi - s.chi0: s.chi0 * K * s.chi}
    )

    # Step 2 (Isotropic / non-isotropic split): chi0 = A^T chi0_t A + dchi0, chi = A^T chi_t A + dchi
    full_decomp = (
        eq5.subs({s.chi0: s.A_T * s.chi0_t * s.A + s.dchi0, s.chi: s.A_T * s.chi_t * s.A + s.dchi})
        .expand()
        .subs({s.C * s.A_T: 1, s.A * s.C_T: 1})
    )

    terms = sp.Add.make_args(full_decomp)
    u_crpa = sp.Add(*(t for t in terms if s.dchi0 not in t.free_symbols and s.dchi not in t.free_symbols))
    delta_u = sp.Add(*(t for t in terms if s.dchi0 in t.free_symbols or s.dchi in t.free_symbols))
    return {"eq5": eq5, "u_crpa": u_crpa, "delta_u": delta_u, "full_decomp": full_decomp}
