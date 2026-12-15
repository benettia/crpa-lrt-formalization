"""Functorial lowering from pair-space operator products to 8-index Einstein LaTeX."""

from __future__ import annotations

import sympy as sp

_KERNEL_TEX: dict[str, str] = {
    "chi0": r"\chi_0^{\mathcal{D}}",
    "chi": r"\chi^{\mathcal{D}}",
    "dchi0": r"\delta\chi_0^{\mathcal{D}}",
    "dchi": r"\delta\chi^{\mathcal{D}}",
    "W_R": r"W^{\mathcal{R}}",
    "f_xc": r"f_{\mathrm{xc}}^{\mathcal{D}}",
}

_CHI0_T_INV = sp.Symbol("chi0_tilde", commutative=False) ** -1
_CHI_T_INV = sp.Symbol("chi_tilde", commutative=False) ** -1


def _lower_term(term: sp.Expr, left_site: str, right_site: str) -> str:
    """Lower a single operator product (site -> pairs -> site) into Carta et al. index notation."""
    factors = list(sp.Mul.make_args(term))
    prefactors: list[str] = []
    pieces: list[str] = []
    summed_sites: list[str] = []
    summed_orbs: list[str] = []

    # Left boundary: either (chi0_tilde^{-1}, C) or A
    if factors[0] == _CHI0_T_INV:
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
    if kernels[-1] == _CHI_T_INV:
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
    for (s_a, o_a), (s_b, o_b) in internal:
        summed_sites.extend([s_a, s_b])
        summed_orbs.extend([o_a, o_b])

    bonds = [left_bond, *internal, right_bond]
    for kernel, ((s1, o1), (s2, o2)), ((s4, o4), (s3, o3)) in zip(
        kernels, bonds[:-1], bonds[1:], strict=True
    ):
        if not isinstance(kernel, sp.Symbol):
            raise TypeError(f"Expected kernel Symbol, got {type(kernel).__name__}")
        pieces.append(rf"({_KERNEL_TEX[kernel.name]})_{{{o1}{o2}{o3}{o4}}}^{{{s1}{s2}{s3}{s4}}}")
    pieces.extend(right_inv)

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
