"""CLI entry point: `python -m crpa_lrt_formalization`."""

from __future__ import annotations

from . import BridgeSymbols, derive_bridge, derive_dyson_from_crpa, to_tensor_latex


def main() -> None:
    sym = BridgeSymbols()
    p0 = derive_dyson_from_crpa(sym)
    res = derive_bridge(sym)
    if p0["dyson_residual"] != 0:
        raise RuntimeError("Subspace Dyson residual is nonzero.")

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


if __name__ == "__main__":
    main()
