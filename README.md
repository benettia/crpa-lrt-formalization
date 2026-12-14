# Shift+Enter Symbolic Derivation of the cRPA–LRT Hubbard $U$ Bridge

A minimal, self-contained **SymPy + NumPy** workflow for mechanically deriving and verifying the analytical bridge between cRPA and Linear Response Theory (LRT) Hubbard $U$ parameters in Carta *et al.* ([arXiv:2505.03698](https://arxiv.org/abs/2505.03698) / PRL 2026).

---

## Quickstart

```bash
# 1. Run the Shift+Enter symbolic derivation (prints matrix forms + exact 8-index LaTeX)
python crpa_lrt_bridge.py

# 2. Run the exact rational (Q) + 8-index einsum + singular real-Wannier test suite
pytest test_bridge.py -v

# 3. Or open the interactive Shift+Enter notebook
jupyter notebook derive_bridge.ipynb
```

Only `sympy`, `numpy`, and `pytest` are required.

---

## Answering the Core Question: *What is the right CAS / formalism, and what are its limits?*

### 1. Why naive SymPy or Cadabra struggles
Working directly in 4-index / 8-index Einstein notation fails for a structural reason: the derivation mixes **abstract multi-index contractions** (`zzpo`, `opqs`, `sqtt`), **bi-diagonal coarse-graining** ($\sum_{i,j} (\chi)_{iijj}^{IIJJ}$), and **symbolic inverses of mixed-rank objects** ($(\chi_0^{\mathcal{D}})^{-1}$ on 4-index pair space vs. $\tilde{\chi}_0^{-1}$ on 2-index site space). Index-based CAS tools (SymPy `IndexedBase`, Cadabra2, xAct) do not know how to invert an arbitrary 4-index tensor or apply a resolvent identity across two different tensor ranks.

### 2. The fix: orbital-pair matrix reshape (right-pair reversal)
Reshape every 4-index kernel $T_{ijkl}^{IJKL}$ into a square matrix over orbital pairs with the **right index pair reversed**:
$$M_{(I i, J j),\,(L l, K k)} \equiv T_{ijkl}^{IJKL}.$$
Then:
- Ordinary matrix multiplication reproduces every 4-index contraction in Carta *et al.* while keeping Hermitian kernels Hermitian.
- Coarse-graining becomes a linear map $\tilde{\chi} = C \chi C^\top$, and orbital averaging becomes $U_{\mathrm{cRPA}} = A W^{\mathcal{R}} A^\top$, with $C A^\top = A C^\top = I$.
- The entire 8-index derivation collapses to **3 lines of dimension-independent non-commutative algebra** that stock SymPy handles natively with zero custom rewrite loops—and lowering the result back to 8-index LaTeX (`to_tensor_latex`) is purely mechanical.

### 3. Framework comparison

| Tool / Formalism | Verdict for this class of derivations |
| :--- | :--- |
| **Python (stock non-commutative SymPy + pair-matrix reshape)** | **Best practical Shift+Enter choice.** Open-source, ~200 lines, zero custom rewrite loops, outputs exact 8-index LaTeX, and pairs directly with NumPy for exact numerical checks. |
| **Cadabra2 / Mathematica `xAct`** | Built for differential-geometry / Wick index contractions; awkward for mixed-rank symbolic matrix inverses (`chi0^{-1}` vs `chi_tilde^{-1}`) unless you first do the exact same matrix reshape. |
| **Julia (`Symbolics.jl` / `SymbolicUtils.jl`)** | Good general term-rewriting (`Metatheory.jl`), but offers no advantage over SymPy here once the problem is in matrix form. |
| **Lean 4 / Mathlib** | Right tool only if you want **machine-checked mathematical proofs** (including explicit rank/pseudoinverse hypotheses), not quick Shift+Enter scratchpad derivations. |

### 4. Honest limits of this approach
1. **You cannot "Shift+Enter from Schrödinger."** The isolated subspace $\mathcal{D}$, RPA, the cRPA screening split, and $f_{\mathrm{xc}}=0$ are physical modeling choices you must supply as axioms; the CAS derives algebraic consequences from them.
2. **Formal invertibility vs. real crystals.** Abstract non-commutative SymPy treats $\chi_0$ as formally invertible. In real solids with real Wannier orbitals, $\chi_0$ is singular on antisymmetric pairs (rank $\le N_{\mathrm{orb}}(N_{\mathrm{orb}}+1)/2$), Pauli-blocked filled/empty shells, and the charge-neutral $\mathbf{q}=\mathbf{0}$ mode. Numerically, $W^{\mathcal{R}}$ must be projected onto the active (nonzero-eigenvalue) subspace of $\chi_0$ before inverting (tested explicitly in `test_bridge.py`).

---

## Files

| File | Purpose |
| :--- | :--- |
| `crpa_lrt_bridge.py` | Self-contained symbolic derivation (Steps 0–2), 8-index LaTeX lowering, and tensor reshape / `einsum` helpers. |
| `test_bridge.py` | Deterministic `pytest` suite: symbolic identities, exact rational ($\mathbb{Q}$) zero-residual check, direct 8-index `np.einsum` check, real-Wannier singular active-subspace check, local exchange, and variational upper bound. |
| `derive_bridge.ipynb` | Clean 5-cell interactive Shift+Enter Jupyter notebook. |
| `paper/paper.pdf` | Companion 6-page physics note (+ 1p refs): constrained energy minimization, variational upper bound, ab initio pitfalls, and full 4-index cubic $\mathrm{KCuF}_3$ tests. |
