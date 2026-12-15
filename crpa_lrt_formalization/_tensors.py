"""Concrete 4-index tensor <-> right-pair-reversed matrix reshape and direct Eq. 5 einsum."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def build_site_maps(orb_counts: tuple[int, ...]) -> tuple[FloatArray, FloatArray]:
    """Build the site-summing matrix C and site-averaging matrix A for given site orbital counts."""
    n_orb = sum(orb_counts)
    C = np.zeros((len(orb_counts), n_orb * n_orb), dtype=np.float64)
    A = np.zeros_like(C)
    offset = 0
    for site, n_i in enumerate(orb_counts):
        idx = np.arange(offset, offset + n_i)
        C[site, idx * n_orb + idx] = 1.0
        A[site, idx * n_orb + idx] = 1.0 / n_i
        offset += n_i
    return C, A


def to_pair_matrix(T4: FloatArray) -> FloatArray:
    """Reshape 4-index tensor T_{ijkl} -> pair matrix M[(i,j), (l,k)] (right-pair reversed)."""
    n = T4.shape[0]
    return T4.transpose(0, 1, 3, 2).reshape(n * n, n * n)


def from_pair_matrix(M: FloatArray, n_orb: int) -> FloatArray:
    """Inverse reshape: pair matrix M[(i,j), (l,k)] -> 4-index tensor T_{ijkl}."""
    return M.reshape(n_orb, n_orb, n_orb, n_orb).transpose(0, 1, 3, 2)


def direct_eq5_einsum(
    orb_counts: tuple[int, ...],
    chi0_T4: FloatArray,
    W_T4: FloatArray,
    chi_T4: FloatArray,
) -> FloatArray:
    """Evaluate Carta et al. Eq. 5 directly in 8-index form (zero matrix-reshape shortcuts)."""
    C, _ = build_site_maps(orb_counts)
    n_orb = sum(orb_counts)
    site_mask = C.reshape(len(orb_counts), n_orb, n_orb)
    chi0_t = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi0_T4, site_mask)
    chi_t = np.einsum("Iab,abcc,Jcc->IJ", site_mask, chi_T4, site_mask)
    inner = np.einsum("Zzz,zzpo,opqs,sqtt,Ttt->ZT", site_mask, chi0_T4, W_T4, chi_T4, site_mask)
    return np.linalg.inv(chi0_t) @ inner @ np.linalg.inv(chi_t)
