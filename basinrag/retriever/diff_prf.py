"""Directional Posterior Feedback Fusion (DIFF) for training-free dense PRF.

Implements Algorithm 1 from Tu et al. (arXiv:2610.29464v1): converts top-K
feedback vectors into orthogonal tangent-space directional constraints,
calibrates item quality via robust MAD normalization and set-level SNR
confidence, solves the O(K^2 D + K^3) closed-form SPD system, and rotates the
query along the unit hypersphere without calling an LLM.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

DIFF_DEFAULT_K = 5
DIFF_DEFAULT_LAMBDA = 1.0
DIFF_DEFAULT_THETA_UP = math.pi / 12.0


def diff_reformulate(
    query_emb: np.ndarray,
    feedback_embs: Sequence[np.ndarray],
    *,
    lam: float = DIFF_DEFAULT_LAMBDA,
    theta_up: float = DIFF_DEFAULT_THETA_UP,
    eps: float = 1e-8,
) -> np.ndarray:
    """Reformulate an L2-normalized query vector using directional feedback.

    Returns ``query_emb`` (normalized float32) unchanged when fewer than two
    informative non-collinear feedback vectors are available or if the
    posterior update is degenerate.
    """
    q_raw = np.asarray(query_emb, dtype=np.float64).reshape(-1)
    if q_raw.size == 0:
        return np.asarray(query_emb, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_raw))
    if not np.isfinite(q_norm) or q_norm <= eps:
        return np.asarray(query_emb, dtype=np.float32)
    q = q_raw / q_norm
    q_out = q.astype(np.float32)

    if not feedback_embs or lam <= 0.0 or theta_up <= 0.0:
        return q_out

    sims: list[float] = []
    dirs: list[np.ndarray] = []
    mags: list[float] = []
    for raw_fb in feedback_embs:
        fb = np.asarray(raw_fb, dtype=np.float64).reshape(-1)
        if fb.shape != q.shape:
            continue
        fb_norm = float(np.linalg.norm(fb))
        if not np.isfinite(fb_norm) or fb_norm <= eps:
            continue
        f_unit = fb / fb_norm
        s_i = float(np.dot(q, f_unit))
        r_i = f_unit - s_i * q
        ell_i = float(np.linalg.norm(r_i))
        if not np.isfinite(ell_i) or ell_i <= eps:
            continue
        sims.append(s_i)
        dirs.append(r_i / ell_i)
        mags.append(ell_i)

    k = len(dirs)
    if k < 2:
        return q_out

    s_arr = np.asarray(sims, dtype=np.float64)
    ell = np.asarray(mags, dtype=np.float64)
    U = np.stack(dirs, axis=0)  # (K, D)

    # Hierarchical local quality via robust median / MAD normalization.
    med = float(np.median(s_arr))
    mad = float(np.median(np.abs(s_arr - med)))
    if mad > eps:
        z = np.clip((s_arr - med) / (1.4826 * mad), -20.0, 20.0)
    else:
        z = np.zeros_like(s_arr)
    a = 1.0 / (1.0 + np.exp(-z))

    # Set-level directional coherence and SNR confidence (Alg. 1 line 10).
    E = U * ell[:, None]
    mu = np.mean(E, axis=0)
    signal_power = float(np.dot(mu, mu))
    dispersion = float(np.mean(np.sum((E - mu) ** 2, axis=1)))
    denom = signal_power + (dispersion / k) + eps
    g_geo = signal_power / denom if denom > 0.0 else 0.0
    g = float(g_geo * np.mean(a))
    if not np.isfinite(g) or g <= eps:
        return q_out
    tau = g * a

    # Closed-form KxK posterior solve: (lam * I_K + W U U^T W) y = W ell.
    w = np.sqrt(np.maximum(tau, 0.0))
    A = U * w[:, None]
    gram_weighted = float(lam) * np.eye(k, dtype=np.float64) + (A @ A.T)
    rhs = w * ell
    try:
        y = np.linalg.solve(gram_weighted, rhs)
    except np.linalg.LinAlgError:
        return q_out

    delta = A.T @ y
    delta_norm = float(np.linalg.norm(delta))
    if not np.isfinite(delta_norm) or delta_norm <= eps:
        return q_out

    phi = min(delta_norm, g * float(theta_up))
    q_new = math.cos(phi) * q + math.sin(phi) * (delta / delta_norm)
    q_new_norm = float(np.linalg.norm(q_new))
    if not np.isfinite(q_new_norm) or q_new_norm <= eps:
        return q_out
    return (q_new / q_new_norm).astype(np.float32)
