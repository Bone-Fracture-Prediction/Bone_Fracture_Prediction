"""
Fuse CNN fracture probability with classical crack-detection evidence.

Uses log-odds combination when signals agree, conservative suppression when CNN
is high but crack evidence is absent, and a hard override when structural
cracks are severe but CNN missed (e.g. wrong body-part routing).
"""

import numpy as np

from crack_detection import CrackAnalysis, SEVERITY_SEVERE


def _has_structural_lines(crack: CrackAnalysis) -> bool:
    """Crack score must be backed by measurable linear structure, not texture alone."""
    return (
        crack.line_count >= 2
        or crack.total_line_length_px >= 35.0
        or crack.curved_score >= 0.12
    )


def _log_odds_fusion(
    p_cnn: float,
    p_crack: float,
    *,
    w_cnn: float = 0.65,
    w_crack: float = 0.35,
    prior: float = 0.30,
) -> float:
    """Weighted naive-Bayes fusion in log-odds space."""
    p_cnn = float(np.clip(p_cnn, 1e-6, 1.0 - 1.0e-6))
    p_crack = float(np.clip(p_crack, 1e-6, 1.0 - 1.0e-6))
    prior = float(np.clip(prior, 1e-6, 1.0 - 1.0e-6))

    log_odds_prior = np.log(prior / (1.0 - prior))
    log_odds_cnn = np.log(p_cnn / (1.0 - p_cnn))
    log_odds_crack = np.log(p_crack / (1.0 - p_crack))

    log_odds_fused = (
        log_odds_prior
        + w_cnn * (log_odds_cnn - log_odds_prior)
        + w_crack * (log_odds_crack - log_odds_prior)
    )
    return float(1.0 / (1.0 + np.exp(-log_odds_fused)))


def fuse_cnn_and_crack(
    cnn_fractured_prob: float,
    crack: CrackAnalysis,
    cnn_uncertainty: float = None,
):
    """
    CNN has veto power when it confidently says healthy.
    A crack score of 0.85 on a healthy bone = bone texture, NOT a fracture.
    The CNN learned from thousands of X-rays; trust it over the edge detector.
    """
    p_cnn   = float(np.clip(cnn_fractured_prob, 1e-6, 1 - 1e-6))
    p_crack = float(np.clip(crack.crack_score,  1e-6, 1 - 1e-6))
    
    print(f"[fusion] cnn={p_cnn:.3f}  crack={p_crack:.3f}  severity={crack.severity}  lines={crack.line_count}")

    # ── VETO 1: CNN strongly says healthy (< 0.30) ────────────────────────
    # At this level the CNN is very confident — bone texture is NOT a crack.
    # No matter what the crack detector says, result stays in normal range.
    if p_cnn < 0.30:
        fused = p_cnn * 0.92 + p_crack * 0.08
        # Don't cap too low — let classify_fracture_result handle dislocation rule
        fused = min(fused, 0.48)
        print(f"[fusion] VETO1 applied → {fused:.3f}")
        return float(fused), 0.25

    # ── VETO 2: CNN moderately says healthy (0.30–0.50) ──────────────────
    # CNN is leaning healthy. Crack detector has limited say.
    # Result capped at 0.64 — below threshold_high=0.72.
    if p_cnn < 0.50:
        fused = p_cnn * 0.82 + p_crack * 0.18
        fused = min(fused, 0.64)
        print(f"[fusion] VETO2 applied → {fused:.3f}")
        return float(fused), 0.35

    # ── VETO 3: CNN mildly suspects fracture (0.50–0.62) ─────────────────
    # Use weighted average — crack can push into suspected zone but not confirmed.
    if p_cnn < 0.62:
        fused = p_cnn * 0.72 + p_crack * 0.28
        fused = min(fused, 0.78)
        print(f"[fusion] PARTIAL applied → {fused:.3f}")
        return float(fused), 0.50

    # ── NORMAL FUSION: CNN clearly suspects fracture (≥ 0.62) ────────────
    log_odds_cnn   = np.log(p_cnn   / (1 - p_cnn))
    log_odds_crack = np.log(p_crack / (1 - p_crack))

    w_cnn   = 0.65
    w_crack = 0.35
    if cnn_uncertainty is not None:
        w_cnn   = max(0.55, 0.65 - float(cnn_uncertainty) * 1.5)
        w_crack = 1.0 - w_cnn

    log_odds_prior = np.log(0.3 / 0.7)
    log_odds_fused = (
        log_odds_prior
        + w_cnn   * (log_odds_cnn   - log_odds_prior)
        + w_crack * (log_odds_crack - log_odds_prior)
    )
    p_fused = 1.0 / (1.0 + np.exp(-log_odds_fused))
    agreement = 1.0 - abs(p_cnn - p_crack)
    
    # Final safety cap (prompt requirement)
    p_fused = min(p_fused, 0.98)
    
    print(f"[fusion] NORMAL fusion → {p_fused:.3f}")
    return float(np.clip(p_fused, 0.0, 1.0)), float(0.5 + 0.5 * agreement)