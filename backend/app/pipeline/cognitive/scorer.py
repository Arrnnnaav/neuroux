"""
UX Scorer.

Converts 12 brain-region activations into interpretable UX metrics.
All output scores are in [0, 100] except emotional_valence which is [-1, 1].
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict


@dataclass
class UXScores:
    attention_score: float       # 0–100  (higher = more attention-grabbing)
    engagement_score: float      # 0–100  (higher = more engaging / compelling)
    cognitive_load: float        # 0–100  (lower is usually better for UX)
    emotional_valence: float     # -1–1   (positive = pleasant, negative = tense/aversive)
    memorability_score: float    # 0–100  (higher = more memorable)
    addiction_score: float       # 0–100  (higher = stronger compulsion / viral potential)
    overall_neuro_score: float   # 0–100  (weighted composite)


def compute_ux_scores(activations: Dict[str, float]) -> UXScores:
    """
    Args:
        activations: region_id → activation in [0, 1]
    Returns:
        UXScores dataclass
    """
    def a(region_id: str) -> float:
        return activations.get(region_id, 0.5)

    # ── Individual metric formulas ────────────────────────────────────────────
    # Reweighted to amplify the rage-vs-sadness axis: motor cortex tracks
    # arousal/action cleanly, amygdala fires for any negative emotion (so
    # carries less discriminative power between rage and sadness), and
    # nucleus accumbens captures reward-vs-withdrawal.

    # Attention: prefrontal (top-down control), ACC (conflict/salience),
    # parietal (spatial spotlight)
    attention = _weighted([
        (a("prefrontal_cortex"), 0.45),
        (a("anterior_cingulate"), 0.30),
        (a("parietal_lobe"), 0.25),
    ])

    # Engagement: arousal-driven. Motor weighted heaviest because it cleanly
    # separates high-arousal (rage, excitement) from low-arousal (sadness,
    # boredom). Amygdala deweighted: it fires for any salient negative
    # stimulus and is the main reason rage/sadness used to tie.
    engagement = _weighted([
        (a("motor_cortex"), 0.55),
        (a("nucleus_accumbens"), 0.35),
        (a("amygdala"), 0.10),
    ])

    # Cognitive load: inverse of prefrontal capacity, plus ACC conflict.
    cognitive_load = _weighted([
        (1.0 - a("prefrontal_cortex"), 0.50),
        (a("anterior_cingulate"), 0.30),
        (1.0 - a("wernicke_area"), 0.20),
    ])

    # Emotional valence: pleasure (NAcc) minus threat (amygdala), with insula
    # nudging based on visceral intensity. NAcc-amygdala difference is the
    # cleanest neural valence proxy and separates approach from avoidance.
    raw_valence = (
        a("nucleus_accumbens") * 0.50
        - a("amygdala") * 0.30
        + a("insula") * 0.20
    )
    # raw_valence ∈ roughly [-0.30, 0.70]; centre at 0.20, scale to [-1, 1].
    emotional_valence = round(float(max(-1.0, min(1.0, (raw_valence - 0.20) * 4.0))), 4)

    # Memorability: hippocampus (encoding) + temporal lobe (semantic binding)
    memorability = _weighted([
        (a("hippocampus"), 0.60),
        (a("temporal_lobe"), 0.40),
    ])

    # Addiction / compulsion: reward (NAcc) + action drive (motor) + urgency
    # (amygdala). Adding motor pulls high-arousal content (rage) above
    # low-arousal content (sadness) for the same threat level.
    addiction = _weighted([
        (a("nucleus_accumbens"), 0.55),
        (a("motor_cortex"), 0.30),
        (a("amygdala"), 0.15),
    ])

    # Stretch each [0,1] metric away from the 0.5 baseline so small region
    # differences become visible point-deltas. Gain 2.0 maps 0.45→0.40 and
    # 0.55→0.60 — a 2pt input gap becomes 4pt output.
    attention = _gain(attention) * 100
    engagement = _gain(engagement) * 100
    cognitive_load = _gain(cognitive_load) * 100
    memorability = _gain(memorability) * 100
    addiction = _gain(addiction) * 100

    # Overall NeuroUX score: balanced composite (no extra gain — already
    # composed from gained metrics).
    overall = _weighted([
        (attention / 100, 0.25),
        (engagement / 100, 0.25),
        ((100 - cognitive_load) / 100, 0.15),
        ((emotional_valence + 1) / 2, 0.10),
        (memorability / 100, 0.15),
        (addiction / 100, 0.10),
    ]) * 100

    return UXScores(
        attention_score=round(attention, 1),
        engagement_score=round(engagement, 1),
        cognitive_load=round(cognitive_load, 1),
        emotional_valence=emotional_valence,
        memorability_score=round(memorability, 1),
        addiction_score=round(addiction, 1),
        overall_neuro_score=round(overall, 1),
    )


def _weighted(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted average; weights need not sum to 1 (normalised internally)."""
    total_weight = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / (total_weight + 1e-9)


def _gain(value: float, gain: float = 2.0) -> float:
    """Stretch a [0,1] value away from 0.5 by `gain`, clamped back to [0,1]."""
    return max(0.0, min(1.0, (value - 0.5) * gain + 0.5))
