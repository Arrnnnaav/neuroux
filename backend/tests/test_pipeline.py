import numpy as np
import pytest

from app.pipeline.cognitive.mapper import map_cortical_to_activations
from app.pipeline.cognitive.scorer import compute_ux_scores
from app.pipeline.model.base import CORTICAL_VERTICES
from app.pipeline.model.tribe_v2 import TribeV2Backend


def test_mapper_returns_12_regions():
    rng = np.random.default_rng(42)
    cort = rng.normal(0, 1, CORTICAL_VERTICES).astype(np.float32)
    act = map_cortical_to_activations(cort)
    assert len(act) == 12
    assert all(0.0 <= v <= 1.0 for v in act.values())


def test_scorer_bounds():
    act = {f"r{i}": 0.5 for i in range(12)}
    # Use real region keys
    real_keys = [
        "visual_cortex","prefrontal_cortex","amygdala","anterior_cingulate","motor_cortex",
        "hippocampus","nucleus_accumbens","insula","temporal_lobe","parietal_lobe",
        "broca_area","wernicke_area",
    ]
    act = {k: 0.5 for k in real_keys}
    s = compute_ux_scores(act)
    for metric in ("attention_score","engagement_score","cognitive_load","memorability_score","addiction_score","overall_neuro_score"):
        assert 0.0 <= getattr(s, metric) <= 100.0
    assert -1.0 <= s.emotional_valence <= 1.0


def test_stub_deterministic(tmp_path):
    f = tmp_path / "hello.txt"
    f.write_bytes(b"hello world")
    b1 = TribeV2Backend()
    b2 = TribeV2Backend()
    b1.load(str(tmp_path))  # no weights -> stub
    b2.load(str(tmp_path))
    a = b1.predict_text(str(f))
    b = b2.predict_text(str(f))
    assert a.shape == (CORTICAL_VERTICES,)
    np.testing.assert_allclose(a, b)
