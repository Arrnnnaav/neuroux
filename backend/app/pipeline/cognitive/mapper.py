"""
Cognitive Mapper — cortical activation → brain region signals.

Takes the (20,484,) z-scored cortical activation map produced by TRIBE v2
and maps it to per-region activation scores in [0, 1] by:

  1. Loading the Destrieux (2009) atlas on the fsaverage5 surface via nilearn
     (downloaded once, then cached by nilearn in ~/nilearn_data/).
  2. For each of our 12 brain regions, averaging the cortical activation
     values across all vertices belonging to the region's Destrieux parcels.
  3. Passing the average through a scaled sigmoid to produce a score in (0,1).

This replaces the previous heuristic embedding-slice approach and uses real
neuroanatomical parcel definitions grounded in the Destrieux atlas.
"""
from __future__ import annotations
import logging
from functools import lru_cache
from typing import Dict

import numpy as np

from app.pipeline.cognitive.regions import BRAIN_REGIONS

logger = logging.getLogger(__name__)

# fsaverage5: 10,242 vertices per hemisphere
_N_VERTICES_PER_HEMI = 10242
_N_VERTICES_TOTAL = 20484


@lru_cache(maxsize=1)
def _load_destrieux_masks() -> Dict[str, np.ndarray]:
    """
    Load Destrieux atlas on fsaverage5 and return a dict mapping each
    Destrieux parcel name → boolean vertex mask (shape: (20484,)).

    Results are cached after the first call (nilearn caches the download).
    """
    try:
        from nilearn import datasets
        destrieux = datasets.fetch_atlas_surf_destrieux(
            data_dir=None, verbose=0
        )
        labels_left  = destrieux["map_left"]   # (10242,) int — Destrieux label per vertex
        labels_right = destrieux["map_right"]  # (10242,) int
        parcel_names = [name.decode() if isinstance(name, bytes) else name
                        for name in destrieux["labels"]]

        # Concatenate left + right into a single (20484,) array
        all_labels = np.concatenate([labels_left, labels_right])

        masks: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(parcel_names):
            clean = name.removeprefix("lh.").removeprefix("rh.").strip()
            mask = (all_labels == idx)
            if clean in masks:
                masks[clean] = masks[clean] | mask
            else:
                masks[clean] = mask

        logger.info(
            "Destrieux atlas loaded: %d parcels, %d vertices",
            len(masks), _N_VERTICES_TOTAL,
        )
        return masks

    except Exception as exc:
        logger.warning(
            "Could not load Destrieux atlas (%s). "
            "Falling back to uniform vertex splitting per region.", exc
        )
        return _fallback_masks()


def _fallback_masks() -> Dict[str, np.ndarray]:
    """
    Emergency fallback: split vertices evenly across regions.
    Used when nilearn / atlas download is unavailable.
    """
    n_regions = len(BRAIN_REGIONS)
    chunk = _N_VERTICES_TOTAL // n_regions
    masks = {}
    for i, region in enumerate(BRAIN_REGIONS):
        mask = np.zeros(_N_VERTICES_TOTAL, dtype=bool)
        mask[i * chunk: (i + 1) * chunk] = True
        masks[region.id] = mask
    return masks


@lru_cache(maxsize=1)
def _build_region_masks() -> Dict[str, np.ndarray]:
    """
    Combine Destrieux parcel masks into per-region masks for our 12 regions.
    Result is cached permanently for the lifetime of the process.
    """
    destrieux_masks = _load_destrieux_masks()
    region_masks: Dict[str, np.ndarray] = {}

    for region in BRAIN_REGIONS:
        combined = np.zeros(_N_VERTICES_TOTAL, dtype=bool)
        matched = 0
        for parcel_name in region.destrieux_parcels:
            if parcel_name in destrieux_masks:
                combined |= destrieux_masks[parcel_name]
                matched += 1
            else:
                # Try partial match (some nilearn versions strip hemisphere prefix)
                for key in destrieux_masks:
                    if parcel_name in key or key in parcel_name:
                        combined |= destrieux_masks[key]
                        matched += 1
                        break

        if not combined.any():
            logger.warning(
                "Region '%s': no Destrieux parcels matched (%s). "
                "Using fallback vertex range.",
                region.id, region.destrieux_parcels,
            )
            # Fallback: use a small slice near the region index
            idx = list(r.id for r in BRAIN_REGIONS).index(region.id)
            chunk = _N_VERTICES_TOTAL // len(BRAIN_REGIONS)
            combined[idx * chunk: (idx + 1) * chunk] = True

        region_masks[region.id] = combined
        logger.debug(
            "Region '%s': %d vertices from %d/%d parcels",
            region.id, combined.sum(), matched, len(region.destrieux_parcels),
        )

    return region_masks


def _sigmoid(x: float, scale: float = 2.0) -> float:
    """Scaled sigmoid mapping any real → (0, 1)."""
    return float(1.0 / (1.0 + np.exp(-scale * float(x))))


def map_cortical_to_activations(cortical_map: np.ndarray) -> Dict[str, float]:
    """
    Map a TRIBE v2 cortical activation map to 12 brain region scores.

    Args:
        cortical_map: float32 array of shape (20484,). The orchestrator passes
                      the raw mean+std fingerprint (not globally z-scored), so
                      absolute magnitude differences between inputs survive.
    Returns:
        dict mapping region_id → activation score in [0, 1].

    Strategy: per-ROI averaging followed by *cross-ROI* z-score. Averaging
    1000+ vertices crushes intra-ROI variance, so two different inputs can
    produce ROI means that differ only at the 3rd–4th decimal. Z-scoring
    across the 12 ROIs amplifies whichever regions stand out *for this
    input* into a clear ranking. Sigmoid then spreads that ranking into
    visible [0.15, 0.85] activation scores.
    """
    if cortical_map.shape[0] != _N_VERTICES_TOTAL:
        padded = np.zeros(_N_VERTICES_TOTAL, dtype=np.float32)
        n = min(cortical_map.shape[0], _N_VERTICES_TOTAL)
        padded[:n] = cortical_map[:n]
        cortical_map = padded

    region_masks = _build_region_masks()
    region_ids: list[str] = []
    roi_means: list[float] = []
    for region in BRAIN_REGIONS:
        mask = region_masks[region.id]
        roi_values = cortical_map[mask].astype(np.float64)
        region_ids.append(region.id)
        roi_means.append(float(roi_values.mean()) if roi_values.size else 0.0)

    means_arr = np.array(roi_means, dtype=np.float64)
    centered = means_arr - means_arr.mean()
    spread = means_arr.std() + 1e-9
    z = centered / spread  # cross-ROI z-scores, mean 0 std 1 across 12 regions

    activations: Dict[str, float] = {}
    for rid, zi in zip(region_ids, z):
        activations[rid] = round(_sigmoid(float(zi), scale=1.2), 4)
    return activations
