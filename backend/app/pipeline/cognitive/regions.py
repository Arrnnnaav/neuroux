"""
12 brain region definitions with fsaverage5 Destrieux atlas mappings.

TRIBE v2 outputs predictions on the fsaverage5 cortical surface mesh
(20,484 vertices: 10,242 left + 10,242 right hemisphere).

Each brain region is defined by the Destrieux (2009) parcel names that
anatomically correspond to it. At runtime, `mapper.py` loads the
fsaverage5 Destrieux annotation via nilearn and resolves these names to
vertex index arrays for fast ROI averaging.

Destrieux parcel names follow the FreeSurfer convention:
  G_ = gyrus, S_ = sulcus, Pole_ = pole
  Both hemispheres are used for each region (bilateral).

References:
  Destrieux et al. (2010) NeuroImage doi:10.1016/j.neuroimage.2010.06.010
  fsaverage5: ~10k vertices / hemisphere, 3.5mm average spacing
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class BrainRegionDef:
    id: str
    label: str
    destrieux_parcels: List[str]    # Destrieux label names for this region
    role: str
    dominant_modality: str
    description: str = ""


BRAIN_REGIONS: List[BrainRegionDef] = [
    BrainRegionDef(
        id="visual_cortex",
        label="Visual Cortex",
        destrieux_parcels=[
            "G_and_S_occipital_inf",
            "G_occipital_sup",
            "G_oc-temp_lat-fusifor",
            "Pole_occipital",
            "S_calcarine",
            "S_oc_sup_and_transversal",
            "S_occipital_ant",
        ],
        role="visual_processing",
        dominant_modality="video",
        description="Primary visual area (V1–V4). Processes edges, colour, motion, and spatial layout.",
    ),
    BrainRegionDef(
        id="prefrontal_cortex",
        label="Prefrontal Cortex",
        destrieux_parcels=[
            "G_front_inf-Opercular",
            "G_front_inf-Orbital",
            "G_front_inf-Triangul",
            "G_front_middle",
            "G_front_sup",
            "S_front_inf",
            "S_front_middle",
            "S_front_sup",
            "G_orbital",
        ],
        role="attention_decision",
        dominant_modality="video+text",
        description="Executive control hub. Drives top-down attention, decision-making, and working memory.",
    ),
    BrainRegionDef(
        id="amygdala",
        label="Amygdala",
        destrieux_parcels=[
            # Amygdala is subcortical; best cortical proxy is medial temporal/parahippocampal
            "G_oc-temp_med-Parahip",
            "S_oc-temp_med_and_Lingual",
            "G_temporal_inf",
        ],
        role="emotional_response",
        dominant_modality="audio+video",
        description="Emotional salience detector. High activation = strong emotional reaction.",
    ),
    BrainRegionDef(
        id="anterior_cingulate",
        label="Anterior Cingulate Cortex",
        destrieux_parcels=[
            "G_cingul-Post-dorsal",
            "G_cingul-Post-ventral",
            "S_cingul-marginalis",
            "G_and_S_cingul-Mid-Ant",
            "G_and_S_cingul-Mid-Post",
        ],
        role="conflict_monitoring",
        dominant_modality="text",
        description="Conflict monitor and error detection. Fires on ambiguous or cognitively demanding content.",
    ),
    BrainRegionDef(
        id="motor_cortex",
        label="Motor Cortex",
        destrieux_parcels=[
            "G_precentral",
            "S_precentral-inf-part",
            "S_precentral-sup-part",
            "G_and_S_subcentral",
        ],
        role="engagement_impulse",
        dominant_modality="video",
        description="Action preparation. Mirrors dynamic, action-rich content — drives click/swipe impulses.",
    ),
    BrainRegionDef(
        id="hippocampus",
        label="Hippocampus",
        destrieux_parcels=[
            # Hippocampus is subcortical; entorhinal/parahippocampal cortex as proxy
            "G_oc-temp_med-Parahip",
            "S_oc-temp_med_and_Lingual",
            "G_oc-temp_med-Lingual",
        ],
        role="memory_encoding",
        dominant_modality="text+audio",
        description="Memory consolidation. High activation = content is novel and likely to be remembered.",
    ),
    BrainRegionDef(
        id="nucleus_accumbens",
        label="Nucleus Accumbens",
        destrieux_parcels=[
            # Subcortical reward area; orbital/medial PFC is the best cortical proxy
            "G_orbital",
            "G_front_inf-Orbital",
            "G_and_S_transv_frontopol",
        ],
        role="reward_addiction",
        dominant_modality="audio+video",
        description="Reward anticipation and dopamine-driven compulsion. Core driver of addictive content loops.",
    ),
    BrainRegionDef(
        id="insula",
        label="Insula",
        destrieux_parcels=[
            "G_insular_short",
            "G_Ins_lg_and_S_cent_ins",
            "S_circular_insula_ant",
            "S_circular_insula_inf",
            "S_circular_insula_sup",
        ],
        role="interoception",
        dominant_modality="audio",
        description="Gut-feel and interoception. Responds to rhythm, tone, and visceral audio/visual cues.",
    ),
    BrainRegionDef(
        id="temporal_lobe",
        label="Temporal Lobe",
        destrieux_parcels=[
            "G_temporal_inf",
            "G_temporal_middle",
            "S_temporal_inf",
            "S_temporal_sup",
            "Pole_temporal",
            "S_temporal_transverse",
        ],
        role="audio_language",
        dominant_modality="audio+text",
        description="Auditory processing and semantic language comprehension. Recognises speech and music.",
    ),
    BrainRegionDef(
        id="parietal_lobe",
        label="Parietal Lobe",
        destrieux_parcels=[
            "G_pariet_inf-Angular",
            "G_pariet_inf-Supramar",
            "G_parietal_sup",
            "S_intrapariet_and_P_trans_l",
            "S_intrapariet_and_P_trans_r",
            "S_parieto_occipital",
            "S_postcentral",
        ],
        role="spatial_attention",
        dominant_modality="video",
        description="Spatial awareness and attentional spotlight. Tracks where the eye should go on screen.",
    ),
    BrainRegionDef(
        id="broca_area",
        label="Broca's Area",
        destrieux_parcels=[
            "G_front_inf-Opercular",
            "G_front_inf-Triangul",
            "S_front_inf",
        ],
        role="language_production",
        dominant_modality="text",
        description="Language production and syntax. Activated by well-structured, fluent copy.",
    ),
    BrainRegionDef(
        id="wernicke_area",
        label="Wernicke's Area",
        destrieux_parcels=[
            "G_temporal_sup",
            "S_temporal_sup",
            "G_pariet_inf-Angular",
        ],
        role="language_comprehension",
        dominant_modality="text+audio",
        description="Semantic language understanding. High activation = clear, comprehensible messaging.",
    ),
]

REGION_BY_ID = {r.id: r for r in BRAIN_REGIONS}
