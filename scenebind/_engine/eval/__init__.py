"""eval/ — Metrics, slot matching/NMS, evaluation, and result formatting."""

from .format import format_metrics_console, format_metrics_md, format_val_log
from .metrics import cluster_acc, compute_ap, ordinal_silhouette_score, retrieval_at_k
from .slot_matcher import default_matcher, default_nms, SlotMatcher, SlotNMS
