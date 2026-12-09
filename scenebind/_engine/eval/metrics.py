#!/usr/bin/env python3
"""Reusable evaluation metrics for spatial binding models.

Slot-level scoring is delegated to SlotMatcher (eval/slot_matcher.py).
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieval_at_k(sim_mat, ks=(1, 5, 10)):
    """Compute R@K from [N, N] similarity matrix (diagonal = GT)."""
    N = sim_mat.shape[0]
    gt = torch.arange(N)
    m = {}
    for k in ks:
        m[k] = (
            (sim_mat.argsort(1, descending=True)[:, :k] == gt.unsqueeze(1))
            .any(1)
            .float()
            .mean()
            .item()
        )
    return m


# ---------------------------------------------------------------------------
# Spatial embedding quality
# ---------------------------------------------------------------------------


def ordinal_silhouette_score(embeddings, labels, adj_tol=1):
    """Ordinal silhouette: only considers non-adjacent classes as 'other'."""
    if isinstance(embeddings, torch.Tensor):
        emb_np = embeddings.cpu().numpy()
    else:
        emb_np = np.asarray(embeddings)
    labels_np = np.asarray(labels)
    emb_np = emb_np / (np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8)
    unique = np.unique(labels_np)
    ce = {l: emb_np[labels_np == l] for l in unique}
    vals = []
    for i in range(len(labels_np)):
        own = labels_np[i]
        same = ce[own]
        ds = np.linalg.norm(same - emb_np[i], axis=1)
        a_i = np.mean(ds[ds > 0]) if len(same) > 1 else 0.0
        b_i = float("inf")
        for o in unique:
            if abs(o - own) <= adj_tol:
                continue
            if len(ce[o]) > 0:
                b_i = min(b_i, np.mean(np.linalg.norm(ce[o] - emb_np[i], axis=1)))
        if b_i == float("inf"):
            continue
        vals.append((b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0)
    return float(np.mean(vals)) if vals else 0.0


def cluster_acc(embeddings, labels, n_clusters):
    """KMeans clustering accuracy via Hungarian assignment."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score

    if isinstance(embeddings, torch.Tensor):
        emb_np = embeddings.cpu().numpy()
    else:
        emb_np = np.asarray(embeddings)
    labels_np = np.asarray(labels)
    emb_np = emb_np / (np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8)
    unique = np.unique(labels_np)
    if len(emb_np) < n_clusters or len(unique) < 2:
        return 0.0
    l2i = {l: i for i, l in enumerate(unique)}
    preds = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(
        emb_np
    )
    cont = np.zeros((len(unique), n_clusters))
    for i in range(len(labels_np)):
        cont[l2i[labels_np[i]], preds[i]] += 1
    if len(unique) <= n_clusters:
        ri, ci = linear_sum_assignment(-cont)
        c2l = {ci[j]: unique[ri[j]] for j in range(len(ri))}
    else:
        ri, ci = linear_sum_assignment(-cont.T)
        c2l = {ci[j]: unique[ri[j]] for j in range(len(ri))}
    return float(accuracy_score(labels_np, [c2l.get(p, -1) for p in preds]))


# ---------------------------------------------------------------------------
# mAP
# ---------------------------------------------------------------------------


def compute_ap(scores, labels):
    """Average Precision for a single query."""
    sorted_idx = np.argsort(-scores)
    labels = np.array(labels)[sorted_idx]
    n_pos = labels.sum()
    if n_pos == 0:
        return 0.0
    tp_cum = np.cumsum(labels)
    precision_at_k = tp_cum / np.arange(1, len(labels) + 1)
    return (precision_at_k * labels).sum() / n_pos
