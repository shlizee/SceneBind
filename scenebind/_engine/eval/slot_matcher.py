#!/usr/bin/env python3
"""SlotMatcher + SlotNMS — reusable slot matching and filtering policies.

Shared across train, eval, and visualize. Edit policy here → affects everything.

SlotMatcher:
    Scoring: "sem_gated" (SEM gates, combined_sim scores) or "confidence_weighted" (legacy)
    Fusion:  adaptive norm_fuse(clip_mat, slot_mat) with configurable fuse_weight
    Pre-filter: topk clip candidates (set topk<=0 to disable)

SlotNMS:
    Configurable conf_thresh and sem_thresh for slot suppression.
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def _norm_fuse(clip_mat, slot_mat, w=0.5):
    """Adaptively fuse CLIP and slot retrieval matrices.

    Min-max normalizes each matrix to [0, 1] independently so that
    scores are comparable regardless of scale. Then blends:
        fused = w * norm(clip) + (1-w) * norm(slot)
    """

    def _minmax(m):
        lo, hi = m.min(), m.max()
        return torch.zeros_like(m) if hi - lo < 1e-8 else (m - lo) / (hi - lo)

    return w * _minmax(clip_mat) + (1.0 - w) * _minmax(slot_mat)


class SlotNMS:
    """Configurable Non-Maximum Suppression for slots.

    Args:
        conf_thresh: minimum sigmoid(confidence) to consider a slot (default 0.05)
        sem_thresh:  semantic cosine similarity above which suppression is considered (default 0.7)
    """

    def __init__(self, conf_thresh=0.05, sem_thresh=0.7):
        self.conf_thresh = conf_thresh
        self.sem_thresh = sem_thresh

    def __call__(
        self, slot_embs, slot_conf, azi_logits=None, elev_logits=None, dist_logits=None
    ):
        dev = slot_embs.device
        conf_sig = torch.sigmoid(slot_conf.float())
        cand = (conf_sig > self.conf_thresh).nonzero(as_tuple=True)[0]
        if len(cand) == 0:
            return conf_sig.argmax(dim=0, keepdim=True)
        order = conf_sig[cand].argsort(descending=True)
        cand = cand[order]
        embs = F.normalize(slot_embs[cand].float(), dim=-1)
        sem_sim = embs @ embs.T
        has_spa = all(x is not None for x in [azi_logits, elev_logits, dist_logits])
        if has_spa:
            p_azi = azi_logits[cand].argmax(-1)
            p_elev = elev_logits[cand].argmax(-1)
            p_dist = dist_logits[cand].argmax(-1)
        kept, suppressed = [], set()
        for i in range(len(cand)):
            if i in suppressed:
                continue
            kept.append(cand[i].item())
            for j in range(i + 1, len(cand)):
                if j in suppressed or sem_sim[i, j] <= self.sem_thresh:
                    continue
                if has_spa:
                    if (
                        p_azi[i] == p_azi[j]
                        and p_elev[i] == p_elev[j]
                        and p_dist[i] == p_dist[j]
                    ):
                        suppressed.add(j)
                else:
                    suppressed.add(j)
        return torch.tensor(kept, dtype=torch.long, device=dev)


class SlotMatcher:
    """Configurable slot matching policy for retrieval scoring.

    Args:
        mode:         "sem_gated" or "confidence_weighted"
        sem_weight:   weight for semantic sim in combined score (default 0.5)
        sem_thresh:   semantic sim threshold for sem_gated mode (default 0.7)
        fuse_weight:  adaptive norm-fuse weight: fused = w*norm(clip) + (1-w)*norm(slot).
                      Only used for A↔V. For T↔A/V set to 0. (default 0.5)
        topk:         top-K clip candidates for pre-filtering. Set <=0 to disable. (default 50)
    """

    def __init__(
        self,
        mode="sem_gated",
        sem_weight=0.5,
        sem_thresh=0.7,
        sem_temp=0.07,
        fuse_weight=0.5,
        topk=50,
    ):
        assert mode in ("sem_gated", "confidence_weighted")
        self.mode = mode
        self.sem_weight = sem_weight
        self.sem_thresh = sem_thresh
        self.sem_temp = sem_temp
        self.fuse_weight = fuse_weight
        self.topk = topk

    def score_pair(
        self, q_emb, q_azi, q_elev, q_dist, q_conf, c_emb, c_azi, c_elev, c_dist, c_conf
    ):
        """Score a single (query_slots, candidate_slots) pair."""
        nq, nc = q_emb.shape[0], c_emb.shape[0]
        if nq == 0 or nc == 0:
            return 0.0
        sem = q_emb @ c_emb.T
        spa = ((q_azi @ c_azi.T) + (q_elev @ c_elev.T) + (q_dist @ c_dist.T)) / 3.0
        combined = self.sem_weight * sem + (1.0 - self.sem_weight) * spa
        if self.mode == "sem_gated":
            return self._score_sem_gated(sem, combined)
        else:
            return self._score_confidence_weighted(sem, spa, q_conf, c_conf, nq, nc)

    def _score_sem_gated(self, sem, combined):
        """Soft-weighted slot scoring with sigmoid validity weighting.

        s_i = combined[i] (0.5*sem + 0.5*spa from caller)
        w_i = sigmoid((sem_i - thresh) / temp) ^ 2  (soft validity)
        S = sum(w_i * s_i) / (sum(w_i) + eps)        (weighted avg)
        C = (1/K) * sum(w_i)                          (match confidence)
        score = S * C
        """
        ri, ci = linear_sum_assignment((-combined).cpu().numpy())
        if len(ri) == 0:
            return 0.0
        K = len(ri)
        pair_sem = sem[ri, ci]
        pair_score = combined[ri, ci]
        w = torch.sigmoid((pair_sem - self.sem_thresh) / self.sem_temp) ** 2
        w_sum = w.sum().clamp(min=1e-8)
        S = (w * pair_score).sum() / w_sum
        C = w_sum / K
        return (S * C).item()

    def _score_confidence_weighted(self, sem, spa, q_conf, c_conf, nq, nc):
        max_n = max(nq, nc)
        if nq < max_n:
            pad = max_n - nq
            sem = torch.cat([sem, torch.zeros(pad, sem.shape[1])], 0)
            spa = torch.cat([spa, torch.zeros(pad, spa.shape[1])], 0)
            q_conf = torch.cat([q_conf, q_conf.mean().expand(pad)], 0)
        if nc < max_n:
            pad = max_n - nc
            sem = torch.cat([sem, torch.zeros(sem.shape[0], pad)], 1)
            spa = torch.cat([spa, torch.zeros(spa.shape[0], pad)], 1)
            c_conf = torch.cat([c_conf, c_conf.mean().expand(pad)], 0)
        score = (0.5 * (sem + spa)) * (q_conf[:, None] * c_conf[None, :])
        ri, ci = linear_sum_assignment((-score).cpu().numpy())
        if len(ri) == 0:
            return 0.0
        weights = q_conf[ri] * c_conf[ci]
        per_pair = 0.5 * (sem[ri, ci] + spa[ri, ci])
        return ((weights * per_pair).sum() / weights.sum().clamp(min=1e-8)).item()

    def score_matrix(self, all_q, all_c, clip_sim=None):
        """Build [N, M] slot score matrix. Uses self.topk for clip pre-filtering."""
        q_embs, q_azi, q_elev, q_dist, q_confs = all_q
        c_embs, c_azi, c_elev, c_dist, c_confs = all_c
        N, M = len(q_embs), len(c_embs)
        if N == 0 or M == 0:
            return torch.zeros(max(N, 1), max(M, 1))
        use_topk = self.topk > 0 and clip_sim is not None
        topk = max(1, min(self.topk, M)) if use_topk else M
        ssim = torch.full((N, M), float("-inf"))
        for i in range(N):
            if q_embs[i] is None or q_embs[i].shape[0] == 0:
                ssim[i, :] = 0.0
                continue
            if use_topk and i < clip_sim.shape[0]:
                cands = torch.topk(clip_sim[i], k=topk, dim=0).indices.tolist()
            else:
                cands = list(range(M))
            for j in cands:
                if c_embs[j] is None or c_embs[j].shape[0] == 0:
                    ssim[i, j] = 0.0
                    continue
                ssim[i, j] = self.score_pair(
                    q_embs[i],
                    q_azi[i],
                    q_elev[i],
                    q_dist[i],
                    q_confs[i],
                    c_embs[j],
                    c_azi[j],
                    c_elev[j],
                    c_dist[j],
                    c_confs[j],
                )
        return ssim

    def retrieval_at_k(self, all_q, all_c, clip_sim=None, ks=(1, 5, 10)):
        """Compute R@K. Fuses slot+clip via adaptive norm_fuse if fuse_weight>0."""
        slot_mat = self.score_matrix(all_q, all_c, clip_sim=clip_sim)
        if self.fuse_weight > 0 and clip_sim is not None:
            final = _norm_fuse(clip_sim, slot_mat, w=self.fuse_weight)
        else:
            final = slot_mat
        N = final.shape[0]
        if N < 2:
            return {k: 0.0 for k in ks}
        gt = torch.arange(N)
        return {
            k: (final.argsort(1, descending=True)[:, :k] == gt.unsqueeze(1))
            .any(1)
            .float()
            .mean()
            .item()
            for k in ks
        }

    def sda(self, q_pools, c_pools, group_ids):
        """Spatial Discrimination Accuracy within augmentation groups."""
        from tqdm import tqdm

        q_embs, q_azi, q_elev, q_dist, q_confs = q_pools
        c_embs, c_azi, c_elev, c_dist, c_confs = c_pools
        N = len(q_embs)
        if N < 2:
            return {"R@1": 0, "R@5": 0, "R@10": 0, "mAP": 0, "total": 0, "avg_group": 0}
        groups = {}
        for i, gid in enumerate(group_ids):
            groups.setdefault(gid, []).append(i)
        hits = {1: 0, 5: 0, 10: 0}
        recip = []
        total = 0
        multi = {g: m for g, m in groups.items() if len(m) >= 2}
        for gid, mem in tqdm(multi.items(), desc="SDA", leave=False):
            G = len(mem)
            mat = torch.zeros(G, G)
            for li in range(G):
                for lj in range(G):
                    i, j = mem[li], mem[lj]
                    mat[li, lj] = self.score_pair(
                        q_embs[i],
                        q_azi[i],
                        q_elev[i],
                        q_dist[i],
                        q_confs[i],
                        c_embs[j],
                        c_azi[j],
                        c_elev[j],
                        c_dist[j],
                        c_confs[j],
                    )
            order = mat.argsort(dim=1, descending=True)
            for li in range(G):
                total += 1
                rank = (order[li] == li).nonzero(as_tuple=True)[0].item() + 1
                for k in hits:
                    if rank <= k:
                        hits[k] += 1
                recip.append(1.0 / rank)
        t = max(total, 1)
        return {
            "R@1": hits[1] / t,
            "R@5": hits[5] / t,
            "R@10": hits[10] / t,
            "mAP": sum(recip) / t,
            "total": total,
            "avg_group": sum(len(g) for g in multi.values()) / max(len(multi), 1),
        }


# Default instances
default_nms = SlotNMS(conf_thresh=0.05, sem_thresh=0.7)
default_matcher = SlotMatcher(
    mode="sem_gated", sem_weight=0.5, sem_thresh=0.7, fuse_weight=0.5
)
