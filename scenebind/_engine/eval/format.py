#!/usr/bin/env python3
"""Result formatting: console tables and markdown output.

Same table format as eval_crossmodal_av.py but without agg retrieval.
"""

from pathlib import Path


def _pct(v):
    return f"{v*100:5.1f}" if v is not None else "    —"


def _md_pct(v):
    return f"{v*100:.1f}" if v is not None else "—"


def _avg2(m, k1, k2):
    a, b = m.get(k1), m.get(k2)
    if a is not None and b is not None:
        return (a + b) / 2
    return a if a is not None else b


# ---------------------------------------------------------------------------
# Training-time compact log
# ---------------------------------------------------------------------------


def format_val_log(m):
    """Compact validation log for training output."""
    lines = []
    if "a_azi_acc" in m:
        lines.append(
            f"  AV audio:  azi={m['a_azi_acc']:.4f} elev={m['a_elev_acc']:.4f} dist={m['a_dist_acc']:.4f}"
        )
        lines.append(
            f"  AV visual: azi={m['v_azi_acc']:.4f} elev={m['v_elev_acc']:.4f} dist={m['v_dist_acc']:.4f}"
        )
        for p in ["a2v", "v2a"]:
            r1, r5, r10 = (
                m.get(f"{p}_R@1", 0),
                m.get(f"{p}_R@5", 0),
                m.get(f"{p}_R@10", 0),
            )
            lines.append(f"  Clip {p}: R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}")
        for p in ["t2a", "a2t", "t2v", "v2t"]:
            if f"clip_{p}_R@1" in m:
                r1, r5, r10 = (
                    m.get(f"clip_{p}_R@1", 0),
                    m.get(f"clip_{p}_R@5", 0),
                    m.get(f"clip_{p}_R@10", 0),
                )
                lines.append(f"  Clip {p}: R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}")
    if "rir_azi_acc" in m:
        lines.append(
            f"  RIR:  azi={m['rir_azi_acc']:.4f} elev={m['rir_elev_acc']:.4f} dist={m['rir_dist_acc']:.4f}"
        )
        if "rir_clip_t2a_R@1" in m:
            r1 = (m.get("rir_clip_t2a_R@1", 0) + m.get("rir_clip_a2t_R@1", 0)) / 2
            r5 = (m.get("rir_clip_t2a_R@5", 0) + m.get("rir_clip_a2t_R@5", 0)) / 2
            r10 = (m.get("rir_clip_t2a_R@10", 0) + m.get("rir_clip_a2t_R@10", 0)) / 2
            lines.append(f"  RIR clip T↔A: R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}")
    if "ac_clip_t2a_R@1" in m:
        r1 = (m.get("ac_clip_t2a_R@1", 0) + m.get("ac_clip_a2t_R@1", 0)) / 2
        r5 = (m.get("ac_clip_t2a_R@5", 0) + m.get("ac_clip_a2t_R@5", 0)) / 2
        r10 = (m.get("ac_clip_t2a_R@10", 0) + m.get("ac_clip_a2t_R@10", 0)) / 2
        lines.append(f"  AC clip T↔A:  R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}")
    for pfx, label in [("bin", "Bin"), ("sph", "Sph")]:
        if f"{pfx}_azi_acc" in m:
            lines.append(
                f"  {label}:  azi={m[f'{pfx}_azi_acc']:.4f} elev={m[f'{pfx}_elev_acc']:.4f} dist={m[f'{pfx}_dist_acc']:.4f}"
            )
            if f"{pfx}_clip_t2a_R@1" in m:
                r1 = (
                    m.get(f"{pfx}_clip_t2a_R@1", 0) + m.get(f"{pfx}_clip_a2t_R@1", 0)
                ) / 2
                r5 = (
                    m.get(f"{pfx}_clip_t2a_R@5", 0) + m.get(f"{pfx}_clip_a2t_R@5", 0)
                ) / 2
                r10 = (
                    m.get(f"{pfx}_clip_t2a_R@10", 0) + m.get(f"{pfx}_clip_a2t_R@10", 0)
                ) / 2
                lines.append(
                    f"  {label} clip T↔A: R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}"
                )
    if "vis_azi_acc" in m:
        lines.append(
            f"  Vis:  azi={m['vis_azi_acc']:.4f} elev={m['vis_elev_acc']:.4f} dist={m['vis_dist_acc']:.4f}"
        )
    if "txt_azi_acc" in m:
        lines.append(
            f"  Text: azi={m['txt_azi_acc']:.4f} elev={m['txt_elev_acc']:.4f} dist={m['txt_dist_acc']:.4f} sim={m['txt_sem_sim']:.4f}"
        )
    if "combined" in m:
        lines.append(f"  Combined={m['combined']:.4f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Console paper tables
# ---------------------------------------------------------------------------


def format_metrics_console(all_results):
    """Print paper-ready tables to console."""
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    # Table 1: Spatial Accuracy
    out(f"\n{'═'*82}")
    out("  Table 1: Spatial Localization Accuracy")
    out(f"{'═'*82}")
    out(f"  {'':18s}│{'──── Audio ────':^18s}│{'──── Visual ────':^18s}")
    out(
        f"  {'':18s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}"
    )
    out(f"  {'─'*18}┼{'─'*18}┼{'─'*18}")
    for ds, m in all_results.items():
        out(
            f"  {ds:18s}│{_pct(m.get('a_azi_acc'))}{_pct(m.get('a_elev_acc'))}{_pct(m.get('a_dist_acc'))}│"
            f"{_pct(m.get('v_azi_acc'))}{_pct(m.get('v_elev_acc'))}{_pct(m.get('v_dist_acc'))}"
        )
    out(f"{'═'*82}")

    # Table 2: Cross-Modal Retrieval (Clip + Slot only, no Agg)
    out(f"\n{'═'*82}")
    out("  Table 2: Cross-Modal Retrieval (bidirectional avg)")
    out(f"{'═'*82}")
    out(
        f"  {'':18s}│{'────── A↔V ──────':^18s}│{'────── A↔T ──────':^18s}│{'────── V↔T ──────':^18s}"
    )
    out(
        f"  {'':18s}│{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}│{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}│{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}"
    )
    out(f"  {'─'*18}┼{'─'*18}┼{'─'*18}┼{'─'*18}")
    for method, pfx in [("Clip", ""), ("Slot", "slot_")]:
        for ds, m in all_results.items():
            av = [_avg2(m, f"{pfx}a2v_R@{k}", f"{pfx}v2a_R@{k}") for k in [1, 5, 10]]
            at = [_avg2(m, f"{pfx}a2t_R@{k}", f"{pfx}t2a_R@{k}") for k in [1, 5, 10]]
            vt = [_avg2(m, f"{pfx}v2t_R@{k}", f"{pfx}t2v_R@{k}") for k in [1, 5, 10]]
            label = f"{method:7s} {ds}"
            out(
                f"  {label:18s}│{_pct(av[0])}{_pct(av[1])}{_pct(av[2])}│"
                f"{_pct(at[0])}{_pct(at[1])}{_pct(at[2])}│"
                f"{_pct(vt[0])}{_pct(vt[1])}{_pct(vt[2])}"
            )
        out(f"  {'─'*18}┼{'─'*18}┼{'─'*18}┼{'─'*18}")

    # Suppl: Embedding Quality
    out(f"\n{'═'*100}")
    out("  Suppl: Spatial Embedding Quality")
    out(f"{'═'*100}")
    out(
        f"  {'':18s}│{'── Audio Sil ──':^18s}│{'── Visual Sil ──':^18s}│{'── Audio Clus ──':^18s}│{'── Visual Clus ─':^18s}"
    )
    out(
        f"  {'':18s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}│{'Azi':>6s}{'Elev':>6s}{'Dist':>6s}"
    )
    out(f"  {'─'*18}┼{'─'*18}┼{'─'*18}┼{'─'*18}┼{'─'*18}")
    for ds, m in all_results.items():
        out(
            f"  {ds:18s}│"
            f"{_pct(m.get('a_azi_sil'))}{_pct(m.get('a_elev_sil'))}{_pct(m.get('a_dist_sil'))}│"
            f"{_pct(m.get('v_azi_sil'))}{_pct(m.get('v_elev_sil'))}{_pct(m.get('v_dist_sil'))}│"
            f"{_pct(m.get('a_azi_clus'))}{_pct(m.get('a_elev_clus'))}{_pct(m.get('a_dist_clus'))}│"
            f"{_pct(m.get('v_azi_clus'))}{_pct(m.get('v_elev_clus'))}{_pct(m.get('v_dist_clus'))}"
        )
    out(f"{'═'*100}")

    # SDA
    has_sda = any(m.get("sda_a2v_total", 0) > 0 for m in all_results.values())
    if has_sda:
        out(f"\n{'═'*82}")
        out("  Spatial Discrimination Accuracy (SDA)")
        out(f"{'═'*82}")
        out(f"  {'':18s}│{'── A→V ──':^24s}│{'── V→A ──':^24s}")
        out(
            f"  {'':18s}│{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}{'mAP':>6s}│{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}{'mAP':>6s}"
        )
        out(f"  {'─'*18}┼{'─'*24}┼{'─'*24}")
        for ds, m in all_results.items():
            if m.get("sda_a2v_total", 0) > 0:
                out(
                    f"  {ds:18s}│"
                    f"{_pct(m.get('sda_a2v_R@1'))}{_pct(m.get('sda_a2v_R@5'))}{_pct(m.get('sda_a2v_R@10'))}{_pct(m.get('sda_a2v_mAP'))}│"
                    f"{_pct(m.get('sda_v2a_R@1'))}{_pct(m.get('sda_v2a_R@5'))}{_pct(m.get('sda_v2a_R@10'))}{_pct(m.get('sda_v2a_mAP'))}"
                )
        out(f"{'═'*82}")

    return lines


# ---------------------------------------------------------------------------
# Markdown output
# ---------------------------------------------------------------------------


def format_metrics_md(all_results, save_dir=None):
    """Generate and optionally save paper-ready markdown tables."""
    md = ["# Evaluation Results\n"]

    # Table 1: Spatial Acc
    md.append("## Table 1: Spatial Localization Accuracy\n")
    md.append(
        "| | Audio Azi | Audio Elev | Audio Dist | Visual Azi | Visual Elev | Visual Dist |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for ds, m in all_results.items():
        row = f"| {ds}"
        for pre in ["a", "v"]:
            for ax in ["azi", "elev", "dist"]:
                row += f" | {_md_pct(m.get(f'{pre}_{ax}_acc'))}"
        md.append(row + " |")

    # Table 2: Cross-Modal Retrieval (Clip + Slot only)
    md.append("\n## Table 2: Cross-Modal Retrieval (bidirectional avg)\n")
    md.append(
        "| | A↔V R@1 | A↔V R@5 | A↔V R@10 | A↔T R@1 | A↔T R@5 | A↔T R@10 | V↔T R@1 | V↔T R@5 | V↔T R@10 |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for method, pfx in [("Clip", ""), ("Slot", "slot_")]:
        for ds, m in all_results.items():
            av = [_avg2(m, f"{pfx}a2v_R@{k}", f"{pfx}v2a_R@{k}") for k in [1, 5, 10]]
            at = [_avg2(m, f"{pfx}a2t_R@{k}", f"{pfx}t2a_R@{k}") for k in [1, 5, 10]]
            vt = [_avg2(m, f"{pfx}v2t_R@{k}", f"{pfx}t2v_R@{k}") for k in [1, 5, 10]]
            vals = av + at + vt
            md.append(
                f"| {method} {ds} | " + " | ".join(_md_pct(v) for v in vals) + " |"
            )

    # Suppl: Embedding Quality
    md.append("\n## Suppl: Spatial Embedding Quality\n")
    md.append(
        "| | A Sil Azi | A Sil Elev | A Sil Dist | V Sil Azi | V Sil Elev | V Sil Dist | A Clus Azi | A Clus Elev | A Clus Dist | V Clus Azi | V Clus Elev | V Clus Dist |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, m in all_results.items():
        row = f"| {ds}"
        for pre in ["a", "v"]:
            for ax in ["azi", "elev", "dist"]:
                row += f" | {_md_pct(m.get(f'{pre}_{ax}_sil'))}"
        for pre in ["a", "v"]:
            for ax in ["azi", "elev", "dist"]:
                row += f" | {_md_pct(m.get(f'{pre}_{ax}_clus'))}"
        md.append(row + " |")

    # SDA
    has_sda = any(m.get("sda_a2v_total", 0) > 0 for m in all_results.values())
    if has_sda:
        md.append("\n## Spatial Discrimination Accuracy (SDA)\n")
        md.append("| | A→V R@1 | A→V mAP | V→A R@1 | V→A mAP | Total |")
        md.append("|---|---|---|---|---|---|")
        for ds, m in all_results.items():
            total = m.get("sda_a2v_total", 0)
            if total > 0:
                md.append(
                    f"| {ds} | {_md_pct(m.get('sda_a2v_R@1'))} | {_md_pct(m.get('sda_a2v_mAP'))} | "
                    f"{_md_pct(m.get('sda_v2a_R@1'))} | {_md_pct(m.get('sda_v2a_mAP'))} | {total} |"
                )

    md_text = "\n".join(md) + "\n"

    if save_dir is not None:
        md_path = Path(save_dir) / "eval_results.md"
        md_path.parent.mkdir(parents=True, exist_ok=True)
        with open(md_path, "w") as f:
            f.write(md_text)
        print(f"\n  Saved markdown → {md_path}")

    return md_text
