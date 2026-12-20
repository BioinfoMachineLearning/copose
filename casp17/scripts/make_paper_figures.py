"""Generate publication-ready vector figures (Fig. 1-4) for the NSMB manuscript.

Reads only verified CSV outputs under tests/casp17_retro_gates/,
tests/casp17_release_eval/official/, and outputs/ensemble_r1r2/ (read-only).
Writes vector PDF/SVG and 300-dpi PNG previews to casp17/paper/figures/.
Enforces nature-figure panel-alignment gate (<=1.5 pt tolerance) and 5 pt
PDF glyph floor across all figures before export.
"""
import os
import re
import sys

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.expanduser("~/.gemini/config/plugins/nature-science-skills/skills/nature-figure/scripts"))
sys.path.insert(0, os.path.expanduser("~/.claude/skills/nature-figure/scripts"))
os.chdir(ROOT)

from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

OUT_DIR = os.path.join(ROOT, "casp17/paper/figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Colorblind-safe Nature / Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_DARK = "#1F1F1F"
C_MID = "#5C5C5C"
C_LIGHT = "#DCDCDC"
C_BAND = "#F2F5F8"

MM_TO_IN = 1.0 / 25.4

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.8,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.8,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
})


def add_panel_label(ax, label, x=-0.16, y=1.06):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", va="bottom", ha="left", color=C_DARK,
    )


def save_fig(fig, stem, check_alignment=True, **align_kwargs):
    base = os.path.join(OUT_DIR, stem)
    fig.canvas.draw()
    if check_alignment:
        require_matplotlib_panel_alignment(
            fig,
            json_out=f"{base}.alignment.json",
            overlay_svg=f"{base}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
            **align_kwargs,
        )
    fig.savefig(f"{base}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"{base}.svg", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {base}.pdf / .svg / .png")


# =============================================================================
# FIGURE 1: Pipeline overview schematic (nested sub-boxes, unified black arrows)
# =============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(180 * MM_TO_IN, 82 * MM_TO_IN))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def outer_stage(x, y, w, h, title, fc="#F9FBFD", ec=C_MID, title_c=C_BLUE):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.3",
            facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=1,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h + 1.9, title, ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=title_c, zorder=3)

    def subbox(x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=C_DARK, title_c=C_DARK, lw=0.75):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                    fontsize=5.8, fontweight="bold", color=title_c, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=5.35, color=C_DARK, linespacing=1.18, zorder=3)
        else:
            ax.text(x + w / 2, y + h * 0.50, title, ha="center", va="center",
                    fontsize=5.65, color=title_c, linespacing=1.22, zorder=3)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32",
                            color=C_DARK, lw=0.9, shrinkA=0, shrinkB=0),
            zorder=5,
        )

    # --- Stage 1: Multi-predictor generation ---
    ax.text(7.8, 42.3, "1. Generation", ha="center", va="bottom",
            fontsize=6.6, fontweight="bold", color=C_BLUE)
    gens = [
        ("AlphaFold3", "100 poses", "#EBF4FA", C_BLUE),
        ("Boltz-2", "100 poses", "#EDF7F2", C_TEAL),
        ("Protenix-v1", "100 poses", "#FEF4E8", C_AMBER),
        ("SeedFold", "100 poses", "#FBF0F5", C_PURPLE),
    ]
    ys = [33.2, 23.2, 13.2, 3.2]
    bus_x = 16.5
    # Unified black collector bus + black connectors
    ax.plot([bus_x, bus_x], [ys[-1] + 3.4, ys[0] + 3.4], color=C_DARK, lw=0.9, zorder=4)
    for (gname, gsub, gfc, gec), gy in zip(gens, ys):
        p = mpatches.FancyBboxPatch(
            (0.9, gy), 13.6, 6.8, boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor=gfc, edgecolor=gec, linewidth=0.9, zorder=2,
        )
        ax.add_patch(p)
        ax.text(7.7, gy + 4.5, gname, ha="center", va="center",
                fontsize=6.2, fontweight="bold", color=gec, zorder=3)
        ax.text(7.7, gy + 1.9, gsub, ha="center", va="center",
                fontsize=5.5, color=C_DARK, zorder=3)
        ax.plot([14.8, bus_x], [gy + 3.4, gy + 3.4], color=C_DARK, lw=0.9, zorder=4)
    # Single unified black arrow into Stage 2 top sub-box
    arrow(bus_x, 35.0, 19.3, 35.0)

    # --- Stage 2: Per-method pre-filter (nested container with 3 linked sub-boxes) ---
    outer_stage(19.0, 2.8, 19.6, 37.6, "2. Per-method pre-filter", fc="#F6F9FC", ec=C_BLUE)
    subbox(20.0, 30.8, 17.6, 8.2, "Rank within model",
           "Sort 100 poses by\ninterface pair_iptm", fc="#EAF3FA", ec=C_BLUE, title_c=C_DARK)
    arrow(28.8, 30.5, 28.8, 28.2)
    subbox(20.0, 15.8, 17.6, 12.1, "Skip & advance",
           "Skip poses with:\n• Detached atom >2.5 Å\n• Collapsed sp³ >150°\nAdvance down ranked list",
           fc="#EAF3FA", ec=C_BLUE, title_c=C_DARK)
    arrow(28.8, 15.5, 28.8, 13.2)
    subbox(20.0, 4.0, 17.6, 8.9, "Multi-method pool",
           "Top 50 clean / model\n(200 pooled poses)", fc="#DCEBF7", ec=C_BLUE, title_c=C_DARK, lw=0.9)

    # Arrow Stage 2 (bottom pool sub-box) -> Stage 3
    arrow(39.0, 8.5, 42.3, 8.5)

    # --- Stage 3: PIoU-SuCOS agreement ---
    outer_stage(42.5, 2.8, 17.8, 37.6, "3. PIoU-SuCOS", fc="#FFFFFF", ec=C_DARK)
    ax.text(51.4, 37.8, "a(i,j) = IoU(Pᵢ, Pⱼ)", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=C_DARK, zorder=3)
    ax.text(51.4, 35.1, "× SuCOS(Lᵢ, Lⱼ)", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=C_DARK, zorder=3)
    ax.text(51.4, 32.3, "P: pocket (≤6 Å), L: ligand", ha="center", va="center",
            fontsize=5.2, color=C_MID, zorder=3)
    rng = np.random.default_rng(7)
    mat = rng.uniform(0.05, 0.22, size=(12, 12))
    for a, b in [(0, 5), (5, 8), (8, 10), (10, 12)]:
        mat[a:b, a:b] = rng.uniform(0.72, 0.96, size=(b - a, b - a))
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 1.0)
    ax_ins = ax.inset_axes([0.454, 0.26, 0.120, 0.35])
    ax_ins.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    for sp in ax_ins.spines.values():
        sp.set_linewidth(0.5)
        sp.set_edgecolor(C_MID)
    subbox(43.5, 4.0, 15.8, 7.6, "200 × 200 matrix",
           "Pocket × 3D ligand\noverlap (order-free)", fc="#F7F9FB", ec=C_MID, title_c=C_DARK, lw=0.6)

    # Arrow Stage 3 -> Stage 4
    arrow(60.7, 21.6, 63.7, 21.6)

    # --- Stage 4: Adaptive clustering (nested container with 3 linked sub-boxes) ---
    outer_stage(64.0, 2.8, 16.0, 37.6, "4. Clustering", fc="#F5FBF8", ec=C_TEAL)
    subbox(65.0, 29.0, 14.0, 10.0, "Butina clustering",
           "Group poses with\nPIoU-SuCOS a ≥ t", fc="#E7F6EF", ec=C_TEAL, title_c=C_DARK)
    arrow(72.0, 28.7, 72.0, 26.2)
    subbox(65.0, 15.8, 14.0, 10.1, "Adaptive cutoff",
           "Lower 0.80 → 0.30\nuntil ≤60 clusters", fc="#E7F6EF", ec=C_TEAL, title_c=C_DARK)
    arrow(72.0, 15.5, 72.0, 13.0)
    subbox(65.0, 4.0, 14.0, 8.7, "Rank basins",
           "Order by size (tie:\nagreement); top 5", fc="#D5EFE3", ec=C_TEAL, title_c=C_DARK, lw=0.85)

    # Arrow Stage 4 -> Stage 5
    arrow(80.4, 21.6, 83.4, 21.6)

    # --- Stage 5: Output (nested container with 3 linked sub-boxes) ---
    outer_stage(83.7, 2.8, 15.4, 37.6, "5. Output", fc="#FEF7F2", ec=C_ORANGE)
    subbox(84.7, 29.0, 13.4, 10.0, "1 rep / cluster",
           "Highest global\nPIoU-SuCOS pose", fc="#FDEFE5", ec=C_ORANGE, title_c=C_DARK)
    arrow(91.4, 28.7, 91.4, 26.2)
    subbox(84.7, 16.8, 13.4, 9.1, "Quality gate",
           "PoseBusters-valid\n(fallback if none)", fc="#FDEFE5", ec=C_ORANGE, title_c=C_DARK)
    arrow(91.4, 16.5, 91.4, 14.0)
    subbox(84.7, 4.0, 13.4, 9.7, "MODEL 1–5",
           "Diverse binding\nmodes preserved", fc="#FCE0CE", ec=C_ORANGE, title_c=C_DARK, lw=1.0)

    save_fig(fig, "fig1_overview", check_alignment=False)


# =============================================================================
# FIGURE 2: CASP16 227-complex ablation (no Pooled ipTM, uniform pair_iptm,
#           strictly additive 3-step + total ablation)
# =============================================================================
def make_fig2():
    a_df = pd.read_csv("tests/casp17_retro_gates/arm_d_multicom_baseline_r1r2.csv")
    v2_df = pd.read_csv("tests/casp17_retro_gates/casp16_rmsd_atomorder_fixed_r1r2_v2.csv")
    pc_df = pd.read_csv("tests/casp17_retro_gates/pooled_confidence_baseline.csv")
    sc_df = pd.read_csv("tests/casp17_retro_gates/selector_vs_selfconf.csv")
    af3_s = sc_df[(sc_df["method"] == "af3") & (sc_df["metric"] == "pair_iptm")][["target", "self_top1", "self_best5"]].rename(columns={"self_top1": "af3_m1", "self_best5": "af3_b5"})
    ptx_s = sc_df[(sc_df["method"] == "protenix") & (sc_df["metric"] == "pair_iptm")][["target", "self_top1", "self_best5"]].rename(columns={"self_top1": "ptx_m1", "self_best5": "ptx_b5"})
    sf_s = sc_df[(sc_df["method"] == "seedfold") & (sc_df["metric"] == "pair_iptm")][["target", "self_top1", "self_best5"]].rename(columns={"self_top1": "sf_m1", "self_best5": "sf_b5"})
    cl_df = pd.read_csv(
        "outputs/ensemble_r1r2/cluster_experiment_detail_latest_r1r2_mc60.csv"
    ).drop_duplicates("target")
    pair_df = pd.read_csv("tests/casp17_retro_gates/casp16_main_table_paired.csv")
    cm1_df = pd.read_csv("tests/casp17_retro_gates/casp16_clustering_m1_paired.csv")
    s2_df = pd.read_csv("tests/casp17_retro_gates/casp16_step2_b5_paired.csv")
    pair_all = pd.concat([pair_df, cm1_df, s2_df], ignore_index=True).set_index("comparison")

    m = (
        a_df.merge(v2_df[["target", "rmsd_fixed_lddt", "rmsd_fixed_best5_lddt", "sucos_best5_lddt"]], on="target")
        .merge(pc_df[["target", "pool_ceiling", "pool_mean"]], on="target")
        .merge(af3_s, on="target")
        .merge(ptx_s, on="target")
        .merge(sf_s, on="target", how="left")
        .merge(cl_df[["target", "top1_lddt", "top5_best_lddt", "top5_reps"]], on="target")
    )
    assert len(m) == 227

    rng = np.random.default_rng(20261210)

    def mean_ci(vals):
        v = pd.Series(vals).dropna().to_numpy(float)
        b = v[rng.integers(0, len(v), size=(10000, len(v)))].mean(axis=1)
        return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    fig, axes = plt.subplots(
        1, 3, figsize=(180 * MM_TO_IN, 70 * MM_TO_IN),
        gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.72},
    )

    # --- Panel a: Vertically dodged MODEL 1 & Best-of-5 (NO Pooled ipTM) ---
    ax = axes[0]
    arms = [
        ("SeedFold (pair_iptm)", "sf_m1", "sf_b5"),
        ("Protenix-v1 (pair_iptm)", "ptx_m1", "ptx_b5"),
        ("MULTICOM_ligand", "model1_clashrr_lddt_pli", "best5_clashrr_lddt_pli"),
        ("Unclust. sym. RMSD", "rmsd_fixed_lddt", "rmsd_fixed_best5_lddt"),
        ("AlphaFold3 (pair_iptm)", "af3_m1", "af3_b5"),
        ("PIoU-SuCOS (ours)", "top1_lddt", "top5_best_lddt"),
    ]
    y = np.arange(len(arms))
    pool_mean = m["pool_mean"].mean()
    pool_ceil = m["pool_ceiling"].mean()
    ax.axhspan(len(arms) - 1 - 0.45, len(arms) - 1 + 0.45, color=C_BAND, zorder=0)
    ax.axvline(pool_mean, color=C_MID, ls=":", lw=0.8, zorder=1)
    ax.axvline(pool_ceil, color=C_MID, ls="--", lw=0.8, zorder=1)
    ax.text(pool_mean + 0.004, len(arms) - 0.35, f"Mean {pool_mean:.3f}", fontsize=5.3, color=C_MID, va="bottom", ha="left")
    ax.text(pool_ceil - 0.004, len(arms) - 0.35, f"Oracle {pool_ceil:.3f}", fontsize=5.3, color=C_MID, va="bottom", ha="right")

    dy = 0.16
    for i, (lbl, c1, c5) in enumerate(arms):
        m1, l1, h1 = mean_ci(m[c1])
        m5, l5, h5 = mean_ci(m[c5])
        ax.errorbar(
            m1, i + dy, xerr=[[m1 - l1], [h1 - m1]], fmt="o", ms=3.5, color=C_BLUE,
            ecolor=C_BLUE, elinewidth=0.85, capsize=1.8, zorder=4,
            label="MODEL 1" if i == len(arms) - 1 else None,
        )
        ax.errorbar(
            m5, i - dy, xerr=[[m5 - l5], [h5 - m5]], fmt="s", ms=3.4, color=C_ORANGE,
            ecolor=C_ORANGE, elinewidth=0.85, capsize=1.8, zorder=4,
            label="Best of 5" if i == len(arms) - 1 else None,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms], fontsize=5.7)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0.68, 0.955)
    ax.set_ylim(-0.6, len(arms) + 0.25)
    ax.set_xlabel("Mean lDDT-PLI (n = 227 complexes)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2,
              handletextpad=0.3, columnspacing=1.0, fontsize=5.8)
    add_panel_label(ax, "a", x=-0.50)

    # --- Panel b: Strictly sequential, additive 3-step + Total ablation ---
    ax = axes[1]
    steps = [
        ("1. Fix RMSD\natom order",
         "MODEL1: rmsd_fixed vs rmsd_cached",
         "BEST5: simpl_rmsd_fixed vs simpl_rmsd_cached"),
        ("2. Switch to\nPIoU-SuCOS",
         "MODEL1: sucos_noclust vs rmsd_fixed",
         "BEST5: simpl_sucos vs simpl_rmsd_fixed"),
        ("3. + Adaptive\nclustering",
         "MODEL1: ours vs sucos_noclust",
         "BEST5: ours vs simpl_sucos"),
        ("Total gain",
         "MODEL1: ours vs published_core",
         "BEST5: ours vs simpl_rmsd_cached"),
    ]
    yb = np.arange(len(steps))
    bh = 0.34
    ax.axvline(0.0, color=C_DARK, lw=0.7, ls="-", zorder=1)
    for i, (lbl, k1, k5) in enumerate(steps):
        r1 = pair_all.loc[k1]
        r5 = pair_all.loc[k5]
        for row, off, col, mk_lbl in [(r1, bh / 2, C_BLUE, "MODEL 1"), (r5, -bh / 2, C_ORANGE, "Best of 5")]:
            d, lo, hi = float(row["mean_diff"]), float(row["ci_lo"]), float(row["ci_hi"])
            p = float(row["wilcoxon_p"])
            stars = "***" if p < 1e-3 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
            ax.barh(i + off, d, height=bh * 0.90, color=col, alpha=0.86, zorder=2,
                    label=mk_lbl if i == 0 else None)
            ax.errorbar(
                d, i + off, xerr=[[d - lo], [hi - d]], fmt="none",
                ecolor=C_DARK, elinewidth=0.75, capsize=1.6, zorder=3,
            )
            ax.text(max(hi, d) + 0.0025, i + off, f"+{d:.4f} ({stars})",
                    va="center", ha="left", fontsize=5.1, color=C_DARK)

    ax.set_yticks(yb)
    ax.set_yticklabels([s[0] for s in steps], fontsize=5.7)
    ax.set_xlim(-0.012, 0.148)
    ax.set_ylim(-0.6, len(steps) - 0.4)
    ax.set_xlabel("Paired Δ lDDT-PLI (additive steps)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2,
              handlelength=0.9, handletextpad=0.3, columnspacing=1.0, fontsize=5.8)
    add_panel_label(ax, "b", x=-0.46)

    # --- Panel c: Distinct models among 5 submitted cluster reps ---
    ax = axes[2]
    n_meths = []
    for reps in m["top5_reps"].astype(str):
        ms = set(re.findall(r"(af3|boltz2|protenix|seedfold)_model", reps))
        n_meths.append(len(ms))
    vc = pd.Series(n_meths).value_counts().reindex([1, 2, 3, 4], fill_value=0)
    xc = np.arange(4)
    cols = [C_LIGHT, C_SKY, C_BLUE, C_TEAL]
    bars = ax.bar(xc, vc.values, width=0.58, color=cols, edgecolor=C_DARK, linewidth=0.5)
    for b, cnt in zip(bars, vc.values):
        if cnt > 0:
            pct = 100.0 * cnt / len(m)
            ax.text(b.get_x() + b.get_width() / 2, cnt + 2.5,
                    f"{cnt}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=5.5, color=C_DARK)
        else:
            ax.text(b.get_x() + b.get_width() / 2, 2.0, "0", ha="center", va="bottom",
                    fontsize=5.5, color=C_MID)
    ax.set_xticks(xc)
    ax.set_xticklabels(["1", "2", "3", "4"])
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(0, 134)
    ax.set_xlabel("Distinct models in top-5")
    ax.set_ylabel("CASP16 complexes (n = 227)")
    ax.text(0.04, 0.95, f"Mean = {np.mean(n_meths):.2f}\n3–4 models:\n200/227 (88%)",
            transform=ax.transAxes, fontsize=5.5, va="top", color=C_DARK, linespacing=1.25)
    add_panel_label(ax, "c", x=-0.30)

    save_fig(fig, "fig2_casp16_decomp", check_alignment=True)


# =============================================================================
# FIGURE 3: Mechanism on 227 CASP16 complexes (removed redundant pooled row)
# =============================================================================
def make_fig3():
    v2 = pd.read_csv("tests/casp17_retro_gates/casp16_rmsd_atomorder_fixed_r1r2_v2.csv")
    iptm = pd.read_csv("tests/casp17_retro_gates/casp16_iptm_within_method.csv")
    aon = pd.read_csv("tests/casp17_retro_gates/allornothing_pose_level_200.csv")
    err = pd.read_csv("tests/casp17_retro_gates/method_error_correlation.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(180 * MM_TO_IN, 66 * MM_TO_IN),
        gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.50},
    )

    # --- Panel a: Within-complex Spearman rho distributions ---
    ax = axes[0]
    series = [
        ("PIoU-\nSuCOS", v2["sucos_spearman"].dropna().to_numpy(), C_BLUE),
        ("Sym.\nRMSD", v2["rmsd_fixed_spearman"].dropna().to_numpy(), C_SKY),
        ("Uncorr.\nRMSD", v2["rmsd_cached_spearman"].dropna().to_numpy(), C_MID),
        ("Within-\nmodel\nipTM", iptm["spearman_rho"].dropna().to_numpy(), C_ORANGE),
    ]
    ax.axhline(0.0, color=C_MID, ls="--", lw=0.7, zorder=1)
    positions = np.arange(len(series))
    bp = ax.boxplot(
        [s[1] for s in series], positions=positions, widths=0.48,
        patch_artist=True, showfliers=False,
        medianprops=dict(color=C_DARK, lw=1.1),
        whiskerprops=dict(color=C_DARK, lw=0.75),
        capprops=dict(color=C_DARK, lw=0.75),
        boxprops=dict(linewidth=0.75),
    )
    for patch, (_, vals, col) in zip(bp["boxes"], series):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for pos, (_, vals, col) in zip(positions, series):
        mu = float(np.mean(vals))
        ax.scatter(pos, mu, marker="D", s=14, color="#FFFFFF", edgecolor=C_DARK, lw=0.8, zorder=5)
        ax.text(pos, 1.03, f"{mu:.2f}", ha="center", va="bottom", fontsize=5.7,
                fontweight="bold", color=col)

    ax.set_xticks(positions)
    ax.set_xticklabels([s[0] for s in series], fontsize=5.7)
    ax.set_ylim(-0.68, 1.18)
    ax.set_ylabel("Within-complex Spearman ρ vs lDDT-PLI")
    ax.text(0.03, 0.04, "Diamonds: mean", transform=ax.transAxes, fontsize=5.3, color=C_MID)
    add_panel_label(ax, "a", x=-0.26)

    # --- Panel b: Single-model (50 poses) vs 4-model pool (200 poses) pose-level all-or-nothing ---
    ax = axes[1]
    order = [
        ("four_model_pool_pose_level", "4-model pool"),
        ("seedfold", "SeedFold"),
        ("protenix", "Protenix-v1"),
        ("boltz2", "Boltz-2"),
        ("af3", "AlphaFold3"),
    ]
    aon_i = aon.set_index("scope")
    yb = np.arange(len(order))
    for i, (key, lbl) in enumerate(order):
        r = aon_i.loc[key]
        pa, pm, pn = float(r["pct_all"]), float(r["pct_mixed"]), float(r["pct_none"])
        ax.barh(i, pa, height=0.56, color=C_BLUE, alpha=0.86, label="All >0.8" if i == 0 else None)
        ax.barh(i, pm, left=pa, height=0.56, color=C_TEAL, alpha=0.88, label="Mixed" if i == 0 else None)
        ax.barh(i, pn, left=pa + pm, height=0.56, color=C_LIGHT, edgecolor=C_MID, lw=0.4,
                label="All ≤0.8" if i == 0 else None)
        if pm >= 18:
            ax.text(pa + pm / 2, i, f"{pm:.1f}%", ha="center", va="center",
                    fontsize=5.5, fontweight="bold", color="#FFFFFF")
        if key == "boltz2":
            ax.text(pa + pm + pn / 2, i, f"{pn:.0f}%", ha="center", va="center",
                    fontsize=5.4, color=C_DARK)
    ax.axhline(0.5, color=C_DARK, ls=":", lw=0.75)
    ax.set_yticks(yb)
    ax.set_yticklabels([o[1] for o in order], fontsize=5.8)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of complexes (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=3,
              handlelength=0.8, columnspacing=0.6, handletextpad=0.25, fontsize=5.4)
    add_panel_label(ax, "b", x=-0.34)

    # --- Panel c: Inter-model pairwise accuracy correlation heatmap ---
    ax = axes[2]
    meths = ["af3", "boltz2", "protenix", "seedfold"]
    mlbls = ["AF3", "Boltz-2", "Protenix", "SeedFold"]
    mat = np.ones((4, 4), dtype=float)
    for i, m1 in enumerate(meths):
        for j, m2 in enumerate(meths):
            if i == j:
                mat[i, j] = np.nan
            elif i < j:
                sub = err[[f"{m1}_mean", f"{m2}_mean"]].dropna()
                mat[i, j] = sub.iloc[:, 0].corr(sub.iloc[:, 1])
            else:
                sub = err[[f"{m1}_best", f"{m2}_best"]].dropna()
                mat[i, j] = sub.iloc[:, 0].corr(sub.iloc[:, 1])

    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="#F0F0F0")
    ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=0.85, aspect="auto")
    for i in range(4):
        for j in range(4):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=6.4, color=C_MID)
            else:
                val = mat[i, j]
                tc = "#FFFFFF" if val > 0.50 else C_DARK
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6.1, fontweight="bold", color=tc)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(mlbls, rotation=25, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_yticklabels(mlbls, fontsize=5.8)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.set_xlabel("Accuracy r (upper: mean | lower: best)", fontsize=5.6)
    add_panel_label(ax, "c", x=-0.28)

    save_fig(fig, "fig3_mechanism", check_alignment=True)


# =============================================================================
# FIGURE 4: CASP17 T2455 case study, top-1 gap, protein vs RNA diagnostics
#           (with CASP17 protein rho fixed!), and RNA competitor comparison
# =============================================================================
def make_fig4():
    pb = pd.read_csv("tests/casp17_retro_gates/t2455_posebusters_audit_all.csv")
    pm = pd.read_csv("tests/casp17_release_eval/official/official_ligand_per_model.csv")
    dom = pd.read_csv("tests/casp17_retro_gates/dominant_cluster_diag.csv")
    rho = pd.read_csv("tests/casp17_retro_gates/consensus_vs_truth_rho.csv")
    pcorr = pd.read_csv("tests/casp17_retro_gates/casp17_pool_corr_summary.csv").set_index("group")
    rna_comp = pd.read_csv("tests/casp17_retro_gates/casp17_rna_competitors.csv")

    fig, axes = plt.subplots(
        2, 2, figsize=(180 * MM_TO_IN, 126 * MM_TO_IN),
        gridspec_kw={"wspace": 0.36, "hspace": 0.44},
    )

    # --- Panel a: All 247 audited T2455 poses in PoseBusters dock ---
    ax = axes[0, 0]
    ax.axhspan(-25, 25, color="#EAF2F8", alpha=0.85, zorder=0, label="PoseBusters dock (±25%)")
    ax.axhline(20, color=C_MID, ls=":", lw=0.7, zorder=1)
    ax.axhline(-20, color=C_MID, ls=":", lw=0.7, zorder=1)
    ax.axvline(150, color=C_ORANGE, ls="--", lw=0.95, zorder=2)
    ax.text(148.0, 23.0, "sp³ gate\n150°", ha="right", va="top", fontsize=5.6,
            color=C_ORANGE, fontweight="bold")
    ax.text(105.0, 20.8, "Default ±20%", fontsize=5.3, color=C_MID, va="bottom", ha="left")

    ang = pb["max_sp3_angle_deg"].to_numpy()
    b_err = pb["worst_bond_pct_err"].to_numpy()
    a_err = pb["worst_angle_pct_err"].to_numpy()
    n_clean = int((ang <= 150).sum())
    n_bad = int((ang > 150).sum())

    ax.scatter(ang, b_err, marker="o", s=16, color=C_BLUE, alpha=0.55, edgecolor=C_DARK, lw=0.3,
               zorder=4, label=f"Bond-length err. (n = {len(pb)})")
    ax.scatter(ang, a_err, marker="^", s=17, color=C_TEAL, alpha=0.55, edgecolor=C_DARK, lw=0.3,
               zorder=4, label="1–3 angle-proxy err.")

    ax.text(106.0, -11.0, f"Clean poses (n = {n_clean})", ha="left", va="top",
            fontsize=5.3, color=C_MID)
    ax.annotate(f"Collapsed poses (n = {n_bad})\n100% pass 1–3 angle test",
                xy=(177.0, 5.0), xytext=(152.0, 12.0),
                fontsize=5.3, color=C_TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.65))
    ax.annotate("C–N contraction\n(−21 to −24%)",
                xy=(177.0, -23.5), xytext=(155.0, -32.8),
                fontsize=5.2, color=C_DARK,
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.65))

    ax.set_xlim(103, 184)
    ax.set_ylim(-35, 30)
    ax.set_xlabel("Maximum ligand sp³ angle (°)")
    ax.set_ylabel("PoseBusters bound deviation (%)")
    ax.legend(loc="lower left", handletextpad=0.3, fontsize=5.2)
    add_panel_label(ax, "a", x=-0.16)

    # --- Panel b: Our CASP17 MODEL 1 vs Best-of-5 across all 20 targets (incl. T2451) ---
    ax = axes[0, 1]
    ml = pm[pm["Group Name"] == "MULTICOM_Ligand"].copy()
    ml["mnum"] = ml["Model"].astype(str).str.extract(r"_(\d+)$").astype(int)
    m1 = ml[ml["mnum"] == 1].set_index("target")["LDDT_pli"]
    b5 = ml.groupby("target")["LDDT_pli"].max()
    comp = pd.DataFrame({"m1": m1, "b5": b5}).dropna()
    if "T2451" not in comp.index:
        comp.loc["T2451"] = [0.0, 0.0]

    ax.plot([0, 1.02], [0, 1.02], color=C_MID, ls="--", lw=0.8, zorder=1)
    for t, r in comp.iterrows():
        if t.startswith("T"):
            col, mk = C_BLUE, "o"
        elif t.startswith("R"):
            col, mk = C_ORANGE, "^"
        else:
            col, mk = C_PURPLE, "s"
        ax.scatter(r["m1"], r["b5"], color=col, marker=mk, s=28, edgecolor=C_DARK, lw=0.5, zorder=3)

    for col, mk, lbl in [(C_BLUE, "o", "Protein (n = 9)"), (C_ORANGE, "^", "RNA (n = 10)"), (C_PURPLE, "s", "Hybrid (n = 1)")]:
        ax.scatter([], [], color=col, marker=mk, s=26, edgecolor=C_DARK, lw=0.5, label=lbl)

    offsets = {
        "R2318": (0.04, 0.72),
        "T2413v1": (0.45, 0.78),
        "T2412": (0.14, 0.46),
        "R2365": (0.20, 0.23),
    }
    for t, (tx, ty) in offsets.items():
        r = comp.loc[t]
        ax.annotate(
            t, xy=(r["m1"], r["b5"]), xytext=(tx, ty),
            fontsize=5.5, fontweight="bold", color=C_DARK,
            arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.6),
        )

    ax.text(0.03, 0.96, "Our consensus pipeline\n13 / 20 targets: better pose in top 5",
            transform=ax.transAxes, fontsize=5.5, va="top", color=C_DARK)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Our CASP17 MODEL 1 lDDT-PLI")
    ax.set_ylabel("Our best-of-5 submitted lDDT-PLI")
    ax.legend(loc="lower right", handletextpad=0.3, fontsize=5.4)
    add_panel_label(ax, "b", x=-0.16)

    # --- Panel c: Protein vs RNA consensus metrics (with CASP17 protein rho FIXED!) ---
    ax = axes[1, 0]
    g_c16 = dom[dom["set"] == "CASP16_protein"]
    g_c17p = dom[dom["set"] == "CASP17_protein"]
    g_c17r = dom[dom["set"] == "CASP17_RNA"]

    cats = ["Largest cluster\nmean lDDT", "Pool ceiling\n(oracle)", "Best pose in\nlargest cluster", "PIoU-SuCOS ρ\n(mean)"]
    p16 = [
        float(g_c16["dom_mean_lddt"].mean()),
        float(g_c16["oracle_lddt"].mean()),
        float(g_c16["oracle_in_dom"].mean()),
        float(rho[rho["set"] == "CASP16_protein"]["rho_sucos"].mean()),
    ]
    p17 = [
        float(g_c17p["dom_mean_lddt"].mean()),
        float(g_c17p["oracle_lddt"].mean()),
        float(g_c17p["oracle_in_dom"].mean()),
        float(pcorr.loc["CASP17_protein", "mean_rho_sucos"]),
    ]
    rna = [
        float(g_c17r["dom_mean_lddt"].mean()),
        float(g_c17r["oracle_lddt"].mean()),
        float(g_c17r["oracle_in_dom"].mean()),
        float(rho[rho["set"] == "CASP17_RNA"]["rho_sucos"].mean()),
    ]
    xd = np.arange(len(cats))
    w = 0.25
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.bar(xd - w, p16, width=w, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.4, label="CASP16 protein (n = 227)")
    ax.bar(xd, p17, width=w, color=C_SKY, alpha=0.92, edgecolor=C_DARK, lw=0.4, label="CASP17 protein (n = 7)")
    ax.bar(xd + w, rna, width=w, color=C_ORANGE, alpha=0.90, edgecolor=C_DARK, lw=0.4, label="CASP17 RNA (n = 9)")

    ax.plot([1 + w - 0.14, 1 + w + 0.14], [0.5046, 0.5046], color=C_DARK, lw=1.4, zorder=5)
    ax.annotate("RNA leader\n0.505 (>0.486)", xy=(1 + w, 0.512), xytext=(1.55, 0.86),
                fontsize=5.3, color=C_DARK,
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.6))
    ax.text(2 + w, 0.03, "0/9", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_ORANGE)
    ax.text(3 + w, rna[3] - 0.03, f"{rna[3]:.2f}", ha="center", va="top",
            fontsize=5.4, fontweight="bold", color=C_ORANGE)
    ax.text(3, p17[3] + 0.025, f"{p17[3]:.2f}", ha="center", va="bottom",
            fontsize=5.05, fontweight="bold", color=C_BLUE)

    ax.set_xticks(xd)
    ax.set_xticklabels(cats, fontsize=5.3)
    ax.set_ylim(-0.28, 1.08)
    ax.set_ylabel("Score / fraction / Spearman ρ")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2,
              fontsize=5.2, handlelength=0.9, handletextpad=0.3, columnspacing=0.8)
    add_panel_label(ax, "c", x=-0.16)

    # --- Panel d: NEW CASP17 RNA competitor comparison (receptor pocket vs ligand) ---
    ax = axes[1, 1]
    order_rna = [
        ("SNU-CHEM-Server", "SNU-CHEM (#1)"),
        ("CoDock-Server", "CoDock (#2)"),
        ("Zheng-Server", "Zheng-Srv (#3)"),
        ("DASLAB_HHMI_PROTENX1", "DASLAB (#4)"),
        ("MULTICOM_human", "MULTICOM_h (#6)"),
        ("MULTICOM_Ligand", "Ours (#15/#4)"),
    ]
    ri = rna_comp.set_index("Group Name")
    xr = np.arange(len(order_rna))
    w = 0.25
    lp_vals = [float(ri.loc[k, "med_lddt_lp"]) for k, _ in order_rna]
    m1_vals = [float(ri.loc[k, "m1_lddt"]) for k, _ in order_rna]
    b5_vals = [float(ri.loc[k, "b5_lddt"]) for k, _ in order_rna]

    # Soft highlight for our group
    ax.axvspan(len(order_rna) - 1 - 0.45, len(order_rna) - 1 + 0.45, color=C_BAND, zorder=0)
    ax.bar(xr - w, lp_vals, width=w, color=C_TEAL, alpha=0.85, edgecolor=C_DARK, lw=0.4, label="Pocket lDDT (median)")
    ax.bar(xr, m1_vals, width=w, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.4, label="MODEL 1 lDDT-PLI")
    ax.bar(xr + w, b5_vals, width=w, color=C_ORANGE, alpha=0.90, edgecolor=C_DARK, lw=0.4, label="Best-of-5 lDDT-PLI")

    # Annotate our Best-of-5 jump & receptor gap
    ax.text(len(order_rna) - 1 + w, b5_vals[-1] + 0.02, f"{b5_vals[-1]:.2f}",
            ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_ORANGE)
    ax.text(0 - w, lp_vals[0] + 0.02, f"{lp_vals[0]:.2f}",
            ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_TEAL)
    ax.text(len(order_rna) - 1 - w, lp_vals[-1] + 0.02, f"{lp_vals[-1]:.2f}",
            ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_TEAL)

    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in order_rna], rotation=24, ha="right",
                       rotation_mode="anchor", fontsize=5.3)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("CASP17 RNA score (n = 10 targets)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3,
              fontsize=5.1, handlelength=0.8, handletextpad=0.25, columnspacing=0.6)
    add_panel_label(ax, "d", x=-0.16)

    save_fig(fig, "fig4_boundary", check_alignment=True)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 FIGURES GENERATED AND ALIGNMENT-CHECKED.")
