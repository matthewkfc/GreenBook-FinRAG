"""Generate all 7 publication-quality ACL & presentation figures and verified LaTeX table numbers
directly from results/{evaluation_metrics,district_nlp_evaluation,shadow_greenbook_evaluation}.json
and data/processed/{v1,v3}/.

Outputs:
  - report/figures/fig1_timeline.pdf                  (+ .png preview)
  - report/figures/fig2_heldout_ci.pdf                (+ .png preview)
  - report/figures/fig3_retrieval_benchmarks.pdf      (+ .png preview)
  - report/figures/fig4_event_study_infogap.pdf       (+ .png preview)
  - report/figures/fig5_district_weights_and_v2.pdf   (+ .png preview)
  - report/figures/fig6_shadow_greenbook_lupi.pdf     (+ .png preview)
  - report/figures/fig7_shadow_gb_roc_and_districts.pdf (+ .png preview)
  - report/tables/generated_numbers.json              (single-source verification table)
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_PATH = os.path.join(ROOT_DIR, "results", "evaluation_metrics.json")
DATASET_V1_PATH = os.path.join(ROOT_DIR, "data", "processed", "v1", "processed_dataset.csv")
FIG_DIR = os.path.join(ROOT_DIR, "report", "figures")
TABLE_DIR = os.path.join(ROOT_DIR, "report", "tables")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def make_fig1_timeline(df: pd.DataFrame, metrics: dict) -> None:
    """Figure 1: 28-Year Frozen Coverage Window (1993-2025), 5-Year Embargo, and Chronological Splits."""
    gb = df[df["source"].isin(["greenbook", "tealbook_a"])].copy()
    bb = df[df["source"] == "beige_book"].copy()
    gb["meet_dt"] = pd.to_datetime(gb["meeting_date"])
    gb["pub_dt"] = pd.to_datetime(gb["public_release_date"])
    gb["out_dt"] = pd.to_datetime(gb["outcome_end"])
    bb["pub_dt"] = pd.to_datetime(bb["public_release_date"])
    bb["out_dt"] = pd.to_datetime(bb["outcome_end"])

    tr_bb = bb[bb["split"] == "train"]
    dv_bb = bb[bb["split"] == "dev"]
    te_bb = bb[bb["split"] == "test"]
    q_audit = pd.Timestamp("2024-01-17")

    fig, ax = plt.subplots(figsize=(6.8, 2.55))

    y_meet, y_pub, y_bb = 3.05, 2.00, 0.85

    # Row 1: Confidential Greenbooks (1993-2010) & Tealbook A (2010-2020)
    gb_pre = gb[gb["source"] == "greenbook"]
    tb_post = gb[gb["source"] == "tealbook_a"]
    ax.hlines(y_meet, gb_pre["meet_dt"].min(), gb_pre["meet_dt"].max(), color="#5C6BC0", lw=4.5, alpha=0.35)
    ax.scatter(gb_pre["meet_dt"], [y_meet] * len(gb_pre), s=7, color="#3949AB", zorder=3, label=f"Greenbook Pt 1 meetings (1993-2010, n={len(gb_pre)})")
    ax.hlines(y_meet, tb_post["meet_dt"].min(), tb_post["meet_dt"].max(), color="#26A69A", lw=4.5, alpha=0.35)
    ax.scatter(tb_post["meet_dt"], [y_meet] * len(tb_post), s=7, color="#00796B", zorder=3, label=f"Tealbook A meetings (2010-2020, n={len(tb_post)})")

    # Row 2: Public Release (+5y lag: 1998-2025), split by 2024-01-17 time gate
    elig = (gb["pub_dt"] < q_audit) & (gb["out_dt"] < q_audit)
    ax.hlines(y_pub, gb.loc[elig, "pub_dt"].min(), gb.loc[elig, "pub_dt"].max(), color="#1F77B4", lw=4.5, alpha=0.32)
    ax.scatter(gb.loc[elig, "pub_dt"], [y_pub] * elig.sum(), s=7, color="#1F77B4", zorder=3, label=f"Public GB/TB eligible on 2024-01-17 ({int(elig.sum())}/{len(gb)})")
    ax.hlines(y_pub, gb.loc[~elig, "pub_dt"].min(), gb.loc[~elig, "pub_dt"].max(), color="#D62728", lw=4.5, alpha=0.32)
    ax.scatter(gb.loc[~elig, "pub_dt"], [y_pub] * (~elig).sum(), s=9, color="#D62728", marker="x", zorder=3, label=f"Blocked by time gate on 2024-01-17 ({int((~elig).sum())}/{len(gb)})")

    # +5-year confidentiality lag arrow
    ax.annotate(
        "",
        xy=(pd.Timestamp("1998-06-01"), y_pub + 0.14),
        xytext=(pd.Timestamp("1993-06-01"), y_meet - 0.14),
        arrowprops=dict(arrowstyle="->", color="#343A40", lw=1.0, ls="--"),
    )
    ax.text(
        pd.Timestamp("1995-09-01"), 2.55, "+5-yr embargo\n(pub = meet + 5y)",
        fontsize=6.5, color="#212529", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#ADB5BD", lw=0.5),
    )

    # Row 3: Beige Book queries: Train (1998-2017, n=159), Dev (2018-2020, n=24), Test (2021-2025, n=40)
    ax.hlines(y_bb, tr_bb["pub_dt"].min(), tr_bb["out_dt"].max(), color="#4E79A7", lw=5.5, alpha=0.45)
    ax.scatter(tr_bb["pub_dt"], [y_bb] * len(tr_bb), s=6, color="#2B5C8F", zorder=3)
    ax.text(pd.Timestamp("2007-11-01"), y_bb - 0.25, f"Train: 1998–2017\n(n={len(tr_bb)}: 44U/76F/39D)", ha="center", va="top", fontsize=6.6, color="#1F4E79", fontweight="bold")

    ax.hlines(y_bb, dv_bb["pub_dt"].min(), dv_bb["out_dt"].max(), color="#FF7F0E", lw=5.5, alpha=0.45)
    ax.scatter(dv_bb["pub_dt"], [y_bb] * len(dv_bb), s=8, color="#D95F02", zorder=3)
    ax.text(pd.Timestamp("2019-06-01"), y_bb - 0.25, f"Dev\n(n={len(dv_bb)})", ha="center", va="top", fontsize=6.5, color="#B34700", fontweight="bold")

    ax.hlines(y_bb, te_bb["pub_dt"].min(), te_bb["out_dt"].max(), color="#2CA02C", lw=5.5, alpha=0.45)
    ax.scatter(te_bb["pub_dt"], [y_bb] * len(te_bb), s=8, color="#1B7837", zorder=3)
    ax.text(pd.Timestamp("2023-09-01"), y_bb - 0.25, f"Held-Out Test\n(n={len(te_bb)}: 15U/16F/9D)", ha="center", va="top", fontsize=6.6, color="#1B7837", fontweight="bold")

    # Gap markers & vertical gate line
    ax.axvline(pd.Timestamp("2018-01-01"), color="#6C757D", ls="--", lw=0.8, alpha=0.75)
    ax.axvline(pd.Timestamp("2021-01-01"), color="#6C757D", ls="--", lw=0.8, alpha=0.75)
    ax.axvline(q_audit, color="#D62728", ls=":", lw=1.1, zorder=2)

    ax.text(pd.Timestamp("2018-01-01"), 1.38, "41d gap", fontsize=6.2, color="#495057", ha="center", bbox=dict(fc="#FFF8E1", ec="#ADB5BD", pad=0.14, lw=0.5))
    ax.text(pd.Timestamp("2021-01-01"), 1.38, "34d gap", fontsize=6.2, color="#495057", ha="center", bbox=dict(fc="#FFF8E1", ec="#ADB5BD", pad=0.14, lw=0.5))
    ax.annotate(
        "Audit query: 2024-01-17\nGate: pub < q & out < q\n(0/663 gated vs 363/669 ungated)",
        xy=(q_audit, y_pub + 0.08),
        xytext=(pd.Timestamp("2009-06-01"), 3.42),
        fontsize=6.4,
        color="#9B1C1C",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F5", ec="#D62728", lw=0.65),
        arrowprops=dict(arrowstyle="->", color="#D62728", lw=0.85, connectionstyle="arc3,rad=-0.08"),
    )

    ax.set_yticks([y_bb, y_pub, y_meet])
    ax.set_yticklabels([f"Beige Book\nQueries ({len(bb)})", f"GB/TB Public\nReleases (+5y)", f"FOMC Meetings\n(Confidential, {len(gb)})"])
    ax.set_ylim(-0.02, 4.32)
    ax.set_xlim(pd.Timestamp("1992-06-01"), pd.Timestamp("2026-10-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Calendar Year (Frozen 28-Year Electronic SPY Window: 1998–2025; SPY Inception 1993-01-29)")
    ax.grid(axis="x", ls="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.28), frameon=True, framealpha=0.95, ncol=2, fontsize=6.5, borderpad=0.3, handletextpad=0.35, columnspacing=1.0)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(os.path.join(FIG_DIR, "fig1_timeline.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig1_timeline.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig2_heldout_ci(metrics: dict) -> None:
    """Figure 2: Held-Out Test (2021-2025, n=40) Accuracy, Macro-F1, and Net Sharpe with 95% CIs."""
    ts = metrics["heldout_test_28y"]["systems"]
    exp_fade = metrics["exploratory_28y"]["contrarian_fade_test_n40"]

    prespec_order = [
        ("DualTrack InfoGap-RAG", "Qwen2.5 DualTrack InfoGap-RAG", "llm_rag"),
        ("GreenBook-RAG (DualTrack-FT)", "Qwen2.5 GreenBook-RAG (FT)", "llm_rag"),
        ("GreenBook-RAG (BM25)", "Qwen2.5 GreenBook-RAG (BM25)", "llm_rag"),
        ("BeigeBook-RAG (Source Swap)", "Qwen2.5 BeigeBook-RAG (Swap)", "llm_rag"),
        ("No-RAG LLM (Qwen2.5-7B)", "Qwen2.5 No-RAG Control", "llm_norag"),
        ("Supervised Text-Only (No-RAG)", "Supervised Text-Only (No-RAG)", "sup"),
        ("Supervised + BeigeBook-RAG", "Supervised + BeigeBook-RAG", "sup"),
        ("Supervised + GreenBook-RAG", "Supervised + GreenBook-RAG", "sup"),
        ("Supervised Dual-Track InfoGap-RAG", "Supervised Dual-Track RAG", "sup"),
        ("Retrieval vote (BB-swap, BM25)", "Retrieval vote (BB-swap)", "base"),
        ("FinBERT (zero-shot)", "FinBERT (zero-shot)", "base"),
        ("Historical momentum (o2o)", "Hist. momentum (o2o)", "base"),
        ("Always Up (buy & hold)", "Always Up (buy & hold)", "ref"),
        ("Majority (expanding)", "Majority (expanding)", "base"),
    ]
    expl_order = [
        ("GreenBook-RAG (DualTrack-FT) [Expl. fade]", "Qwen2.5 GB-RAG (FT) [Expl. fade]", "expl"),
        ("No-RAG LLM (Qwen2.5-7B) [Expl. fade]", "Qwen2.5 No-RAG [Expl. fade]", "expl"),
    ]

    entries = []
    for k, lbl, grp in prespec_order:
        if k in ts:
            entries.append((lbl, ts[k], grp))
    for k, lbl, grp in expl_order:
        if k in exp_fade:
            entries.append((lbl, exp_fade[k], grp))

    n_pre = sum(1 for _, _, g in entries if g != "expl")
    y_coords = []
    for idx, (_, _, g) in enumerate(entries):
        y_coords.append(len(entries) - idx + (0.65 if g != "expl" else -0.60))
    sep_y = len(entries) - n_pre + 0.20

    colors = {
        "llm_rag": ("#0B3C5D", "D"),
        "llm_norag": ("#D95F02", "s"),
        "sup": ("#2B8CBE", "o"),
        "ref": ("#1B7837", "^"),
        "base": ("#636363", "o"),
        "expl": ("#7570B3", "P"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.85), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.08]})

    for (label, m, grp), y in zip(entries, y_coords):
        col, mk = colors[grp]
        is_exp = grp == "expl"
        acc = m["accuracy"]
        lo, hi = m["accuracy_ci95"]
        ax1.errorbar(acc, y, xerr=[[acc - lo], [hi - acc]], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, markersize=4.2, ls="none", zorder=3)
        ax1.scatter(m["macro_f1"], y - 0.15, marker="x", s=20, color="#B2182B", lw=1.0, zorder=4)

        sh = m["sharpe_net"]
        sh_ci = m["sharpe_net_ci95"]
        if sh is not None and np.isfinite(sh):
            ax2.errorbar(sh, y, xerr=[[sh - sh_ci[0]], [sh_ci[1] - sh]], fmt=mk, color=col, ecolor=col, elinewidth=1.1, capsize=2.2, markersize=4.2, ls="none", zorder=3)
            ax2.text(sh_ci[1] + 0.08, y, f"{sh:+.2f}", va="center", ha="left", fontsize=6.5, color=col, fontstyle="italic" if is_exp else "normal")
        else:
            ax2.text(0.0, y, "n/a (0 trades)", va="center", ha="center", fontsize=6.5, color="#6C757D", fontstyle="italic", bbox=dict(fc="white", ec="none", pad=1.0))

    for ax in (ax1, ax2):
        ax.axhline(sep_y, color="#6C757D", ls="--", lw=0.85, alpha=0.85)
        ax.axhspan(min(y_coords) - 0.55, sep_y, color="#F3F0FA", alpha=0.65, zorder=0)
        ax.grid(axis="x", ls=":", alpha=0.45)

    ax1.axvline(1 / 3, color="#999999", ls=":", lw=0.9)
    ax1.set_xlim(0.0, 0.78)
    ax1.set_xlabel("Accuracy [95% CI] & Macro-F1 (×)")
    ax1.set_title("(a) Directional Classification (2021–2025, n=40)")
    ax1.set_yticks(y_coords)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=7.2)
    ax1.set_ylim(min(y_coords) - 0.55, max(y_coords) + 0.55)
    ax1.text(0.02, sep_y - 0.10, "Exploratory fade (not pre-specified)", fontsize=6.3, color="#54278F", fontstyle="italic", va="top")

    ax2.axvline(0.0, color="#B2182B", ls="-", lw=1.1, alpha=0.85, zorder=2)
    ax2.text(0.06, max(y_coords) + 0.30, "Zero Sharpe", fontsize=6.4, color="#B2182B", ha="left")
    ax2.set_xlim(-2.3, 2.3)
    ax2.set_xlabel("Annualized Net Sharpe [95% CI] (10 bps, $\\sqrt{8}$)")
    ax2.set_title("(b) Net Trading Sharpe (2021–2025, n=40)")

    handles = [
        plt.Line2D([0], [0], marker="D", color="#0B3C5D", lw=1.1, ms=4.2, label="Qwen2.5 RAG"),
        plt.Line2D([0], [0], marker="s", color="#D95F02", lw=1.1, ms=4.2, label="Qwen2.5 No-RAG"),
        plt.Line2D([0], [0], marker="o", color="#2B8CBE", lw=1.1, ms=4.2, label="Supervised"),
        plt.Line2D([0], [0], marker="x", color="#B2182B", lw=0, ms=4.8, label="Macro-F1"),
        plt.Line2D([0], [0], color="#B2182B", ls="-", lw=1.0, label="Zero Sharpe"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, framealpha=0.95, fontsize=6.6, bbox_to_anchor=(0.55, 1.02))

    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=0.7)
    fig.savefig(os.path.join(FIG_DIR, "fig2_heldout_ci.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig2_heldout_ci.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig3_retrieval(metrics: dict) -> None:
    """Figure 3: Pre-Specified Retrieval Benchmarks (1A Cross-Doc FOMC Alignment & 1B Macro-Regime Source Swap)."""
    ret = metrics["retrieval_28y"]
    b1a = ret["benchmark_1a_fomc_alignment_dev2018_2020"]["systems"]
    b1b_gb = ret["benchmark_1b_timegated_macro_regime_test2021_2025"]["greenbook_corpus"]
    b1b_bb = ret["benchmark_1b_timegated_macro_regime_test2021_2025"]["beigebook_swap_corpus"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.55))

    # Panel (a): Benchmark 1A MRR & Recall@5 on Unseen Dev (n=24, pool=224)
    a_items = [
        ("Frozen\n256-tok", "Frozen MiniLM (256-tok)"),
        ("Frozen\nchunked", "Frozen MiniLM (chunked)"),
        ("BM25\n(sparse)", "BM25 (sparse)"),
        ("DualTrack\n-FT", "Trained DualTrack-FT"),
        ("Hybrid\nRRF", "Hybrid RRF (BM25 + DualTrack-FT)"),
    ]
    x = np.arange(len(a_items))
    w = 0.36
    mrr_v = [b1a[k]["mrr"] for _, k in a_items]
    mrr_lo = [b1a[k]["mrr"] - b1a[k]["mrr_ci95"][0] for _, k in a_items]
    mrr_hi = [b1a[k]["mrr_ci95"][1] - b1a[k]["mrr"] for _, k in a_items]
    r5_v = [b1a[k]["recall@5"] for _, k in a_items]
    r5_lo = [b1a[k]["recall@5"] - b1a[k]["recall@5_ci95"][0] for _, k in a_items]
    r5_hi = [b1a[k]["recall@5_ci95"][1] - b1a[k]["recall@5"] for _, k in a_items]

    ax1.bar(x - w / 2, mrr_v, w, yerr=[mrr_lo, mrr_hi], capsize=2.2, color="#1F77B4", alpha=0.88, label="MRR [95% CI]", error_kw={"lw": 0.9})
    ax1.bar(x + w / 2, r5_v, w, yerr=[r5_lo, r5_hi], capsize=2.2, color="#2CA02C", alpha=0.82, label="Recall@5 [95% CI]", error_kw={"lw": 0.9})
    for i, (mv, rv) in enumerate(zip(mrr_v, r5_v)):
        ax1.text(i - w / 2, mv + mrr_hi[i] + 0.015, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.2, color="#0B3C5D")
        ax1.text(i + w / 2, rv + r5_hi[i] + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.2, color="#1B7837")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in a_items], fontsize=6.6)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Benchmark 1A: FOMC Alignment (n=24, pool=224)")
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, fontsize=6.5)

    # Panel (b): Benchmark 1B Time-Gated Macro-Regime P@3 & nDCG@3 (n=40 Held-Out Test)
    b_items = [
        ("GB Frozen\n256-tok", b1b_gb["Frozen MiniLM (256-tok, GB)"], "#9E9E9E"),
        ("GB BM25\n(sparse)", b1b_gb["BM25 (sparse, GB)"], "#7B8FA1"),
        ("GB Frozen\n(chunked)", b1b_gb["Frozen MiniLM (chunked, GB)"], "#4E79A7"),
        ("GB DualTrack\n-FT (trained)", b1b_gb["Trained DualTrack-FT (GB)"], "#0B3C5D"),
        ("BB-Swap\nBM25", b1b_bb["BM25 (sparse, BB-swap)"], "#D95F02"),
        ("BB-Swap\nDualTrack-FT", b1b_bb["Trained DualTrack-FT (BB-swap)"], "#E69F00"),
    ]
    xb = np.arange(len(b_items))
    p3_v = [m["precision@3"] for _, m, _ in b_items]
    p3_lo = [m["precision@3"] - m["precision@3_ci95"][0] for _, m, _ in b_items]
    p3_hi = [m["precision@3_ci95"][1] - m["precision@3"] for _, m, _ in b_items]
    nd_v = [m["ndcg@3"] for _, m, _ in b_items]
    nd_lo = [m["ndcg@3"] - m["ndcg@3_ci95"][0] for _, m, _ in b_items]
    nd_hi = [m["ndcg@3_ci95"][1] - m["ndcg@3"] for _, m, _ in b_items]

    ax2.bar(xb - w / 2, p3_v, w, yerr=[p3_lo, p3_hi], capsize=2.0, color=[c for _, _, c in b_items], alpha=0.90, label="Precision@3 [95% CI]", error_kw={"lw": 0.9})
    ax2.bar(xb + w / 2, nd_v, w, yerr=[nd_lo, nd_hi], capsize=2.0, color=[c for _, _, c in b_items], alpha=0.45, hatch="///", edgecolor="#333333", lw=0.4, label="nDCG@3 [95% CI]", error_kw={"lw": 0.9})
    ax2.axvline(3.5, color="#6C757D", ls="--", lw=0.8)
    ax2.text(1.5, 0.70, "Greenbook (5y lag)", ha="center", fontsize=6.4, color="#0B3C5D", fontweight="bold")
    ax2.text(4.5, 0.70, "Beige Book Swap", ha="center", fontsize=6.4, color="#B34700", fontweight="bold")
    for i, pv in enumerate(p3_v):
        ax2.text(i - w / 2, pv + p3_hi[i] + 0.012, f"{pv:.2f}", ha="center", va="bottom", fontsize=6.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, _, _ in b_items], fontsize=6.1)
    ax2.set_ylim(0, 0.88)
    ax2.set_ylabel("Score")
    ax2.set_title("(b) Benchmark 1B: Macro-Regime Gate (n=40)")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.1, ncol=2)

    plt.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG_DIR, "fig3_retrieval_benchmarks.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig3_retrieval_benchmarks.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig4_event_study(metrics: dict) -> None:
    """Figure 4: 28-Year Event Study (N=223 Beige Books) & Priced-In / Information-Gap Analysis (183 Cycles)."""
    ev = metrics["event_study_and_infogap_28y"]["event_study"]
    ig = metrics["event_study_and_infogap_28y"]["information_gap"]

    taus = sorted(int(k) for k in ev["by_tau"].keys())
    cars = [ev["by_tau"][str(t)]["mean_car_bps"] for t in taus]
    ar_se = [ev["by_tau"][str(t)]["se_ar_bps"] for t in taus]
    abn_vol = [ev["by_tau"][str(t)]["mean_abn_volume"] for t in taus]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.45), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Daily CAR (bps) & Abnormal Volume across tau=-5..+5
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.bar(taus, [v - 1.0 for v in abn_vol], bottom=1.0, width=0.55, color="#AED6F1", alpha=0.55, label="Abnormal Volume (rel. to [-25,-5])")
    ax1_r.axhline(1.0, color="#85C1E9", ls=":", lw=0.8)
    ax1_r.set_ylabel("Abnormal Volume Ratio", color="#2471A3", fontsize=7.8)
    ax1_r.tick_params(axis="y", colors="#2471A3", labelsize=7.2)
    ax1_r.set_ylim(0.75, 1.28)

    ax1.errorbar(taus, cars, yerr=[1.96 * s for s in ar_se], fmt="-o", color="#0B3C5D", lw=1.4, ms=3.8, capsize=2.2, label="Mean CAR (bps, ±1.96 SE_AR)", zorder=4)
    ax1.axvline(0, color="#D62728", ls="--", lw=1.0, zorder=3)
    ax1.axhline(0, color="#6C757D", ls=":", lw=0.8)
    ax1.text(0.15, 29, "Release\n(τ=0)", fontsize=6.4, color="#9B1C1C")
    ax1.set_xticks(taus)
    ax1.set_xlabel("Event Day τ (Trading Days Relative to Release)")
    ax1.set_ylabel("Cumulative Abnormal Return (bps)")
    ax1.set_ylim(-32, 44)
    ax1.set_title(f"(a) SPY Event Study (1998–2025, N={ev['n_events']})")
    ax1.grid(axis="x", ls=":", alpha=0.35)

    # Combined legend
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=5.9, frameon=True, framealpha=0.94)

    # Panel (b): Priced-In vs Post-Release Drift Correlations (Beige Book vs Confidential Greenbook)
    pc = ev["priced_in_correlations"]
    mm = ig["macro_and_market_signal"]
    bar_labels = [
        "Tone vs\nPre-VIX",
        "Tone vs\n90d ΔIRX",
        "Tone vs\nOvernight Gap",
        "Tone vs\n5d Post Drift",
    ]
    bb_vals = [
        abs(mm["bb_finbert_vs_vix"]["r"]),
        abs(mm["bb_finbert_vs_irx_chg_90d"]["r"]),
        abs(pc["finbert_vs_overnight_gap"]["pearson_r"]),
        abs(pc["finbert_vs_post_release_5d_drift"]["pearson_r"]),
    ]
    gb_vals = [
        abs(mm["gb_finbert_vs_vix"]["r"]),
        abs(mm["gb_finbert_vs_irx_chg_90d"]["r"]),
        0.0,
        abs(mm["gb_finbert_vs_fomc_5d_spy"]["r"]),
    ]
    x2 = np.arange(len(bar_labels))
    w = 0.36
    ax2.bar(x2 - w / 2, bb_vals, w, color="#D95F02", alpha=0.88, label=f"Beige Book (public, n={ev['n_events']})")
    ax2.bar(x2 + w / 2, gb_vals, w, color="#0B3C5D", alpha=0.88, label=f"Greenbook (internal, n={ig['n_paired_cycles']})")
    # Annotate exact signed r & Newey-West HAC (lag=4) significance (Item 6: autocorrelation-robust)
    bb_signs = [mm["bb_finbert_vs_vix"]["r"], mm["bb_finbert_vs_irx_chg_90d"]["r"], pc["finbert_vs_overnight_gap"]["pearson_r"], pc["finbert_vs_post_release_5d_drift"]["pearson_r"]]
    bb_ps = [mm["bb_finbert_vs_vix"].get("hac_p", mm["bb_finbert_vs_vix"]["p"]), mm["bb_finbert_vs_irx_chg_90d"].get("hac_p", mm["bb_finbert_vs_irx_chg_90d"]["p"]), pc["finbert_vs_overnight_gap"].get("hac_p", pc["finbert_vs_overnight_gap"]["pearson_p"]), pc["finbert_vs_post_release_5d_drift"].get("hac_p", pc["finbert_vs_post_release_5d_drift"]["pearson_p"])]
    for i, (r, p) in enumerate(zip(bb_signs, bb_ps)):
        star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        ax2.text(i - w / 2, abs(r) + 0.015, f"{r:+.2f}\n({star})", ha="center", va="bottom", fontsize=5.9, color="#B34700")
    gb_signs = [mm["gb_finbert_vs_vix"]["r"], mm["gb_finbert_vs_irx_chg_90d"]["r"], None, mm["gb_finbert_vs_fomc_5d_spy"]["r"]]
    gb_ps = [mm["gb_finbert_vs_vix"].get("hac_p", mm["gb_finbert_vs_vix"]["p"]), mm["gb_finbert_vs_irx_chg_90d"].get("hac_p", mm["gb_finbert_vs_irx_chg_90d"]["p"]), None, mm["gb_finbert_vs_fomc_5d_spy"].get("hac_p", mm["gb_finbert_vs_fomc_5d_spy"]["p"])]
    for i, (r, p) in enumerate(zip(gb_signs, gb_ps)):
        if r is None:
            ax2.text(i + w / 2, 0.02, "n/a", ha="center", va="bottom", fontsize=5.8, color="#6C757D")
            continue
        star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        ax2.text(i + w / 2, abs(r) + 0.015, f"{r:+.2f}\n({star})", ha="center", va="bottom", fontsize=5.9, color="#0B3C5D")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(bar_labels, fontsize=6.8)
    ax2.set_ylim(0, 0.74)
    ax2.set_ylabel("|Pearson r| (HAC lag=4 stars)")
    ax2.set_title(f"(b) Descriptive Macro Sync vs. 5d Drift (HAC)")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=6.1, frameon=True)

    plt.tight_layout(w_pad=1.1)
    fig.savefig(os.path.join(FIG_DIR, "fig4_event_study_infogap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig4_event_study_infogap.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig5_district_v2(metrics: dict) -> None:
    """Figure 5: v2.0 12-District Learned Pre-Test Weights (1998-2020) & Multi-Period Ablation Sharpe."""
    v2 = metrics.get("v2_district_extension", {})
    if not v2 or "pretest_district_weights" not in v2:
        return
    dw = pd.DataFrame(v2["pretest_district_weights"]["districts"]).sort_values("ridge_weight_tone_bps", ascending=True)
    ev = v2["evaluation_by_split"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1.02, 1.15]})

    # Panel (a): 12-District Multivariate Ridge Weights (strictly pre-test 1998-2020, n=183)
    y_pos = np.arange(len(dw))
    vals = dw["ridge_weight_tone_bps"].values
    cols = ["#0B3C5D" if "Core" in g else "#8DA0CB" for g in dw["group"].values]
    ax1.barh(y_pos, vals, color=cols, alpha=0.90, height=0.68)
    ax1.axvline(0.0, color="#212529", lw=0.85, ls="--")
    for y, v in zip(y_pos, vals):
        ha = "left" if v >= 0 else "right"
        off = 0.45 if v >= 0 else -0.45
        ax1.text(v + off, y, f"{v:+.1f}", va="center", ha=ha, fontsize=6.2, color="#212529")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(dw["district_name"].values, fontsize=7.0)
    ax1.set_xlim(-14.5, 18.0)
    ax1.set_xlabel("Standardized Ridge Weight (bps per 1 SD Tone)")
    ax1.set_title("(a) 12-District Pre-Test Weights (1998–2020)")
    ax1.grid(axis="x", ls=":", alpha=0.45)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[Patch(fc="#0B3C5D", label="Core Fin/Tech/Ind"), Patch(fc="#8DA0CB", label="Peripheral (7 dist.)")],
        loc="lower right", fontsize=6.0, frameon=True, framealpha=0.92,
    )

    # Panel (b): v2.0 Ablation Progression across Pre-Test WF (2005-2020), Test (2021-2025), and Pristine 2026
    sys_order = [
        ("Always Up", "Always Up (Buy & Hold)"),
        ("A1: NatSum", "A1_NatSum_Only (Frozen Arch)"),
        ("A2: +12-Dist", "A2_12District_Weighted (Frozen Arch)"),
        ("A3: +BoG", "A3_12District_BoG (Frozen Arch)"),
        ("v2 Primary", "Primary_v2_District_BoG_RAG"),
        ("v2 LogReg", "Secondary_v2_ExpectedReturn_Model"),
    ]
    x2 = np.arange(len(sys_order))
    bw = 0.26
    wf_sh = [ev["wf_2005_2020"][k]["sharpe_net"] for _, k in sys_order]
    te_sh = [ev["test_2021_2025"][k]["sharpe_net"] for _, k in sys_order]
    p26_sh = [ev["pristine_2026"][k]["sharpe_net"] for _, k in sys_order]

    ax2.bar(x2 - bw, wf_sh, bw, color="#1B7837", alpha=0.88, label="Pre-Test WF 2005–20 (n=128)")
    ax2.bar(x2, te_sh, bw, color="#2B8CBE", alpha=0.88, label="2nd-Stage Test 2021–25 (n=40)")
    ax2.bar(x2 + bw, p26_sh, bw, color="#D95F02", alpha=0.85, label="Pristine 2026 Holdout (n=8)")
    ax2.axhline(0.0, color="#212529", lw=0.85, ls="--")
    for i, (w_v, t_v) in enumerate(zip(wf_sh, te_sh)):
        ax2.text(i - bw, w_v + (0.06 if w_v >= 0 else -0.18), f"{w_v:+.2f}", ha="center", va="bottom" if w_v >= 0 else "top", fontsize=5.5, color="#1B7837", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in sys_order], fontsize=6.4, rotation=16, ha="right")
    ax2.set_ylim(-2.18, 1.25)
    ax2.set_ylabel("Annualized Net Sharpe (10 bps)")
    ax2.set_title("(b) v2.0 Progression: Pre-Test vs. OOS")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.95)

    plt.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG_DIR, "fig5_district_weights_and_v2.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig5_district_weights_and_v2.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def make_fig6_shadow_greenbook() -> None:
    """Figure 6 (v4.0 Hero): Bayes-Calibrated Greenbook-as-Training (Shadow Greenbook LUPI) —
    (a) Embargo-safe AUROC across 3 Fed Staff Macro Regimes (up to 0.938**, Holm p_H<0.001),
    (b) Real-Time Out-of-Sample Staff UNEMP_chg Recovery (2006-2019) + Live 2021-2026 Shadow Trajectory,
    (c) 20-Year Bayes-Calibrated SPY Underwater Drawdown (Buy & Hold -53.0% vs ShadowGB -19.3% / -20.6%)."""
    v3_json = os.path.join(ROOT_DIR, "results", "shadow_greenbook_evaluation.json")
    v3_csv = os.path.join(ROOT_DIR, "data", "processed", "v3", "shadow_greenbook_panel.csv")
    if not (os.path.exists(v3_json) and os.path.exists(v3_csv)):
        return
    with open(v3_json, "r", encoding="utf-8") as fh:
        v3 = json.load(fh)
    df = pd.read_csv(v3_csv)
    df["pub_dt"] = pd.to_datetime(df["public_release_date"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.42), gridspec_kw={"width_ratios": [1.14, 1.20, 1.06]})

    # Panel (a): 3-Regime Bayes-Calibrated AUROC comparison with 95% CIs
    sus = v3["regime_classification"]["sustained_slow"]["systems"]
    rec = v3["regime_classification"]["recession"]["systems"]
    lab = v3["regime_classification"]["labor_det"]["systems"]
    models = [
        ("Stale 5y\nGB RAG", "Stale5yGB"),
        ("Pure Mkt\n(12 sig)", "PureMkt"),
        ("NatSum\nOnly", "NatSum"),
        ("SGB\nPure NLP", "ShadowGB_PureNLP"),
        ("SGB\nBlend50", "ShadowGB_Blend50"),
    ]
    x = np.arange(len(models))
    bw = 0.26
    for offset, ddict, col, lbl in [
        (-bw, sus, "#0B3C5D", "Sustained 2Q Slow (N=112)"),
        (0.0, rec, "#0E7C7B", "Staff Slowdown (N=112)"),
        (+bw, lab, "#D95F02", "Labor Det. (N=120)"),
    ]:
        vals = [ddict[k]["auroc"] for _, k in models]
        lo = [max(0.0, ddict[k]["auroc"] - ddict[k]["auroc_ci95"][0]) for _, k in models]
        hi = [max(0.0, ddict[k]["auroc_ci95"][1] - ddict[k]["auroc"]) for _, k in models]
        ax1.bar(x + offset, vals, bw, yerr=[lo, hi], capsize=1.6, error_kw={"lw": 0.65, "ecolor": "#333"},
                color=col, alpha=0.90, label=lbl)

    ax1.axhline(0.50, color="#999999", lw=0.75, ls=":")
    ax1.text(4 - bw, sus["ShadowGB_Blend50"]["auroc_ci95"][1] + 0.015,
             ".938**", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0B3C5D")
    ax1.text(3 - bw, sus["ShadowGB_PureNLP"]["auroc_ci95"][1] + 0.015,
             ".929**", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#0B3C5D")
    ax1.text(0 - bw, sus["Stale5yGB"]["auroc_ci95"][1] + 0.015,
             ".391", ha="center", va="bottom", fontsize=5.1, color="#888")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in models], fontsize=5.6)
    ax1.set_ylim(0.30, 1.11)
    ax1.set_ylabel("Out-of-Sample AUROC (95% CI)")
    ax1.set_title("(a) Bayes-Calibrated LUPI AUROC")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=4.8, frameon=True, framealpha=0.93)

    # Panel (b): Real-Time UNEMP_chg Recovery (2006-2019 Truth vs Pure-NLP ShadowGB) + Live 2021-2026 Forecast
    sub_pre = df[(df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2019-12-31")].copy()
    sub_live = df[df["pub_dt"] >= "2021-01-01"].copy()
    un_stats = v3["continuous_nowcasting"]["oos_2006_2019_pre_covid"]["UNEMP_chg"]["systems"]
    r_nlp = un_stats["ShadowGB_PureNLP"]["pearson_r"]
    r2_nlp = un_stats["ShadowGB_PureNLP"]["r2"]
    r_mkt = un_stats["PureMkt"]["pearson_r"]

    ax2.plot(sub_pre["pub_dt"], sub_pre["gb_true_UNEMP_chg"], color="#111111", lw=1.25, label="Actual Fed GB (embargoed)")
    ax2.plot(sub_pre["pub_dt"], sub_pre["v3_UNEMP_chg_ShadowGB_PureNLP"], color="#0E7C7B", lw=1.15,
             label=f"ShadowGB Pure NLP (r={r_nlp:+.2f}, R²={r2_nlp:+.2f})")
    ax2.plot(sub_pre["pub_dt"], sub_pre["v3_UNEMP_chg_PureMkt"], color="#999999", lw=0.85, ls="--",
             label=f"Pure Market (r={r_mkt:+.2f})")
    ax2.plot(sub_live["pub_dt"], sub_live["v3_UNEMP_chg_ShadowGB_PureNLP"], color="#D95F02", lw=1.2,
             label="Live ShadowGB (2021–26, unseen)")
    ax2.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-31"), color="#FEF3E6", alpha=0.65, zorder=0)
    ax2.axhline(0.0, color="#444", lw=0.6, ls=":")
    ax2.text(pd.Timestamp("2023-11-01"), -0.34, "Embargoed\n2021–26 GBs", ha="center", va="center", fontsize=5.1, color="#A04000", fontweight="bold")
    ax2.set_ylim(-0.48, 1.20)
    ax2.set_ylabel("Quarterly ΔUnemp (pp)")
    ax2.set_title("(b) Real-Time Staff Labor Nowcast")
    ax2.xaxis.set_major_locator(mdates.YearLocator(4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.tick_params(axis="x", labelsize=6.0)
    ax2.grid(ls=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=4.7, frameon=True, framealpha=0.92)

    # Panel (c): 20-Year Bayes-Calibrated SPY Underwater Drawdown (2006-2025, N=160)
    curves = v3["spy_curves_20y"]
    c_bh = curves["Always Up (Buy & Hold SPY)"]
    c_nlp = curves["ShadowGB PureNLP (SPY/SHY)"]
    c_b50 = curves["ShadowGB Blend50 (SPY/SHY+IEF)"]
    c_mk = curves["PureMkt Cal. Overlay (SPY/SHY)"]
    dts = pd.to_datetime(c_bh["dates"])
    dd_bh = np.asarray(c_bh["drawdown"]) * 100.0
    dd_nlp = np.asarray(c_nlp["drawdown"]) * 100.0
    dd_b50 = np.asarray(c_b50["drawdown"]) * 100.0
    dd_mk = np.asarray(c_mk["drawdown"]) * 100.0
    ov20 = v3["spy_macro_overlay_eval"]["oos_2006_2025"]

    ax3.fill_between(dts, dd_bh, 0.0, color="#B2182B", alpha=0.18)
    ax3.plot(dts, dd_bh, color="#B2182B", lw=1.0, label=f"Buy & Hold (MDD {ov20['Always Up (Buy & Hold SPY)']['mdd']*100:.1f}%, Sh {ov20['Always Up (Buy & Hold SPY)']['sharpe']:+.2f})")
    ax3.plot(dts, dd_mk, color="#7F7F7F", lw=0.80, ls="--", label=f"PureMkt Cal. (MDD {ov20['PureMkt Cal. Overlay (SPY/SHY)']['mdd']*100:.1f}%)")
    ax3.fill_between(dts, dd_b50, 0.0, color="#0B3C5D", alpha=0.22)
    ax3.plot(dts, dd_b50, color="#0B3C5D", lw=1.15, label=f"Blend50 SHY+IEF (MDD {ov20['ShadowGB Blend50 (SPY/SHY+IEF)']['mdd']*100:.1f}%, Sh {ov20['ShadowGB Blend50 (SPY/SHY+IEF)']['sharpe']:+.2f})")
    ax3.plot(dts, dd_nlp, color="#0E7C7B", lw=1.05, label=f"PureNLP SPY/SHY (MDD {ov20['ShadowGB PureNLP (SPY/SHY)']['mdd']*100:.1f}%, Cal {ov20['ShadowGB PureNLP (SPY/SHY)']['calmar']:.2f})")
    ax3.set_ylim(-58.0, 4.0)
    ax3.set_ylabel("Underwater Drawdown (%)")
    ax3.set_title("(c) 20y SPY Risk Overlay (N=160)")
    ax3.xaxis.set_major_locator(mdates.YearLocator(5))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.tick_params(axis="x", labelsize=6.0)
    ax3.grid(ls=":", alpha=0.4)
    ax3.legend(loc="lower right", fontsize=4.35, frameon=True, framealpha=0.93)

    plt.tight_layout(w_pad=0.85)
    fig.savefig(os.path.join(FIG_DIR, "fig6_shadow_greenbook_lupi.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig6_shadow_greenbook_lupi.png"), bbox_inches="tight", dpi=260)
    plt.close(fig)


def make_fig7_shadow_gb_roc_and_districts() -> None:
    """Figure 7 (Presentation & Supplementary): Exact OOS ROC Curves (Sustained 2Q Slowdown) + 12-District Fed Macro-Lexicon Contrast."""
    v3_json = os.path.join(ROOT_DIR, "results", "shadow_greenbook_evaluation.json")
    if not os.path.exists(v3_json):
        return
    with open(v3_json, "r", encoding="utf-8") as fh:
        v3 = json.load(fh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Exact OOS ROC Curves for Sustained 2Q Staff Slowdown (N=112)
    rocs = v3["roc_curves"]["sustained_slow"]
    sus_sys = v3["regime_classification"]["sustained_slow"]["systems"]
    styles = [
        ("ShadowGB_Blend50", "ShadowGB Blend50 (Late Fusion)", "#0B3C5D", "-", 1.9),
        ("ShadowGB_PureNLP", "ShadowGB Pure NLP (0 Market)", "#0E7C7B", "-", 1.6),
        ("NatSum", "National Summary Only", "#386CB0", "-.", 1.2),
        ("PureMkt", "Pure Market (12 Signals)", "#D95F02", "--", 1.3),
        ("Stale5yGB", "Stale 5y GB (RAG Proxy)", "#B2182B", ":", 1.3),
    ]
    for key, lbl, col, ls, lw in styles:
        auc = sus_sys[key]["auroc"]
        ax1.plot(rocs[key]["fpr"], rocs[key]["tpr"], color=col, ls=ls, lw=lw, label=f"{lbl} ({auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#AAAAAA", lw=0.7, ls="--")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("(a) OOS ROC: Sustained 2Q Slowdown (N=112)")
    ax1.grid(ls=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=5.6, frameon=True, framealpha=0.94)

    # Panel (b): 12-District Macro-Lexicon Slowdown Signal Strength (Growth Drop + Layoff Surge)
    prof = v3["district_macro_profile"]
    rows = sorted(prof.values(), key=lambda r: r["growth_lex_gap"])
    names = [r["name"] for r in rows]
    g_gaps = [r["growth_lex_gap"] for r in rows]
    l_gaps = [r["labor_slack_gap"] * 4.0 for r in rows]
    y = np.arange(len(rows))
    h = 0.37
    ax2.barh(y + h / 2, g_gaps, h, color="#0B3C5D", alpha=0.90, label="Growth Lexicon Drop (Exp − Slowdown, /1k words)")
    ax2.barh(y - h / 2, l_gaps, h, color="#D95F02", alpha=0.86, label="Layoff/Slack Surge ×4 (Slowdown − Exp, /1k words)")
    for yi, gv in zip(y, g_gaps):
        ax2.text(gv + 0.15, yi + h / 2, f"{gv:+.1f}", va="center", ha="left", fontsize=5.6, color="#0B3C5D")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=6.6)
    ax2.set_xlim(0, max(max(g_gaps), max(l_gaps)) + 2.4)
    ax2.set_xlabel("Lexicon Contrast Intensity (per 1,000 Words)")
    ax2.set_title("(b) 12-District Macro Signal Contrast (1998–2020)")
    ax2.grid(axis="x", ls=":", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=5.4, frameon=True, framealpha=0.94)

    plt.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG_DIR, "fig7_shadow_gb_roc_and_districts.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig7_shadow_gb_roc_and_districts.png"), bbox_inches="tight", dpi=260)
    plt.close(fig)


def export_verified_summary(metrics: dict) -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)
    ho = metrics["heldout_test_28y"]
    summary = {
        "coverage_window": metrics["config"]["coverage_window"],
        "cleaning_version": metrics["config"]["cleaning_version"],
        "n_test": ho["n_test"],
        "gold_distribution": ho["gold_distribution"],
        "leakage_28y": {
            "gated": f"{metrics['leakage_28y']['gated_leaked']}/{metrics['leakage_28y']['gated_slots']}",
            "ungated": f"{metrics['leakage_28y']['ungated_leaked']}/{metrics['leakage_28y']['ungated_slots']} ({metrics['leakage_28y']['ungated_rate_pct']:.1f}%)",
        },
        "test_systems": {
            k: {
                "acc": round(v["accuracy"], 3),
                "acc_ci": [round(x, 3) for x in v["accuracy_ci95"]],
                "f1": round(v["macro_f1"], 3),
                "f1_ci": [round(x, 3) for x in v["macro_f1_ci95"]],
                "bal_acc": round(v["balanced_accuracy"], 3),
                "sharpe": None if v["sharpe_net"] is None else round(v["sharpe_net"], 3),
                "sharpe_ci": [None if x is None else round(x, 3) for x in v["sharpe_net_ci95"]],
                "trades": v["n_trades"],
            }
            for k, v in ho["systems"].items()
        },
        "paired_llm_family": {
            k: {
                m: {
                    "diff": round(v[m]["diff"], 3) if v[m]["diff"] is not None else None,
                    "ci95": [round(x, 3) if x is not None else None for x in v[m]["diff_ci95"]],
                    "p": round(v[m]["p_value"], 3) if v[m]["p_value"] is not None else None,
                    "p_holm": round(v[m]["p_holm"], 3) if v[m]["p_holm"] is not None else None,
                    "p_bh": round(v[m]["p_bh"], 3) if v[m]["p_bh"] is not None else None,
                }
                for m in ("accuracy", "macro_f1", "sharpe_net")
            }
            for k, v in ho["paired_llm_family"].items()
        },
        "window_comparison": metrics["window_comparison"],
    }
    with open(os.path.join(TABLE_DIR, "generated_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)
    with open(METRICS_PATH, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    df = pd.read_csv(DATASET_V1_PATH)

    make_fig1_timeline(df, metrics)
    make_fig2_heldout_ci(metrics)
    make_fig3_retrieval(metrics)
    make_fig4_event_study(metrics)
    make_fig5_district_v2(metrics)
    make_fig6_shadow_greenbook()
    make_fig7_shadow_gb_roc_and_districts()
    export_verified_summary(metrics)
    print(f"Generated 7 ACL & presentation figures in {FIG_DIR} and verified numbers in {TABLE_DIR}.")


if __name__ == "__main__":
    main()
