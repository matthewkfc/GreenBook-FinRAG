"""
src/event_study.py
Exploratory Data Analysis, Market Event Study (Proposal Task 3), and Quantitative
Greenbook-Beige Book Information-Gap Analysis (directly addressing TA feedback on
whether public Beige Book information is already priced in).

Outputs:
  - data/interim/finbert_scores_v1.csv (git-ignored; document-level ProsusAI/finbert probabilities)
  - results/event_study_and_infogap.json (reproducible summary statistics for tables and figures)
"""

import json
import os
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_cleaning import (
    CLEANING_VERSION,
    COVERAGE_WINDOW_ID,
    EVENT_STUDY_V1_CSV,
    INTERIM_DIR,
    PROCESSED_V1_CSV,
    load_v1_compat,
)
from src.runtime import get_run_env, resolve_device

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINBERT_CACHE_CSV = os.path.join(INTERIM_DIR, "finbert_scores_v1.csv")
INFO_GAP_PAIRS_CSV = os.path.join(INTERIM_DIR, "information_gap_pairs_v1.csv")
EVENT_STUDY_JSON = os.path.join(ROOT_DIR, "results", "event_study_and_infogap.json")

# Chronological 3-way split boundaries (strictly non-overlapping with >=30-day gaps)
TRAIN_BEFORE = "2018-01-01"   # 1998-2017 Train Beige Books
DEV_BEFORE = "2021-01-01"     # 2018-2020 Dev Beige Books (n=24)
# Held-out Test: >= 2021-01-01 (2021-2025, n=40 Beige Books)

# Domain lexicons (transparent, pre-specified macro-communication categories)
UNCERTAINTY_WORDS = {
    "uncertain", "uncertainty", "uncertainties", "risk", "risks", "volatile",
    "volatility", "cautious", "caution", "concern", "concerns", "concerned",
    "tentative", "mixed", "unclear", "ambiguous", "downside", "headwind", "headwinds",
}
INFLATION_HAWK_WORDS = {
    "inflation", "inflationary", "prices", "wage", "wages", "tight", "tightening",
    "tightness", "shortage", "shortages", "pressures", "elevated", "hawkish",
    "overheating", "tariff", "tariffs", "input", "costs",
}
RECESSION_DOVE_WORDS = {
    "recession", "contraction", "declined", "declining", "slowdown", "slowing",
    "sluggish", "weak", "weakness", "soft", "softening", "layoffs", "unemployment",
    "deteriorated", "deterioration", "downturn", "slack", "accommodative",
}


def _split_sentences(text: str, min_chars: int = 20) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", str(text))
    sentences = [s.strip() for s in sentences if len(s.strip()) >= min_chars]
    return sentences or [str(text)]


def _lexicon_rate(text: str, vocab: set) -> float:
    tokens = re.findall(r"[a-z]+", str(text).lower())
    if not tokens:
        return 0.0
    return float(sum(1 for t in tokens if t in vocab) / len(tokens))


def compute_finbert_scores_all(
    df: pd.DataFrame,
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 32,
    force: bool = False,
) -> pd.DataFrame:
    """Computes sentence-averaged ProsusAI/finbert sentiment probabilities on configured compute device."""
    if os.path.exists(FINBERT_CACHE_CSV) and not force:
        cached = pd.read_csv(FINBERT_CACHE_CSV)
        if len(cached) == len(df) and set(cached["doc_id"]) == set(df["doc_id"]):
            return cached

    device = resolve_device()
    print(f"[FinBERT] Scoring all {len(df)} Federal Reserve documents on device={device} (RUN_ENV={get_run_env()})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    id2label = {int(i): str(lbl).lower() for i, lbl in model.config.id2label.items()}
    class_names = [id2label[i] for i in range(len(id2label))]

    records = []
    for _, row in df.iterrows():
        sents = _split_sentences(row["text"])
        batches = []
        for start in range(0, len(sents), batch_size):
            enc = tokenizer(
                sents[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = model(**enc).logits
            batches.append(torch.softmax(logits, dim=-1).cpu().numpy())
        mean_p = np.vstack(batches).mean(axis=0)
        p_map = {name: float(mean_p[j]) for j, name in enumerate(class_names)}
        # Net polarity score in [-1, +1]
        net_sent = p_map["positive"] - p_map["negative"]
        records.append(
            {
                "doc_id": row["doc_id"],
                "source": row["source"],
                "p_positive": round(p_map["positive"], 6),
                "p_negative": round(p_map["negative"], 6),
                "p_neutral": round(p_map["neutral"], 6),
                "finbert_net": round(net_sent, 6),
                "uncertainty_rate": round(_lexicon_rate(row["text"], UNCERTAINTY_WORDS), 6),
                "hawk_rate": round(_lexicon_rate(row["text"], INFLATION_HAWK_WORDS), 6),
                "dove_rate": round(_lexicon_rate(row["text"], RECESSION_DOVE_WORDS), 6),
                "lex_net": round(
                    _lexicon_rate(row["text"], INFLATION_HAWK_WORDS)
                    - _lexicon_rate(row["text"], RECESSION_DOVE_WORDS),
                    6,
                ),
            }
        )

    os.makedirs(os.path.dirname(FINBERT_CACHE_CSV), exist_ok=True)
    out = pd.DataFrame(records)
    out.to_csv(FINBERT_CACHE_CSV, index=False)
    print(f"[FinBERT] Saved {len(out)} scored documents to {FINBERT_CACHE_CSV}")
    return out


def analyze_splits(bb: pd.DataFrame) -> Dict[str, Any]:
    q = pd.to_datetime(bb["public_release_date"])
    train = bb[q < TRAIN_BEFORE]
    dev = bb[(q >= TRAIN_BEFORE) & (q < DEV_BEFORE)]
    test = bb[q >= DEV_BEFORE]

    gap_train_dev = int((pd.to_datetime(dev["public_release_date"]).min() - pd.to_datetime(train["outcome_end_date"]).max()).days)
    gap_dev_test = int((pd.to_datetime(test["public_release_date"]).min() - pd.to_datetime(dev["outcome_end_date"]).max()).days)

    def _desc(sub: pd.DataFrame) -> Dict[str, Any]:
        return {
            "n": int(len(sub)),
            "start": str(sub["public_release_date"].min()),
            "end": str(sub["public_release_date"].max()),
            "gold_labels": sub["target_label"].value_counts().to_dict(),
            "policy_regimes": sub["policy_regime"].value_counts().to_dict(),
            "mean_5d_return": float(sub["forward_5d_return"].mean()),
            "std_5d_return": float(sub["forward_5d_return"].std(ddof=1)),
            "pct_positive": float((sub["forward_5d_return"] > 0).mean()),
            "paired_with_gb": int((sub["paired_doc_id"].astype(str).str.len() > 0).sum()),
        }

    return {
        "train_before": TRAIN_BEFORE,
        "dev_before": DEV_BEFORE,
        "gap_train_to_dev_days": gap_train_dev,
        "gap_dev_to_test_days": gap_dev_test,
        "train": _desc(train),
        "dev": _desc(dev),
        "test": _desc(test),
    }


def analyze_event_study(panel: pd.DataFrame, bb_scored: pd.DataFrame) -> Dict[str, Any]:
    """Computes daily CAR, abnormal volume, abnormal volatility (tau=-5..+5) and priced-in tests."""
    by_tau: Dict[str, Dict[str, Any]] = {}
    for tau, grp in panel.groupby("tau"):
        ar = grp["abnormal_ret"].to_numpy(dtype=float)
        car = grp["car"].to_numpy(dtype=float)
        av = grp["abn_volume"].to_numpy(dtype=float)
        avol = grp["abn_intraday_vol"].to_numpy(dtype=float)
        t_ar, p_ar = stats.ttest_1samp(ar, 0.0)
        t_av, p_av = stats.ttest_1samp(av, 1.0)
        t_avol, p_avol = stats.ttest_1samp(avol, 1.0)
        by_tau[str(int(tau))] = {
            "n": int(len(grp)),
            "mean_ar_bps": float(ar.mean() * 1e4),
            "se_ar_bps": float(ar.std(ddof=1) / np.sqrt(len(ar)) * 1e4),
            "t_ar": float(t_ar),
            "p_ar": float(p_ar),
            "mean_car_bps": float(car.mean() * 1e4),
            "mean_abn_volume": float(av.mean()),
            "t_abn_volume_vs_1": float(t_av),
            "p_abn_volume_vs_1": float(p_av),
            "mean_abn_intraday_vol": float(avol.mean()),
            "t_abn_intraday_vol_vs_1": float(t_avol),
            "p_abn_intraday_vol_vs_1": float(p_avol),
        }

    # Priced-in absorption tests across all 160 Beige Books:
    # Does Beige Book sentiment correlate with Release-Day return vs Post-Release 5-day drift?
    s = bb_scored["finbert_net"].to_numpy(dtype=float)
    r_day_oc = bb_scored["release_day_ret_oc"].to_numpy(dtype=float)
    r_day_cc = bb_scored["release_day_ret_cc"].to_numpy(dtype=float)
    r_gap = bb_scored["overnight_gap_ret"].to_numpy(dtype=float)
    r_fwd5 = bb_scored["forward_5d_return"].to_numpy(dtype=float)
    vol_t = bb_scored["abnormal_intraday_vol_T"].to_numpy(dtype=float)

    def _corr(x, y):
        r, p = stats.pearsonr(x, y)
        rho, sp_p = stats.spearmanr(x, y)
        return {"pearson_r": float(r), "pearson_p": float(p), "spearman_rho": float(rho), "spearman_p": float(sp_p)}

    # Also test: abs(finbert_net) / uncertainty_rate vs abnormal volatility and volume
    unc = bb_scored["uncertainty_rate"].to_numpy(dtype=float)
    vix = bb_scored["vix_level"].to_numpy(dtype=float)

    return {
        "n_events": int(len(bb_scored)),
        "by_tau": by_tau,
        "priced_in_correlations": {
            "finbert_vs_release_day_oc": _corr(s, r_day_oc),
            "finbert_vs_release_day_cc": _corr(s, r_day_cc),
            "finbert_vs_overnight_gap": _corr(s, r_gap),
            "finbert_vs_post_release_5d_drift": _corr(s, r_fwd5),
            "uncertainty_vs_vix": _corr(unc, vix),
            "finbert_vs_vix": _corr(s, vix),
            "uncertainty_vs_abn_intraday_vol_T": _corr(unc, vol_t),
        },
    }


def analyze_information_gap(df: pd.DataFrame, scores: pd.DataFrame) -> Dict[str, Any]:
    """
    Quantifies the systematic linguistic, sentiment, and predictive 'Information Gap'
    between 120 matched FOMC cycles (2006-2020): public Beige Book vs confidential Greenbook.
    """
    from sentence_transformers import SentenceTransformer

    merged = df.merge(scores.drop(columns=["source"]), on="doc_id", how="left")
    by_id = merged.set_index("doc_id")
    bb_paired = merged[(merged["source"] == "BeigeBook") & (merged["paired_doc_id"].astype(str).str.len() > 0)].copy()

    enc = SentenceTransformer("all-MiniLM-L6-v2", device=resolve_device())
    bb_vecs = enc.encode(bb_paired["text"].tolist(), normalize_embeddings=True, show_progress_bar=False)
    gb_texts = [str(by_id.loc[gid, "text"]) for gid in bb_paired["paired_doc_id"]]
    gb_vecs = enc.encode(gb_texts, normalize_embeddings=True, show_progress_bar=False)
    cos_same_cycle = np.sum(bb_vecs * gb_vecs, axis=1)

    # Random cross-cycle baseline cosine similarity
    sim_mat = bb_vecs @ gb_vecs.T
    off_diag = sim_mat[~np.eye(len(bb_paired), dtype=bool)]

    rows = []
    for i, (_, r) in enumerate(bb_paired.iterrows()):
        gid = str(r["paired_doc_id"])
        g = by_id.loc[gid]
        rows.append(
            {
                "bb_id": r["doc_id"],
                "gb_id": gid,
                "bb_date": r["public_release_date"],
                "gb_meeting_date": g["meeting_date"],
                "gb_public_release_date": g["public_release_date"],
                "policy_regime": r["policy_regime"],
                "bb_finbert": float(r["finbert_net"]),
                "gb_finbert": float(g["finbert_net"]),
                "tone_gap_gb_minus_bb": float(g["finbert_net"] - r["finbert_net"]),
                "bb_unc": float(r["uncertainty_rate"]),
                "gb_unc": float(g["uncertainty_rate"]),
                "unc_gap_gb_minus_bb": float(g["uncertainty_rate"] - r["uncertainty_rate"]),
                "bb_dove": float(r["dove_rate"]),
                "gb_dove": float(g["dove_rate"]),
                "bb_hawk": float(r["hawk_rate"]),
                "gb_hawk": float(g["hawk_rate"]),
                "cos_sim_same_cycle": float(cos_same_cycle[i]),
                "bb_5d_ret": float(r["forward_5d_return"]),
                "gb_contemp_5d_ret": float(g["contemp_5d_return"]),
                "vix_level": float(r["vix_level"]),
                "irx_chg_90d": float(r["irx_chg_90d"]),
            }
        )
    gap_df = pd.DataFrame(rows)

    # Paired statistical tests across all 120 FOMC cycles
    t_tone, p_tone = stats.ttest_rel(gap_df["gb_finbert"], gap_df["bb_finbert"])
    w_tone, pw_tone = stats.wilcoxon(gap_df["gb_finbert"] - gap_df["bb_finbert"])
    t_unc, p_unc = stats.ttest_rel(gap_df["gb_unc"], gap_df["bb_unc"])
    t_dove, p_dove = stats.ttest_rel(gap_df["gb_dove"], gap_df["bb_dove"])
    t_hawk, p_hawk = stats.ttest_rel(gap_df["gb_hawk"], gap_df["bb_hawk"])
    r_bb_gb_tone, p_bb_gb_tone = stats.pearsonr(gap_df["bb_finbert"], gap_df["gb_finbert"])

    # Does the internal Greenbook track macroeconomic stress (VIX / policy rate shifts) more strongly than Beige Book?
    r_bb_vix, p_bb_vix = stats.pearsonr(gap_df["bb_finbert"], gap_df["vix_level"])
    r_gb_vix, p_gb_vix = stats.pearsonr(gap_df["gb_finbert"], gap_df["vix_level"])
    r_bb_irx, p_bb_irx = stats.pearsonr(gap_df["bb_finbert"], gap_df["irx_chg_90d"])
    r_gb_irx, p_gb_irx = stats.pearsonr(gap_df["gb_finbert"], gap_df["irx_chg_90d"])
    r_gap_gb5d, p_gap_gb5d = stats.pearsonr(gap_df["tone_gap_gb_minus_bb"], gap_df["gb_contemp_5d_ret"])
    r_gb_contemp, p_gb_contemp = stats.pearsonr(gap_df["gb_finbert"], gap_df["gb_contemp_5d_ret"])

    # Save pair table for downstream visualization
    os.makedirs(os.path.dirname(INFO_GAP_PAIRS_CSV), exist_ok=True)
    gap_df.to_csv(INFO_GAP_PAIRS_CSV, index=False)

    return {
        "n_paired_cycles": int(len(gap_df)),
        "span": [str(gap_df["bb_date"].min()), str(gap_df["bb_date"].max())],
        "finbert_tone": {
            "bb_mean": float(gap_df["bb_finbert"].mean()),
            "gb_mean": float(gap_df["gb_finbert"].mean()),
            "diff_gb_minus_bb_mean": float(gap_df["tone_gap_gb_minus_bb"].mean()),
            "diff_std": float(gap_df["tone_gap_gb_minus_bb"].std(ddof=1)),
            "paired_t": float(t_tone),
            "paired_p": float(p_tone),
            "wilcoxon_p": float(pw_tone),
            "pearson_r_bb_vs_gb": float(r_bb_gb_tone),
            "pearson_p_bb_vs_gb": float(p_bb_gb_tone),
        },
        "lexical_divergence": {
            "uncertainty_bb_mean": float(gap_df["bb_unc"].mean()),
            "uncertainty_gb_mean": float(gap_df["gb_unc"].mean()),
            "uncertainty_paired_t": float(t_unc),
            "uncertainty_paired_p": float(p_unc),
            "dove_bb_mean": float(gap_df["bb_dove"].mean()),
            "dove_gb_mean": float(gap_df["gb_dove"].mean()),
            "dove_paired_t": float(t_dove),
            "dove_paired_p": float(p_dove),
            "hawk_bb_mean": float(gap_df["bb_hawk"].mean()),
            "hawk_gb_mean": float(gap_df["gb_hawk"].mean()),
            "hawk_paired_t": float(t_hawk),
            "hawk_paired_p": float(p_hawk),
        },
        "embedding_alignment_frozen_minilm": {
            "same_cycle_mean_cos": float(cos_same_cycle.mean()),
            "off_cycle_mean_cos": float(off_diag.mean()),
            "delta_cos": float(cos_same_cycle.mean() - off_diag.mean()),
        },
        "macro_and_market_signal": {
            "bb_finbert_vs_vix": {"r": float(r_bb_vix), "p": float(p_bb_vix)},
            "gb_finbert_vs_vix": {"r": float(r_gb_vix), "p": float(p_gb_vix)},
            "bb_finbert_vs_irx_chg_90d": {"r": float(r_bb_irx), "p": float(p_bb_irx)},
            "gb_finbert_vs_irx_chg_90d": {"r": float(r_gb_irx), "p": float(p_gb_irx)},
            "tone_gap_vs_fomc_5d_spy": {"r": float(r_gap_gb5d), "p": float(p_gap_gb5d)},
            "gb_finbert_vs_fomc_5d_spy": {"r": float(r_gb_contemp), "p": float(p_gb_contemp)},
        },
        "by_policy_regime": {
            reg: {
                "n": int(len(g)),
                "bb_finbert": float(g["bb_finbert"].mean()),
                "gb_finbert": float(g["gb_finbert"].mean()),
                "tone_gap": float(g["tone_gap_gb_minus_bb"].mean()),
            }
            for reg, g in gap_df.groupby("policy_regime")
        },
    }


def main() -> None:
    df = load_v1_compat(PROCESSED_V1_CSV)
    panel = pd.read_csv(EVENT_STUDY_V1_CSV)
    scores = compute_finbert_scores_all(df)
    bb_scored = df[df["source"] == "BeigeBook"].merge(scores.drop(columns=["source"]), on="doc_id", how="left")

    splits = analyze_splits(bb_scored)
    ev = analyze_event_study(panel, bb_scored)
    gap = analyze_information_gap(df, scores)

    out = {
        "metadata": {
            "cleaning_version": CLEANING_VERSION,
            "coverage_window": COVERAGE_WINDOW_ID,
            "run_env": get_run_env(),
            "device": resolve_device(),
            "total_docs": int(len(df)),
            "n_greenbook_tealbook": int((df["source"] == "Greenbook").sum()),
            "n_beigebook": int((df["source"] == "BeigeBook").sum()),
        },
        "splits": splits,
        "event_study": ev,
        "information_gap": gap,
    }
    os.makedirs(os.path.dirname(EVENT_STUDY_JSON), exist_ok=True)
    with open(EVENT_STUDY_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n=== CHRONOLOGICAL 3-WAY SPLIT SUMMARY ({COVERAGE_WINDOW_ID}, N={len(bb_scored)} Beige Books) ===")
    for k in ("train", "dev", "test"):
        s = splits[k]
        print(f"  {k.upper():5s}: n={s['n']:3d} ({s['start']} -> {s['end']}) | gold={s['gold_labels']} | regimes={s['policy_regimes']} | mean5d={s['mean_5d_return']*100:+.2f}% | pos={s['pct_positive']*100:.1f}%")
    print(f"  Gaps: train->dev = {splits['gap_train_to_dev_days']} days | dev->test = {splits['gap_dev_to_test_days']} days")

    print(f"\n=== EVENT STUDY (N={ev['n_events']} Beige Books, tau=-2..+5) ===")
    for tau in ["-2", "-1", "0", "1", "2", "5"]:
        x = ev["by_tau"][tau]
        print(f"  tau={int(tau):+d}: AR={x['mean_ar_bps']:+6.1f} bps (p={x['p_ar']:.3f}) | CAR={x['mean_car_bps']:+6.1f} bps | AbnVol={x['mean_abn_volume']:.3f} (p={x['p_abn_volume_vs_1']:.4f}) | AbnRange={x['mean_abn_intraday_vol']:.3f} (p={x['p_abn_intraday_vol_vs_1']:.4f})")
    print("  Priced-in correlations:")
    for name, c in ev["priced_in_correlations"].items():
        print(f"    {name:36s}: r={c['pearson_r']:+.3f} (p={c['pearson_p']:.4f}) | rho={c['spearman_rho']:+.3f} (p={c['spearman_p']:.4f})")

    print(f"\n=== QUANTITATIVE INFORMATION GAP (N={gap['n_paired_cycles']} Matched FOMC Cycles, {gap['span'][0][:4]}-{gap['span'][1][:4]}) ===")
    ft = gap["finbert_tone"]
    print(f"  FinBERT Net Tone: BeigeBook={ft['bb_mean']:+.3f}, Greenbook={ft['gb_mean']:+.3f}, Gap(GB-BB)={ft['diff_gb_minus_bb_mean']:+.3f} (paired t={ft['paired_t']:+.2f}, p={ft['paired_p']:.2e}, Wilcoxon p={ft['wilcoxon_p']:.2e}) | corr(BB,GB)={ft['pearson_r_bb_vs_gb']:+.3f} (p={ft['pearson_p_bb_vs_gb']:.2e})")
    ld = gap["lexical_divergence"]
    print(f"  Uncertainty rate: BB={ld['uncertainty_bb_mean']*100:.2f}%, GB={ld['uncertainty_gb_mean']*100:.2f}% (t={ld['uncertainty_paired_t']:+.2f}, p={ld['uncertainty_paired_p']:.2e})")
    print(f"  Hawkish/Infl    : BB={ld['hawk_bb_mean']*100:.2f}%, GB={ld['hawk_gb_mean']*100:.2f}% (t={ld['hawk_paired_t']:+.2f}, p={ld['hawk_paired_p']:.2e})")
    print(f"  Dovish/Slowdown : BB={ld['dove_bb_mean']*100:.2f}%, GB={ld['dove_gb_mean']*100:.2f}% (t={ld['dove_paired_t']:+.2f}, p={ld['dove_paired_p']:.2e})")
    mm = gap["macro_and_market_signal"]
    print(f"  Macro correlation with VIX     : BB r={mm['bb_finbert_vs_vix']['r']:+.3f} (p={mm['bb_finbert_vs_vix']['p']:.2e}) vs GB r={mm['gb_finbert_vs_vix']['r']:+.3f} (p={mm['gb_finbert_vs_vix']['p']:.2e})")
    print(f"  Macro correlation with dIRX90d : BB r={mm['bb_finbert_vs_irx_chg_90d']['r']:+.3f} (p={mm['bb_finbert_vs_irx_chg_90d']['p']:.2e}) vs GB r={mm['gb_finbert_vs_irx_chg_90d']['r']:+.3f} (p={mm['gb_finbert_vs_irx_chg_90d']['p']:.2e})")
    print(f"  FOMC 5d SPY vs Tone Gap        : r={mm['tone_gap_vs_fomc_5d_spy']['r']:+.3f} (p={mm['tone_gap_vs_fomc_5d_spy']['p']:.4f})")
    print(f"  Frozen MiniLM cos sim          : same-cycle={gap['embedding_alignment_frozen_minilm']['same_cycle_mean_cos']:.3f} vs off-cycle={gap['embedding_alignment_frozen_minilm']['off_cycle_mean_cos']:.3f}")
    print(f"Saved full analysis to {EVENT_STUDY_JSON}")


if __name__ == "__main__":
    main()
