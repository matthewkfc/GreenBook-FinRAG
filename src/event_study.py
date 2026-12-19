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


def _newey_west_ols_test(x: np.ndarray, y: np.ndarray, max_lag: int = 4) -> Dict[str, float]:
    """
    Newey-West (1987) HAC heteroskedasticity- and autocorrelation-consistent OLS test
    of y = a + b * x (standardized to match Pearson r scale) using Bartlett kernel weights.
    Directly addresses time-series autocorrelation in macro variables (VIX, 90d dIRX).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    xs = (x - x.mean()) / max(x.std(ddof=1), 1e-12)
    ys = (y - y.mean()) / max(y.std(ddof=1), 1e-12)
    X = np.column_stack([np.ones(n), xs])
    beta = np.linalg.lstsq(X, ys, rcond=None)[0]
    resid = ys - X @ beta
    Xe = X * resid[:, None]
    # Bartlett-kernel HAC meat matrix S
    S = Xe.T @ Xe
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma = Xe[lag:].T @ Xe[:-lag]
        S = S + w * (gamma + gamma.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    # Small-sample degree-of-freedom adjustment n / (n - 2) matching statsmodels cov_type='HAC'
    cov = (n / max(n - 2, 1)) * (XtX_inv @ S @ XtX_inv)
    se_b = float(np.sqrt(max(cov[1, 1], 1e-15)))
    t_hac = float(beta[1] / se_b)
    p_hac = float(2.0 * stats.t.sf(abs(t_hac), df=max(n - 2, 1)))
    return {"beta_std": float(beta[1]), "hac_se": se_b, "hac_t": t_hac, "hac_p": p_hac, "hac_lag": int(max_lag)}


def _newey_west_mean_test(d: np.ndarray, max_lag: int = 4) -> Dict[str, float]:
    """Newey-West HAC test for H0: E[d] = 0 on an autocorrelated paired-difference series."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    mu = float(d.mean())
    e = d - mu
    s = float(np.dot(e, e))
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        s += 2.0 * w * float(np.dot(e[lag:], e[:-lag]))
    var_mu = max(s / (n * max(n - 1, 1)), 1e-15)
    se_hac = float(np.sqrt(var_mu))
    t_hac = float(mu / se_hac)
    p_hac = float(2.0 * stats.t.sf(abs(t_hac), df=max(n - 1, 1)))
    return {"mean": mu, "hac_se": se_hac, "hac_t": t_hac, "hac_p": p_hac, "hac_lag": int(max_lag)}


def _block_bootstrap_corr(x: np.ndarray, y: np.ndarray, block_len: int = 4, n_boot: int = 10_000, seed: int = 42) -> Dict[str, Any]:
    """Moving-block bootstrap (block_len=4 Beige Books ~= 6 months) preserving serial correlation."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    n_blocks = int(np.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    xb = x[idx]
    yb = y[idx]
    xm = xb - xb.mean(axis=1, keepdims=True)
    ym = yb - yb.mean(axis=1, keepdims=True)
    denom = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    rs = np.where(denom > 1e-12, (xm * ym).sum(axis=1) / denom, 0.0)
    lo, hi = np.percentile(rs, [2.5, 97.5])
    # Two-sided block-bootstrap p-value (share crossing 0 * 2, capped at 1.0)
    obs_r = float(stats.pearsonr(x, y)[0])
    p_two = float(min(1.0, 2.0 * min((rs <= 0).mean(), (rs >= 0).mean())))
    return {"block_len": int(block_len), "block_ci95": [float(lo), float(hi)], "block_p_two_sided": p_two, "obs_r": obs_r}


def _block_bootstrap_mean(d: np.ndarray, block_len: int = 4, n_boot: int = 10_000, seed: int = 42) -> Dict[str, Any]:
    """Moving-block bootstrap 95% CI and two-sided p-value for paired mean difference."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    n_blocks = int(np.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min((means <= 0).mean(), (means >= 0).mean())))
    return {"block_len": int(block_len), "block_ci95": [float(lo), float(hi)], "block_p_two_sided": p_two}


def analyze_event_study(panel: pd.DataFrame, bb_scored: pd.DataFrame) -> Dict[str, Any]:
    """Computes daily CAR, abnormal volume, abnormal volatility (tau=-5..+5) and HAC/block-bootstrap priced-in tests."""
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
        hac = _newey_west_ols_test(x, y, max_lag=4)
        blk = _block_bootstrap_corr(x, y, block_len=4, n_boot=10_000, seed=42)
        return {
            "pearson_r": float(r),
            "pearson_p_iid": float(p),
            "pearson_p": float(p),
            "hac_t": hac["hac_t"],
            "hac_p": hac["hac_p"],
            "hac_lag": hac["hac_lag"],
            "block_ci95": blk["block_ci95"],
            "block_p_two_sided": blk["block_p_two_sided"],
            "spearman_rho": float(rho),
            "spearman_p": float(sp_p),
        }

    # Also test: abs(finbert_net) / uncertainty_rate vs abnormal volatility and volume
    unc = bb_scored["uncertainty_rate"].to_numpy(dtype=float)
    vix = bb_scored["vix_level"].to_numpy(dtype=float)
    irx90 = bb_scored["irx_chg_90d"].to_numpy(dtype=float)

    return {
        "descriptive_exploratory": True,
        "autocorrelation_note": "Macro time-series correlations report Newey-West HAC (lag=4) and moving-block bootstrap (block_len=4, 10,000 resamples) alongside naive i.i.d. p-values; results are descriptive/associational, not causal.",
        "n_events": int(len(bb_scored)),
        "by_tau": by_tau,
        "priced_in_correlations": {
            "finbert_vs_release_day_oc": _corr(s, r_day_oc),
            "finbert_vs_release_day_cc": _corr(s, r_day_cc),
            "finbert_vs_overnight_gap": _corr(s, r_gap),
            "finbert_vs_post_release_5d_drift": _corr(s, r_fwd5),
            "uncertainty_vs_vix": _corr(unc, vix),
            "finbert_vs_vix": _corr(s, vix),
            "finbert_vs_irx_chg_90d": _corr(s, irx90),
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

    # Paired statistical tests + Newey-West HAC & block bootstrap across all matched FOMC cycles
    tone_diff = gap_df["tone_gap_gb_minus_bb"].to_numpy(dtype=float)
    unc_diff = gap_df["unc_gap_gb_minus_bb"].to_numpy(dtype=float)
    t_tone, p_tone = stats.ttest_rel(gap_df["gb_finbert"], gap_df["bb_finbert"])
    w_tone, pw_tone = stats.wilcoxon(tone_diff)
    hac_tone = _newey_west_mean_test(tone_diff, max_lag=4)
    blk_tone = _block_bootstrap_mean(tone_diff, block_len=4, n_boot=10_000, seed=42)
    t_unc, p_unc = stats.ttest_rel(gap_df["gb_unc"], gap_df["bb_unc"])
    hac_unc = _newey_west_mean_test(unc_diff, max_lag=4)
    blk_unc = _block_bootstrap_mean(unc_diff, block_len=4, n_boot=10_000, seed=42)
    t_dove, p_dove = stats.ttest_rel(gap_df["gb_dove"], gap_df["bb_dove"])
    t_hawk, p_hawk = stats.ttest_rel(gap_df["gb_hawk"], gap_df["bb_hawk"])
    r_bb_gb_tone, p_bb_gb_tone = stats.pearsonr(gap_df["bb_finbert"], gap_df["gb_finbert"])

    # Does the internal Greenbook track macroeconomic stress (VIX / policy rate shifts) more strongly than Beige Book?
    def _pair_corr(x, y):
        r, p = stats.pearsonr(x, y)
        hac = _newey_west_ols_test(x, y, max_lag=4)
        blk = _block_bootstrap_corr(x, y, block_len=4, n_boot=10_000, seed=42)
        return {"r": float(r), "p": float(p), "hac_t": hac["hac_t"], "hac_p": hac["hac_p"], "block_ci95": blk["block_ci95"], "block_p": blk["block_p_two_sided"]}

    bb_vix_c = _pair_corr(gap_df["bb_finbert"], gap_df["vix_level"])
    gb_vix_c = _pair_corr(gap_df["gb_finbert"], gap_df["vix_level"])
    bb_irx_c = _pair_corr(gap_df["bb_finbert"], gap_df["irx_chg_90d"])
    gb_irx_c = _pair_corr(gap_df["gb_finbert"], gap_df["irx_chg_90d"])
    gap_5d_c = _pair_corr(gap_df["tone_gap_gb_minus_bb"], gap_df["gb_contemp_5d_ret"])
    gb_5d_c = _pair_corr(gap_df["gb_finbert"], gap_df["gb_contemp_5d_ret"])

    # Save pair table for downstream visualization
    os.makedirs(os.path.dirname(INFO_GAP_PAIRS_CSV), exist_ok=True)
    gap_df.to_csv(INFO_GAP_PAIRS_CSV, index=False)

    return {
        "descriptive_exploratory": True,
        "n_paired_cycles": int(len(gap_df)),
        "span": [str(gap_df["bb_date"].min()), str(gap_df["bb_date"].max())],
        "finbert_tone": {
            "bb_mean": float(gap_df["bb_finbert"].mean()),
            "gb_mean": float(gap_df["gb_finbert"].mean()),
            "diff_gb_minus_bb_mean": float(tone_diff.mean()),
            "diff_std": float(tone_diff.std(ddof=1)),
            "paired_t": float(t_tone),
            "paired_p": float(p_tone),
            "hac_t": hac_tone["hac_t"],
            "hac_p": hac_tone["hac_p"],
            "block_ci95": blk_tone["block_ci95"],
            "block_p": blk_tone["block_p_two_sided"],
            "wilcoxon_p": float(pw_tone),
            "pearson_r_bb_vs_gb": float(r_bb_gb_tone),
            "pearson_p_bb_vs_gb": float(p_bb_gb_tone),
        },
        "lexical_divergence": {
            "uncertainty_bb_mean": float(gap_df["bb_unc"].mean()),
            "uncertainty_gb_mean": float(gap_df["gb_unc"].mean()),
            "uncertainty_ratio_bb_over_gb": float(gap_df["bb_unc"].mean() / max(gap_df["gb_unc"].mean(), 1e-12)),
            "uncertainty_paired_t": float(t_unc),
            "uncertainty_paired_p": float(p_unc),
            "uncertainty_hac_t": hac_unc["hac_t"],
            "uncertainty_hac_p": hac_unc["hac_p"],
            "uncertainty_block_ci95": blk_unc["block_ci95"],
            "uncertainty_block_p": blk_unc["block_p_two_sided"],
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
            "bb_finbert_vs_vix": bb_vix_c,
            "gb_finbert_vs_vix": gb_vix_c,
            "bb_finbert_vs_irx_chg_90d": bb_irx_c,
            "gb_finbert_vs_irx_chg_90d": gb_irx_c,
            "tone_gap_vs_fomc_5d_spy": gap_5d_c,
            "gb_finbert_vs_fomc_5d_spy": gb_5d_c,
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
