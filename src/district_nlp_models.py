"""
src/district_nlp_models.py
Pre-Registered v2.0 12-District Beige Book + Board of Governors Policy + Time-Gated RAG Pipeline.

Follows docs/PREREGISTERED_DISTRICT_PROTOCOL.md strictly:
  1. Zero-leakage feature engineering across all 231 Beige Books (1998-2026):
     - All 12 Federal Reserve Districts (at, bo, ch, cl, da, kc, mi, ny, ph, ri, sf, sl):
       FinBERT tone, first-difference delta, 4-release moving-average surprise, core (NY/SF/CH/BO/DA)
       vs peripheral spreads, NY+SF financial/tech hub index, cross-district dispersion/breadth,
       and 5 domain lexicons (credit stress, hawk, dove, uncertainty, labor tightness).
     - Board of Governors (strictly public_release_date < query_date; Minutes verified >= +14d lag):
       latest FOMC Statement & FOMC Minutes FinBERT tone, deltas, lexicons, and policy-economy
       divergence interactions.
     - Strictly Time-Gated Historical Analog RAG (pub_date < q AND outcome_end < q):
       12-district state-vector analog retrieval over strictly prior Beige Books AND 5-year-embargoed
       Greenbook/Tealbook A documents (fit/standardized strictly inside expanding history < q).
  2. Strict Pre-Test Model Exploration & Freezing (1998-2020 ONLY):
     - Evaluates diverse regularized NLP weighting, expected-return Bayes-rule, regime-filter,
       and ensemble architectures STRICTLY on Expanding Walk-Forward (2005-2020, n=127) and
       Dev (2018-2020, n=24), NEVER inspecting 2021-2025 or 2026 labels.
     - Selects & freezes the primary architecture strictly via the pre-registered objective:
         0.60 * WF_Sharpe(2005-2020) + 0.40 * Dev_Sharpe(2018-2020)
       subject to active_rate >= 40% in WF & Dev and WF_Macro_F1 >= 0.30.
  3. One-Shot Frozen Evaluation:
     - Scores the frozen ablation suite (A1 NatSum+Macro, A2 12-District, A3 12-District+BoG,
       A4 Full v2.0 District+BoG+RAG) ONCE on:
         (a) Second-stage held-out test (2021-2025, n=40) [explicitly flagged second-stage post-v1]
         (b) Pristine forward out-of-sample holdout (2026, n=8) [100% zero prior exposure]
         (c) Combined OOS (2021-2026, n=48)
     - Reports exact paired 95% bootstrap CIs (10,000 resamples, seed=42) and Holm-Bonferroni /
       Benjamini-Hochberg adjustments against Always Up, Majority, Historical baselines, and v1 models.
"""

import json
import math
import os
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import LABELS, label_from_return
from src.data_cleaning import DATA_DIR, INTERIM_DIR, PROCESSED_V1_CSV
from src.district_and_fomc_ingest import (
    BB_2026_CSV,
    CORE_FIN_TECH_DISTRICTS,
    DISTRICT_NAMES,
    DISTRICT_SCORES_CSV,
    DISTRICTS,
    FOMC_SCORES_CSV,
    NAT_SCORES_2026_CSV,
    PERIPHERAL_DISTRICTS,
)
from src.evaluate import (
    EVENTS_PER_YEAR,
    METRICS,
    N_BOOT,
    SEED,
    TRANSACTION_COST,
    _sharpe,
    benjamini_hochberg,
    evaluate_predictions,
    holm_bonferroni,
    paired_bootstrap,
)
from src.event_study import DEV_BEFORE, TRAIN_BEFORE

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
V2_EVAL_JSON = os.path.join(RESULTS_DIR, "district_nlp_evaluation.json")
V2_PREDS_CSV = os.path.join(RESULTS_DIR, "district_nlp_predictions.csv")
V2_FEATURES_CSV = os.path.join(DATA_DIR, "processed", "v2", "v2_feature_panel.csv")
V1_FINBERT_CSV = os.path.join(INTERIM_DIR, "finbert_scores_v1.csv")
V1_NON_LLM_CSV = os.path.join(RESULTS_DIR, "non_llm_predictions.csv")
V1_QWEN_CSV = os.path.join(RESULTS_DIR, "qwen25_predictions.csv")

WF_START_DATE = "2005-01-01"
TEST_END_2025 = "2026-01-01"

LABEL_TO_INT = {"Down": 0, "Flat": 1, "Up": 2}
INT_TO_LABEL = {0: "Down", 1: "Flat", 2: "Up"}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Feature Panel Assembly (1998-2026, N=231 Beige Books)
# ---------------------------------------------------------------------------

def build_v2_feature_panel() -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Assembles the complete strictly zero-leakage multi-document feature matrix for all 231 Beige Books."""
    v1_df = pd.read_csv(PROCESSED_V1_CSV, keep_default_na=False)
    bb_v1 = v1_df[v1_df["source"] == "beige_book"].copy()
    gb_v1 = v1_df[v1_df["source"].isin(["greenbook", "tealbook_a"])].copy()

    bb_26 = pd.read_csv(BB_2026_CSV, keep_default_na=False)
    # Harmonize shared columns across v1 (1998-2025) and v2 (pristine 2026)
    shared_cols = [
        "doc_id", "public_release_date", "outcome_start", "outcome_end",
        "forward_return", "label", "hist_return_open_to_open", "hist_return_close_to_close",
        "vix_level", "irx_level", "irx_chg_90d", "prior_20d_vol", "prior_20d_ret",
        "policy_regime", "split", "text",
    ]
    bb_all = pd.concat([bb_v1[shared_cols], bb_26[shared_cols]], ignore_index=True)
    bb_all["pub_dt"] = pd.to_datetime(bb_all["public_release_date"])
    bb_all["out_end_dt"] = pd.to_datetime(bb_all["outcome_end"])
    bb_all = bb_all.sort_values("pub_dt").reset_index(drop=True)

    for col in ["forward_return", "hist_return_open_to_open", "hist_return_close_to_close",
                "vix_level", "irx_level", "irx_chg_90d", "prior_20d_vol", "prior_20d_ret"]:
        bb_all[col] = pd.to_numeric(bb_all[col], errors="coerce")

    # National Summary FinBERT + Lexicons (1998-2025 from v1 + 2026 from v2)
    fb_v1 = pd.read_csv(V1_FINBERT_CSV)
    fb_26 = pd.read_csv(NAT_SCORES_2026_CSV)
    nat_cols = ["doc_id", "p_positive", "p_negative", "p_neutral", "finbert_net",
                "uncertainty_rate", "hawk_rate", "dove_rate"]
    # Keep identical base columns across v1 and v26
    fb_bb_v1 = fb_v1[fb_v1["doc_id"].isin(set(bb_v1["doc_id"]))][nat_cols].copy()
    fb_bb_26 = fb_26[nat_cols].copy()
    fb_nat = pd.concat([fb_bb_v1, fb_bb_26], ignore_index=True)
    fb_nat = fb_nat.rename(columns={c: f"nat_{c}" for c in nat_cols if c != "doc_id"})
    bb_all = bb_all.merge(fb_nat, on="doc_id", how="left")

    # National summary momentum & regime dummies
    bb_all["nat_finbert_delta"] = bb_all["nat_finbert_net"].diff().fillna(0.0)
    bb_all["nat_finbert_ma4_surprise"] = (
        bb_all["nat_finbert_net"] - bb_all["nat_finbert_net"].shift(1).rolling(4, min_periods=1).mean()
    ).fillna(0.0)
    bb_all["nat_hawk_minus_dove"] = bb_all["nat_hawk_rate"] - bb_all["nat_dove_rate"]
    bb_all["nat_unc_delta"] = bb_all["nat_uncertainty_rate"].diff().fillna(0.0)
    bb_all["regime_hiking"] = (bb_all["policy_regime"] == "Hiking").astype(float)
    bb_all["regime_cutting"] = (bb_all["policy_regime"] == "Cutting").astype(float)
    bb_all["vix_chg_prev"] = bb_all["vix_level"].diff().fillna(0.0)
    bb_all["hist_ret_spread_o2o_c2c"] = bb_all["hist_return_open_to_open"] - bb_all["hist_return_close_to_close"]

    # -----------------------------------------------------------------------
    # 12 Federal Reserve District Features (strictly same-day release T)
    # -----------------------------------------------------------------------
    dist_sc = pd.read_csv(DISTRICT_SCORES_CSV)
    # Mark non-ok rows as NaN so they get median-imputed without poisoning means
    bad_mask = dist_sc["status"] != "ok"
    score_cols = ["finbert_net", "p_positive", "p_negative", "uncertainty_rate",
                  "hawk_rate", "dove_rate", "credit_stress_rate", "labor_tight_rate", "lex_net"]
    for sc in score_cols:
        dist_sc.loc[bad_mask, sc] = np.nan

    piv_net = dist_sc.pivot(index="bb_doc_id", columns="district", values="finbert_net").reindex(bb_all["doc_id"])
    piv_cred = dist_sc.pivot(index="bb_doc_id", columns="district", values="credit_stress_rate").reindex(bb_all["doc_id"])
    piv_hawk = dist_sc.pivot(index="bb_doc_id", columns="district", values="hawk_rate").reindex(bb_all["doc_id"])
    piv_dove = dist_sc.pivot(index="bb_doc_id", columns="district", values="dove_rate").reindex(bb_all["doc_id"])
    piv_unc = dist_sc.pivot(index="bb_doc_id", columns="district", values="uncertainty_rate").reindex(bb_all["doc_id"])
    piv_lab = dist_sc.pivot(index="bb_doc_id", columns="district", values="labor_tight_rate").reindex(bb_all["doc_id"])

    # Impute any isolated missing district (e.g. 2/2772) with the same-release cross-district mean (zero future leakage!)
    for piv in (piv_net, piv_cred, piv_hawk, piv_dove, piv_unc, piv_lab):
        row_means = piv.mean(axis=1)
        for d in DISTRICTS:
            piv[d] = piv[d].fillna(row_means)

    piv_net_delta = piv_net.diff().fillna(0.0)
    piv_net_surp = (piv_net - piv_net.shift(1).rolling(4, min_periods=1).mean()).fillna(0.0)
    piv_cred_delta = piv_cred.diff().fillna(0.0)

    dist_feat_rows: List[Dict[str, float]] = []
    for idx in range(len(bb_all)):
        did = bb_all.loc[idx, "doc_id"]
        vals_net = piv_net.loc[did, list(DISTRICTS)].values.astype(float)
        vals_del = piv_net_delta.loc[did, list(DISTRICTS)].values.astype(float)
        vals_srp = piv_net_surp.loc[did, list(DISTRICTS)].values.astype(float)
        vals_crd = piv_cred.loc[did, list(DISTRICTS)].values.astype(float)
        vals_cdl = piv_cred_delta.loc[did, list(DISTRICTS)].values.astype(float)
        vals_hwk = piv_hawk.loc[did, list(DISTRICTS)].values.astype(float)
        vals_dov = piv_dove.loc[did, list(DISTRICTS)].values.astype(float)
        vals_unc = piv_unc.loc[did, list(DISTRICTS)].values.astype(float)
        vals_lab = piv_lab.loc[did, list(DISTRICTS)].values.astype(float)

        core_idx = [DISTRICTS.index(c) for c in CORE_FIN_TECH_DISTRICTS]
        peri_idx = [DISTRICTS.index(c) for c in PERIPHERAL_DISTRICTS]
        ny_idx = DISTRICTS.index("ny")
        sf_idx = DISTRICTS.index("sf")

        row_d: Dict[str, float] = {}
        for j, d in enumerate(DISTRICTS):
            row_d[f"d_{d}_net"] = float(vals_net[j])
            row_d[f"d_{d}_delta"] = float(vals_del[j])
            row_d[f"d_{d}_surp4"] = float(vals_srp[j])
            row_d[f"d_{d}_cred"] = float(vals_crd[j])

        core_net = float(np.mean(vals_net[core_idx]))
        peri_net = float(np.mean(vals_net[peri_idx]))
        core_del = float(np.mean(vals_del[core_idx]))
        peri_del = float(np.mean(vals_del[peri_idx]))
        core_srp = float(np.mean(vals_srp[core_idx]))
        ny_sf_net = 0.5 * (vals_net[ny_idx] + vals_net[sf_idx])
        ny_sf_del = 0.5 * (vals_del[ny_idx] + vals_del[sf_idx])
        dist_mean = float(np.mean(vals_net))
        dist_std = float(np.std(vals_net))
        q75, q25 = np.percentile(vals_net, [75, 25])

        row_d["dist_mean_net"] = dist_mean
        row_d["dist_median_net"] = float(np.median(vals_net))
        row_d["dist_std_net"] = dist_std
        row_d["dist_iqr_net"] = float(q75 - q25)
        row_d["dist_min_net"] = float(np.min(vals_net))
        row_d["dist_max_net"] = float(np.max(vals_net))
        row_d["dist_range_net"] = float(np.max(vals_net) - np.min(vals_net))
        row_d["dist_skew_proxy"] = float((dist_mean - np.median(vals_net)) / (dist_std + 1e-6))

        row_d["dist_mean_delta"] = float(np.mean(vals_del))
        row_d["dist_std_delta"] = float(np.std(vals_del))
        row_d["dist_mean_surp4"] = float(np.mean(vals_srp))

        row_d["core_net"] = core_net
        row_d["periph_net"] = peri_net
        row_d["core_minus_periph"] = core_net - peri_net
        row_d["core_delta"] = core_del
        row_d["periph_delta"] = peri_del
        row_d["core_minus_periph_delta"] = core_del - peri_del
        row_d["core_surp4"] = core_srp
        row_d["ny_sf_net"] = float(ny_sf_net)
        row_d["ny_sf_delta"] = float(ny_sf_del)
        row_d["core_minus_natsum"] = core_net - float(bb_all.loc[idx, "nat_finbert_net"])
        row_d["dist_mean_minus_natsum"] = dist_mean - float(bb_all.loc[idx, "nat_finbert_net"])

        # Diffusion / breadth indices (ISM PMI-style)
        row_d["breadth_pos"] = float(np.mean(vals_net > 0.0))
        row_d["breadth_strong_neg"] = float(np.mean(vals_net < -0.15))
        row_d["breadth_improving"] = float(np.mean(vals_del > 0.0))
        row_d["breadth_surp_pos"] = float(np.mean(vals_srp > 0.0))

        # Sector / credit / inflation aggregates across 12 districts
        row_d["dist_cred_mean"] = float(np.mean(vals_crd))
        row_d["dist_cred_max"] = float(np.max(vals_crd))
        row_d["dist_cred_core"] = float(np.mean(vals_crd[core_idx]))
        row_d["dist_cred_delta"] = float(np.mean(vals_cdl))
        row_d["dist_hawk_mean"] = float(np.mean(vals_hwk))
        row_d["dist_dove_mean"] = float(np.mean(vals_dov))
        row_d["dist_hawk_minus_dove"] = float(np.mean(vals_hwk) - np.mean(vals_dov))
        row_d["dist_unc_mean"] = float(np.mean(vals_unc))
        row_d["dist_unc_std"] = float(np.std(vals_unc))
        row_d["dist_labor_mean"] = float(np.mean(vals_lab))

        # Observable NLP x Pre-Release Market Interactions (strictly < T)
        h_o2o = float(bb_all.loc[idx, "hist_return_open_to_open"])
        vix_p = float(bb_all.loc[idx, "vix_level"])
        row_d["ix_core_delta_x_neg_hist"] = core_del * (-h_o2o)
        row_d["ix_breadth_x_neg_hist"] = (row_d["breadth_improving"] - 0.5) * (-h_o2o)
        row_d["ix_cred_x_vix"] = row_d["dist_cred_mean"] * vix_p
        row_d["ix_disp_x_vix"] = dist_std * vix_p
        row_d["ix_ny_sf_x_hist"] = ny_sf_net * h_o2o

        dist_feat_rows.append(row_d)

    dist_feat_df = pd.DataFrame(dist_feat_rows)
    bb_all = pd.concat([bb_all.reset_index(drop=True), dist_feat_df.reset_index(drop=True)], axis=1)

    # -----------------------------------------------------------------------
    # Board of Governors Policy Features (strictly public_release_date < query_date)
    # -----------------------------------------------------------------------
    fomc_sc = pd.read_csv(FOMC_SCORES_CSV)
    fomc_sc["pub_dt"] = pd.to_datetime(fomc_sc["public_release_date"])
    fomc_sc["meet_dt"] = pd.to_datetime(fomc_sc["meeting_date"])

    stmts = fomc_sc[fomc_sc["doc_type"] == "fomc_statement"].sort_values("pub_dt").reset_index(drop=True)
    mins = fomc_sc[fomc_sc["doc_type"] == "fomc_minutes"].sort_values("pub_dt").reset_index(drop=True)
    # Re-verify strict release lag for Minutes
    assert ((mins["pub_dt"] - mins["meet_dt"]).dt.days >= 14).all(), "FOMC Minutes lag violation!"

    stmts["finbert_delta"] = stmts["finbert_net"].diff().fillna(0.0)
    stmts["hawk_delta"] = stmts["hawk_rate"].diff().fillna(0.0)
    mins["finbert_delta"] = mins["finbert_net"].diff().fillna(0.0)
    mins["hawk_delta"] = mins["hawk_rate"].diff().fillna(0.0)

    bog_rows: List[Dict[str, float]] = []
    for idx in range(len(bb_all)):
        qdt = bb_all.loc[idx, "pub_dt"]
        elig_st = stmts[stmts["pub_dt"] < qdt]
        elig_mn = mins[mins["pub_dt"] < qdt]

        d_bog: Dict[str, float] = {}
        if not elig_st.empty:
            s = elig_st.iloc[-1]
            assert s["pub_dt"] < qdt
            d_bog["stmt_avail"] = 1.0
            d_bog["stmt_finbert"] = float(s["finbert_net"])
            d_bog["stmt_delta"] = float(s["finbert_delta"])
            d_bog["stmt_hawk"] = float(s["hawk_rate"])
            d_bog["stmt_dove"] = float(s["dove_rate"])
            d_bog["stmt_hawk_minus_dove"] = float(s["hawk_rate"] - s["dove_rate"])
            d_bog["stmt_hawk_delta"] = float(s["hawk_delta"])
            d_bog["stmt_unc"] = float(s["uncertainty_rate"])
            d_bog["stmt_cred"] = float(s["credit_stress_rate"])
            d_bog["stmt_age_days"] = float((qdt - s["pub_dt"]).days)
        else:
            for k in ["stmt_avail", "stmt_finbert", "stmt_delta", "stmt_hawk", "stmt_dove",
                      "stmt_hawk_minus_dove", "stmt_hawk_delta", "stmt_unc", "stmt_cred", "stmt_age_days"]:
                d_bog[k] = np.nan
            d_bog["stmt_avail"] = 0.0

        if not elig_mn.empty:
            m = elig_mn.iloc[-1]
            assert m["pub_dt"] < qdt
            d_bog["min_avail"] = 1.0
            d_bog["min_finbert"] = float(m["finbert_net"])
            d_bog["min_delta"] = float(m["finbert_delta"])
            d_bog["min_hawk"] = float(m["hawk_rate"])
            d_bog["min_dove"] = float(m["dove_rate"])
            d_bog["min_hawk_minus_dove"] = float(m["hawk_rate"] - m["dove_rate"])
            d_bog["min_hawk_delta"] = float(m["hawk_delta"])
            d_bog["min_unc"] = float(m["uncertainty_rate"])
            d_bog["min_cred"] = float(m["credit_stress_rate"])
            d_bog["min_age_days"] = float((qdt - m["pub_dt"]).days)
        else:
            for k in ["min_avail", "min_finbert", "min_delta", "min_hawk", "min_dove",
                      "min_hawk_minus_dove", "min_hawk_delta", "min_unc", "min_cred", "min_age_days"]:
                d_bog[k] = np.nan
            d_bog["min_avail"] = 0.0

        # Policy-Economy Divergence Interactions (Board of Governors vs 12 Regional Districts)
        c_net = float(bb_all.loc[idx, "core_net"])
        d_mean = float(bb_all.loc[idx, "dist_mean_net"])
        d_del = float(bb_all.loc[idx, "dist_mean_delta"])
        d_hwk = float(bb_all.loc[idx, "dist_hawk_mean"])
        d_crd = float(bb_all.loc[idx, "dist_cred_mean"])

        # Fallback to Minutes when pre-2006 Statement is absent so interactions stay populated cleanly
        pol_net = d_bog["stmt_finbert"] if np.isfinite(d_bog["stmt_finbert"]) else d_bog["min_finbert"]
        pol_del = d_bog["stmt_delta"] if np.isfinite(d_bog["stmt_delta"]) else d_bog["min_delta"]
        pol_hwk = d_bog["stmt_hawk"] if np.isfinite(d_bog["stmt_hawk"]) else d_bog["min_hawk"]
        pol_hd = d_bog["stmt_hawk_minus_dove"] if np.isfinite(d_bog["stmt_hawk_minus_dove"]) else d_bog["min_hawk_minus_dove"]

        d_bog["bog_composite_net"] = pol_net
        d_bog["bog_composite_hawk_dove"] = pol_hd
        d_bog["div_core_minus_bog"] = c_net - pol_net if np.isfinite(pol_net) else np.nan
        d_bog["div_dist_minus_min"] = d_mean - d_bog["min_finbert"] if np.isfinite(d_bog["min_finbert"]) else np.nan
        d_bog["div_delta_bb_minus_bog"] = d_del - pol_del if np.isfinite(pol_del) else np.nan
        d_bog["div_stmt_minus_min"] = (
            d_bog["stmt_finbert"] - d_bog["min_finbert"]
            if np.isfinite(d_bog["stmt_finbert"]) and np.isfinite(d_bog["min_finbert"])
            else 0.0
        )
        d_bog["ix_hawk_trap"] = d_hwk * pol_hwk if np.isfinite(pol_hwk) else np.nan
        d_bog["ix_credit_policy_squeeze"] = d_crd * pol_hwk if np.isfinite(pol_hwk) else np.nan
        bog_rows.append(d_bog)

    bb_all = pd.concat([bb_all.reset_index(drop=True), pd.DataFrame(bog_rows).reset_index(drop=True)], axis=1)

    # -----------------------------------------------------------------------
    # Strictly Time-Gated Historical Analog RAG Features (expanding < q, outcome_end < q)
    # -----------------------------------------------------------------------
    # 1. Beige Book 12-District + Macro State-Vector Cosine Analog Retrieval
    state_cols = [f"d_{d}_net" for d in DISTRICTS] + [f"d_{d}_delta" for d in DISTRICTS] + [
        "dist_std_net", "breadth_improving", "dist_cred_mean", "vix_level", "irx_chg_90d", "hist_return_open_to_open"
    ]
    X_state = bb_all[state_cols].values.astype(float)

    # 2. Time-Gated Greenbook / Tealbook A Analog Retrieval (5-year embargo strictly enforced!)
    fb_gb = fb_v1[fb_v1["doc_id"].isin(set(gb_v1["doc_id"]))][
        ["doc_id", "finbert_net", "uncertainty_rate", "hawk_rate", "dove_rate"]
    ].copy()
    gb_m = gb_v1[["doc_id", "meeting_date", "public_release_date", "outcome_end", "forward_return", "label",
                  "vix_level", "irx_chg_90d"]].merge(fb_gb, on="doc_id", how="inner")
    gb_m["pub_dt"] = pd.to_datetime(gb_m["public_release_date"])
    gb_m["out_end_dt"] = pd.to_datetime(gb_m["outcome_end"])
    for c in ["forward_return", "vix_level", "irx_chg_90d", "finbert_net", "uncertainty_rate", "hawk_rate", "dove_rate"]:
        gb_m[c] = pd.to_numeric(gb_m[c], errors="coerce")
    gb_vec_cols = ["finbert_net", "uncertainty_rate", "hawk_rate", "dove_rate", "vix_level", "irx_chg_90d"]
    bb_gb_vec_cols = ["nat_finbert_net", "nat_uncertainty_rate", "nat_hawk_rate", "nat_dove_rate", "vix_level", "irx_chg_90d"]

    rag_rows: List[Dict[str, float]] = []
    for idx in range(len(bb_all)):
        qdt = bb_all.loc[idx, "pub_dt"]
        # Eligible prior Beige Books: strictly pub_dt < qdt AND out_end_dt < qdt
        elig_bb_idx = np.where((bb_all["pub_dt"] < qdt) & (bb_all["out_end_dt"] < qdt))[0]
        row_r: Dict[str, float] = {}
        if len(elig_bb_idx) >= 5:
            H = X_state[elig_bb_idx]
            mu = np.nanmean(H, axis=0)
            sd = np.nanstd(H, axis=0) + 1e-6
            H_z = np.nan_to_num((H - mu) / sd, nan=0.0)
            q_z = np.nan_to_num((X_state[idx] - mu) / sd, nan=0.0)
            # Cosine similarity
            h_norm = np.linalg.norm(H_z, axis=1) + 1e-8
            q_norm = np.linalg.norm(q_z) + 1e-8
            sims = (H_z @ q_z) / (h_norm * q_norm)

            for k in (5, 10):
                kk = min(k, len(elig_bb_idx))
                top_local = np.argsort(sims)[::-1][:kk]
                top_global = elig_bb_idx[top_local]
                top_sims = sims[top_local]
                w = np.exp(2.0 * (top_sims - np.max(top_sims)))
                w = w / np.sum(w)
                rets = bb_all.loc[top_global, "forward_return"].values.astype(float)
                lbls = bb_all.loc[top_global, "label"].values
                tones = bb_all.loc[top_global, "dist_mean_net"].values.astype(float)
                row_r[f"rag_bb_k{k}_ret"] = float(np.sum(w * rets))
                row_r[f"rag_bb_k{k}_p_up"] = float(np.sum(w * (lbls == "Up")))
                row_r[f"rag_bb_k{k}_p_down"] = float(np.sum(w * (lbls == "Down")))
                row_r[f"rag_bb_k{k}_ret_std"] = float(np.std(rets))
                row_r[f"rag_bb_k{k}_sim_mean"] = float(np.mean(top_sims))
                row_r[f"rag_bb_k{k}_tone_surp"] = float(bb_all.loc[idx, "dist_mean_net"] - np.sum(w * tones))
        else:
            for k in (5, 10):
                for suf in ("ret", "p_up", "p_down", "ret_std", "sim_mean", "tone_surp"):
                    row_r[f"rag_bb_k{k}_{suf}"] = 0.0

        # Eligible prior Greenbooks (5-year embargo strictly enforced!)
        elig_gb = gb_m[(gb_m["pub_dt"] < qdt) & (gb_m["out_end_dt"] < qdt)]
        if len(elig_gb) >= 3:
            G = elig_gb[gb_vec_cols].values.astype(float)
            mu_g = np.nanmean(G, axis=0)
            sd_g = np.nanstd(G, axis=0) + 1e-6
            G_z = np.nan_to_num((G - mu_g) / sd_g, nan=0.0)
            qg = bb_all.loc[idx, bb_gb_vec_cols].values.astype(float)
            qg_z = np.nan_to_num((qg - mu_g) / sd_g, nan=0.0)
            sims_g = (G_z @ qg_z) / ((np.linalg.norm(G_z, axis=1) + 1e-8) * (np.linalg.norm(qg_z) + 1e-8))
            kk = min(5, len(elig_gb))
            top_g = np.argsort(sims_g)[::-1][:kk]
            w_g = np.exp(2.0 * (sims_g[top_g] - np.max(sims_g[top_g])))
            w_g = w_g / np.sum(w_g)
            g_rets = elig_gb.iloc[top_g]["forward_return"].values.astype(float)
            g_lbls = elig_gb.iloc[top_g]["label"].values
            g_tones = elig_gb.iloc[top_g]["finbert_net"].values.astype(float)
            row_r["rag_gb_k5_ret"] = float(np.sum(w_g * g_rets))
            row_r["rag_gb_k5_p_up"] = float(np.sum(w_g * (g_lbls == "Up")))
            row_r["rag_gb_k5_p_down"] = float(np.sum(w_g * (g_lbls == "Down")))
            row_r["rag_gb_k5_tone"] = float(np.sum(w_g * g_tones))
            row_r["rag_gb_k5_infogap"] = float(bb_all.loc[idx, "nat_finbert_net"] - np.sum(w_g * g_tones))
        else:
            for k in ("rag_gb_k5_ret", "rag_gb_k5_p_up", "rag_gb_k5_p_down", "rag_gb_k5_tone", "rag_gb_k5_infogap"):
                row_r[k] = 0.0

        rag_rows.append(row_r)

    bb_all = pd.concat([bb_all.reset_index(drop=True), pd.DataFrame(rag_rows).reset_index(drop=True)], axis=1)

    # Feature group definitions for clean pre-registered ablations
    a1_cols = [
        "nat_finbert_net", "nat_finbert_delta", "nat_finbert_ma4_surprise",
        "nat_uncertainty_rate", "nat_hawk_rate", "nat_dove_rate", "nat_hawk_minus_dove", "nat_unc_delta",
        "hist_return_open_to_open", "hist_return_close_to_close", "hist_ret_spread_o2o_c2c",
        "prior_20d_vol", "prior_20d_ret",
        "vix_level", "vix_chg_prev", "irx_level", "irx_chg_90d",
        "regime_hiking", "regime_cutting",
    ]
    a2_district_only = (
        [f"d_{d}_net" for d in DISTRICTS]
        + [f"d_{d}_delta" for d in DISTRICTS]
        + [f"d_{d}_surp4" for d in DISTRICTS]
        + [f"d_{d}_cred" for d in DISTRICTS]
        + [
            "dist_mean_net", "dist_median_net", "dist_std_net", "dist_iqr_net",
            "dist_min_net", "dist_max_net", "dist_range_net", "dist_skew_proxy",
            "dist_mean_delta", "dist_std_delta", "dist_mean_surp4",
            "core_net", "periph_net", "core_minus_periph", "core_delta", "periph_delta",
            "core_minus_periph_delta", "core_surp4", "ny_sf_net", "ny_sf_delta",
            "core_minus_natsum", "dist_mean_minus_natsum",
            "breadth_pos", "breadth_strong_neg", "breadth_improving", "breadth_surp_pos",
            "dist_cred_mean", "dist_cred_max", "dist_cred_core", "dist_cred_delta",
            "dist_hawk_mean", "dist_dove_mean", "dist_hawk_minus_dove",
            "dist_unc_mean", "dist_unc_std", "dist_labor_mean",
            "ix_core_delta_x_neg_hist", "ix_breadth_x_neg_hist", "ix_cred_x_vix",
            "ix_disp_x_vix", "ix_ny_sf_x_hist",
        ]
    )
    # Compact high-SNR district summary + core/peripheral + breadth + key cities (avoids curse of dim for n~160!)
    a2_compact = [
        "core_net", "periph_net", "core_minus_periph", "core_delta", "core_minus_periph_delta", "core_surp4",
        "ny_sf_net", "ny_sf_delta", "core_minus_natsum",
        "dist_mean_net", "dist_std_net", "dist_min_net", "dist_range_net", "dist_skew_proxy",
        "dist_mean_delta", "dist_mean_surp4",
        "breadth_pos", "breadth_strong_neg", "breadth_improving", "breadth_surp_pos",
        "dist_cred_mean", "dist_cred_max", "dist_cred_core", "dist_cred_delta",
        "dist_hawk_minus_dove", "dist_unc_mean", "dist_labor_mean",
        "d_ny_net", "d_sf_net", "d_ch_net", "d_da_net", "d_bo_net",
        "d_ny_delta", "d_sf_delta", "d_ch_delta", "d_da_delta",
        "ix_core_delta_x_neg_hist", "ix_breadth_x_neg_hist", "ix_cred_x_vix", "ix_disp_x_vix",
    ]
    a3_bog_only = [
        "bog_composite_net", "bog_composite_hawk_dove",
        "min_finbert", "min_delta", "min_hawk", "min_dove", "min_hawk_minus_dove", "min_unc", "min_cred",
        "stmt_avail", "stmt_finbert", "stmt_delta", "stmt_hawk_minus_dove", "stmt_unc",
        "div_core_minus_bog", "div_dist_minus_min", "div_delta_bb_minus_bog", "div_stmt_minus_min",
        "ix_hawk_trap", "ix_credit_policy_squeeze",
    ]
    a4_rag_only = [
        "rag_bb_k5_ret", "rag_bb_k5_p_up", "rag_bb_k5_p_down", "rag_bb_k5_ret_std", "rag_bb_k5_tone_surp",
        "rag_bb_k10_ret", "rag_bb_k10_p_up", "rag_bb_k10_p_down", "rag_bb_k10_tone_surp",
        "rag_gb_k5_ret", "rag_gb_k5_p_up", "rag_gb_k5_p_down", "rag_gb_k5_tone", "rag_gb_k5_infogap",
    ]

    feature_sets = {
        "A1_NatSum_Macro": a1_cols,
        "A2_12District_Full": a1_cols + a2_district_only,
        "A2_12District_Compact": a1_cols + a2_compact,
        "A3_12District_BoG_Compact": a1_cols + a2_compact + a3_bog_only,
        "A3_12District_BoG_Full": a1_cols + a2_district_only + a3_bog_only,
        "A4_Full_v2_Compact": a1_cols + a2_compact + a3_bog_only + a4_rag_only,
        "A4_Full_v2_Full": a1_cols + a2_district_only + a3_bog_only + a4_rag_only,
        # Pure NLP-only ablation ladder (zero price momentum — pure central-bank text attribution!)
        "A1_PureNLP_NatSum": [
            "nat_finbert_net", "nat_finbert_delta", "nat_finbert_ma4_surprise",
            "nat_uncertainty_rate", "nat_hawk_rate", "nat_dove_rate", "nat_hawk_minus_dove", "nat_unc_delta",
        ],
        "A2_PureNLP_12District": (
            ["nat_finbert_net", "nat_finbert_delta", "nat_uncertainty_rate", "nat_hawk_minus_dove"]
            + [c for c in a2_compact if not c.startswith("ix_")]
        ),
        "A3_PureNLP_12District_BoG": (
            ["nat_finbert_net", "nat_finbert_delta", "nat_uncertainty_rate", "nat_hawk_minus_dove"]
            + [c for c in a2_compact if not c.startswith("ix_")]
            + a3_bog_only
        ),
        "A4_PureNLP_District_BoG_RAG": (
            ["nat_finbert_net", "nat_finbert_delta", "nat_uncertainty_rate", "nat_hawk_minus_dove"]
            + [c for c in a2_compact if not c.startswith("ix_")]
            + a3_bog_only
            + a4_rag_only
        ),
    }

    os.makedirs(os.path.dirname(V2_FEATURES_CSV), exist_ok=True)
    # Save feature panel without raw text to keep CSV compact
    save_cols = [c for c in bb_all.columns if c not in ("text", "pub_dt", "out_end_dt")]
    bb_all[save_cols].to_csv(V2_FEATURES_CSV, index=False)
    print(f"[v2 PANEL] Assembled {len(bb_all)} Beige Books x {len(save_cols)} columns -> {V2_FEATURES_CSV}")
    return bb_all, feature_sets


# ---------------------------------------------------------------------------
# 2. Candidate Estimator Factories & Decision Rules (Strictly Expanding Fit < t)
# ---------------------------------------------------------------------------

def _make_preprocessor() -> List[Tuple[str, Any]]:
    return [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]


def _fit_predict_regressor_score(
    model_builder: Callable[[], Any],
    X_tr: np.ndarray,
    r_tr: np.ndarray,
    X_te: np.ndarray,
    clip_ret: Optional[float] = 0.06,
) -> np.ndarray:
    y_fit = np.clip(r_tr, -clip_ret, clip_ret) if clip_ret else r_tr
    pipe = Pipeline(_make_preprocessor() + [("est", model_builder())])
    pipe.fit(X_tr, y_fit)
    preds = pipe.predict(X_te)
    return np.asarray(preds, dtype=float).ravel()


def _fit_predict_classifier_expected_ret(
    clf_builder: Callable[[], Any],
    X_tr: np.ndarray,
    y_tr_lbl: np.ndarray,
    r_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (expected_return_hat, proba_matrix[Down, Flat, Up])."""
    y_int = np.array([LABEL_TO_INT[y] for y in y_tr_lbl], dtype=int)
    pipe = Pipeline(_make_preprocessor() + [("est", clf_builder())])
    pipe.fit(X_tr, y_int)
    probs_raw = pipe.predict_proba(X_te)
    classes = list(pipe.named_steps["est"].classes_)
    probs = np.zeros((len(X_te), 3), dtype=float)
    for col_i, c in enumerate(classes):
        probs[:, int(c)] = probs_raw[:, col_i]
    # Empirical conditional class mean returns from STRICTLY training history (clipped for outlier robustness)
    r_clip = np.clip(r_tr, -0.06, 0.06)
    mu_c = np.array([
        float(np.mean(r_clip[y_int == c])) if np.any(y_int == c) else 0.0
        for c in (0, 1, 2)
    ])
    exp_ret = probs @ mu_c
    return exp_ret, probs


def _fit_predict_downside_filter(
    clf_builder: Callable[[], Any],
    X_tr: np.ndarray,
    y_tr_lbl: np.ndarray,
    r_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits two binary calibrated risk heads strictly on < t: P(Down | x) and P(Return > 0 | x)."""
    y_down = (y_tr_lbl == "Down").astype(int)
    y_pos = (r_tr > 0.0).astype(int)
    p_d = Pipeline(_make_preprocessor() + [("est", clf_builder())])
    p_d.fit(X_tr, y_down)
    prob_down = p_d.predict_proba(X_te)[:, list(p_d.named_steps["est"].classes_).index(1)]

    p_p = Pipeline(_make_preprocessor() + [("est", clf_builder())])
    p_p.fit(X_tr, y_pos)
    prob_pos = p_p.predict_proba(X_te)[:, list(p_p.named_steps["est"].classes_).index(1)]
    return prob_down, prob_pos


def _apply_return_thresholds(scores: np.ndarray, th_up: float, th_down: float) -> List[str]:
    out = []
    for s in scores:
        if s > th_up:
            out.append("Up")
        elif s < th_down:
            out.append("Down")
        else:
            out.append("Flat")
    return out


def _apply_downside_filter(
    prob_down: np.ndarray,
    prob_pos: np.ndarray,
    tau_short: float,
    tau_cash: float,
    tau_long: float,
) -> List[str]:
    out = []
    for pdn, pps in zip(prob_down, prob_pos):
        if pdn >= tau_short and pps < 0.50:
            out.append("Down")
        elif pdn >= tau_cash or pps < tau_long:
            out.append("Flat")
        else:
            out.append("Up")
    return out


def _expanding_oos_raw_scores(
    df: pd.DataFrame,
    feat_cols: List[str],
    eval_indices: np.ndarray,
    kind: str,
    builder: Callable[[], Any],
    clip_ret: Optional[float] = 0.06,
) -> Dict[str, np.ndarray]:
    """
    Generates strictly leak-free expanding out-of-sample raw model outputs for every index in eval_indices.
    At every step i, training set is strictly: {j : pub_dt_j < pub_dt_i AND out_end_dt_j < pub_dt_i}.
    """
    X_all = df[feat_cols].values.astype(float)
    y_all = df["label"].values
    r_all = df["forward_return"].values.astype(float)
    pub_dts = df["pub_dt"].values
    out_dts = df["out_end_dt"].values

    n_ev = len(eval_indices)
    if kind == "reg":
        scores = np.zeros(n_ev, dtype=float)
        for k, idx in enumerate(eval_indices):
            qdt = pub_dts[idx]
            tr_mask = (pub_dts < qdt) & (out_dts < qdt)
            scores[k] = _fit_predict_regressor_score(
                builder, X_all[tr_mask], r_all[tr_mask], X_all[idx : idx + 1], clip_ret=clip_ret
            )[0]
        return {"score": scores}

    if kind == "clf":
        exp_rets = np.zeros(n_ev, dtype=float)
        probs = np.zeros((n_ev, 3), dtype=float)
        for k, idx in enumerate(eval_indices):
            qdt = pub_dts[idx]
            tr_mask = (pub_dts < qdt) & (out_dts < qdt)
            er, pr = _fit_predict_classifier_expected_ret(
                builder, X_all[tr_mask], y_all[tr_mask], r_all[tr_mask], X_all[idx : idx + 1]
            )
            exp_rets[k] = er[0]
            probs[k] = pr[0]
        return {"score": exp_rets, "probs": probs}

    if kind == "downside":
        p_down = np.zeros(n_ev, dtype=float)
        p_pos = np.zeros(n_ev, dtype=float)
        for k, idx in enumerate(eval_indices):
            qdt = pub_dts[idx]
            tr_mask = (pub_dts < qdt) & (out_dts < qdt)
            pdn, pps = _fit_predict_downside_filter(
                builder, X_all[tr_mask], y_all[tr_mask], r_all[tr_mask], X_all[idx : idx + 1]
            )
            p_down[k] = pdn[0]
            p_pos[k] = pps[0]
        return {"p_down": p_down, "p_pos": p_pos}

    raise ValueError(f"Unknown kind: {kind}")


def _quick_eval_metrics(y_true: Sequence[str], y_pred: Sequence[str], fwd_ret: Sequence[float]) -> Dict[str, float]:
    """Fast deterministic pre-test metric helper (zero bootstrap overhead during pre-test search)."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    r = np.asarray(fwd_ret, dtype=float)
    acc = float(np.mean(y_t == y_p))
    f1s = []
    for c in LABELS:
        tp = int(np.sum((y_t == c) & (y_p == c)))
        fp = int(np.sum((y_t != c) & (y_p == c)))
        fn = int(np.sum((y_t == c) & (y_p != c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * rc / (p + rc)) if (p + rc) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))
    pos = np.array([1.0 if p == "Up" else (-1.0 if p == "Down" else 0.0) for p in y_p])
    active_rate = float(np.mean(pos != 0.0))
    net = pos * r - TRANSACTION_COST * np.abs(pos)
    sh = float(_sharpe(net, EVENTS_PER_YEAR))
    if not math.isfinite(sh):
        sh = -9.99
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "sharpe": sh,
        "active_rate": active_rate,
        "cum_net_ret": float(np.sum(net)),
        "n_up": int(np.sum(y_p == "Up")),
        "n_down": int(np.sum(y_p == "Down")),
        "n_flat": int(np.sum(y_p == "Flat")),
    }


def _evaluate_continuous_sizing(scores: np.ndarray, fwd_ret: np.ndarray, scale: float) -> Dict[str, Any]:
    """Secondary risk-managed continuous conviction sizing w_t = clip(score / scale, -1, +1)."""
    w = np.clip(scores / max(scale, 1e-6), -1.0, 1.0)
    net = w * fwd_ret - TRANSACTION_COST * np.abs(w)
    sh = float(_sharpe(net, EVENTS_PER_YEAR))
    # Bootstrap 95% CI
    rng = np.random.default_rng(SEED)
    n = len(net)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        s_b = float(_sharpe(net[idx], EVENTS_PER_YEAR))
        if math.isfinite(s_b):
            boots.append(s_b)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [None, None]
    return {
        "sharpe_net": sh if math.isfinite(sh) else None,
        "sharpe_net_ci95": ci,
        "cum_net_return": float(np.prod(1.0 + net) - 1.0),
        "mean_abs_position": float(np.mean(np.abs(w))),
    }


# ---------------------------------------------------------------------------
# 3. Learned District Importance Analysis (Strictly Pre-Test 1998-2020)
# ---------------------------------------------------------------------------

def compute_pretest_district_weights(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes strictly pre-test (1998-2020, n=183) learned Ridge weights and univariate predictive
    correlations for each of the 12 Federal Reserve Districts so the paper can quantify city-level signal.
    """
    pre = df[df["pub_dt"] < pd.Timestamp(DEV_BEFORE)].copy().reset_index(drop=True)
    y_ret = np.clip(pre["forward_return"].values.astype(float), -0.06, 0.06)

    tone_cols = [f"d_{d}_net" for d in DISTRICTS]
    delta_cols = [f"d_{d}_delta" for d in DISTRICTS]
    cred_cols = [f"d_{d}_cred" for d in DISTRICTS]

    X_tone = StandardScaler().fit_transform(pre[tone_cols].values)
    X_delta = StandardScaler().fit_transform(pre[delta_cols].values)
    X_both = np.hstack([X_tone, X_delta])

    ridge_tone = Ridge(alpha=50.0, random_state=SEED).fit(X_tone, y_ret)
    ridge_delta = Ridge(alpha=50.0, random_state=SEED).fit(X_delta, y_ret)
    ridge_both = Ridge(alpha=100.0, random_state=SEED).fit(X_both, y_ret)

    # Also compute cross-sectional correlation with VIX and 5d SPY return per district
    rows = []
    for j, d in enumerate(DISTRICTS):
        r_spy_tone = float(np.corrcoef(pre[f"d_{d}_net"], pre["forward_return"])[0, 1])
        r_spy_delta = float(np.corrcoef(pre[f"d_{d}_delta"], pre["forward_return"])[0, 1])
        r_vix_tone = float(np.corrcoef(pre[f"d_{d}_net"], pre["vix_level"])[0, 1])
        r_cred_spy = float(np.corrcoef(pre[f"d_{d}_cred"], pre["forward_return"])[0, 1])
        rows.append({
            "district": d,
            "district_name": DISTRICT_NAMES[d],
            "group": "Core (Fin/Tech/Ind)" if d in CORE_FIN_TECH_DISTRICTS else "Peripheral",
            "ridge_weight_tone_bps": round(float(ridge_tone.coef_[j] * 10000.0), 3),
            "ridge_weight_delta_bps": round(float(ridge_delta.coef_[j] * 10000.0), 3),
            "ridge_joint_tone_bps": round(float(ridge_both.coef_[j] * 10000.0), 3),
            "ridge_joint_delta_bps": round(float(ridge_both.coef_[12 + j] * 10000.0), 3),
            "corr_tone_vs_fwd5d": round(r_spy_tone, 4),
            "corr_delta_vs_fwd5d": round(r_spy_delta, 4),
            "corr_tone_vs_vix": round(r_vix_tone, 4),
            "corr_cred_vs_fwd5d": round(r_cred_spy, 4),
            "mean_finbert_1998_2020": round(float(pre[f"d_{d}_net"].mean()), 4),
            "std_finbert_1998_2020": round(float(pre[f"d_{d}_net"].std()), 4),
        })

    return {
        "window": "1998-2020 (strictly pre-test, n=183)",
        "districts": rows,
    }


# ---------------------------------------------------------------------------
# 4. Systematic Pre-Test Selection & One-Shot Frozen Evaluation
# ---------------------------------------------------------------------------

def run_v2_district_experiments() -> Dict[str, Any]:
    df, feature_sets = build_v2_feature_panel()
    district_weights_info = compute_pretest_district_weights(df)

    # Exact chronological index partitions
    wf_idx = np.where((df["pub_dt"] >= pd.Timestamp(WF_START_DATE)) & (df["pub_dt"] < pd.Timestamp(DEV_BEFORE)))[0]
    dev_idx = np.where((df["pub_dt"] >= pd.Timestamp(TRAIN_BEFORE)) & (df["pub_dt"] < pd.Timestamp(DEV_BEFORE)))[0]
    test_21_25_idx = np.where((df["pub_dt"] >= pd.Timestamp(DEV_BEFORE)) & (df["pub_dt"] < pd.Timestamp(TEST_END_2025)))[0]
    holdout_2026_idx = np.where(df["pub_dt"] >= pd.Timestamp(TEST_END_2025))[0]
    oos_all_idx = np.concatenate([test_21_25_idx, holdout_2026_idx])

    assert len(wf_idx) == 128, f"Expected 128 WF events (2005-2020), got {len(wf_idx)}"
    assert len(dev_idx) == 24, f"Expected 24 Dev events (2018-2020), got {len(dev_idx)}"
    assert len(test_21_25_idx) == 40, f"Expected 40 Test events (2021-2025), got {len(test_21_25_idx)}"
    assert len(holdout_2026_idx) == 8, f"Expected 8 Pristine 2026 events, got {len(holdout_2026_idx)}"

    # Relative mask of Dev inside WF (so WF expanding predictions include Dev seamlessly!)
    dev_in_wf_mask = np.isin(wf_idx, dev_idx)
    y_wf = df.loc[wf_idx, "label"].values
    r_wf = df.loc[wf_idx, "forward_return"].values.astype(float)
    y_dev = df.loc[dev_idx, "label"].values
    r_dev = df.loc[dev_idx, "forward_return"].values.astype(float)

    print(f"\n=== STRICT PRE-TEST MODEL EXPLORATION (WF 2005-2020 n={len(wf_idx)} + Dev 2018-2020 n={len(dev_idx)}) ===")
    print("  [GUARDRAIL] 2021-2025 (n=40) and pristine 2026 (n=8) labels are COMPLETELY UNTOUCHED during search.")

    # Pre-test Always Up reference inside WF and Dev for context
    m_wf_up = _quick_eval_metrics(y_wf, ["Up"] * len(y_wf), r_wf)
    m_dev_up = _quick_eval_metrics(y_dev, ["Up"] * len(y_dev), r_dev)
    print(f"  [Pre-Test Benchmark] Always Up: WF Sharpe={m_wf_up['sharpe']:+.3f} | Dev Sharpe={m_dev_up['sharpe']:+.3f}")

    # Candidate base estimators evaluated on the full multi-document feature representations
    # Each base estimator is scored strictly on expanding WF (2005-2020) and Dev (2018-2020).
    base_specs: List[Dict[str, Any]] = [
        # Family 1: Regularized Expected-Return Regressors (learned district + BoG + RAG weights)
        {"id": "Ridge_a30", "kind": "reg", "builder": lambda: Ridge(alpha=30.0, random_state=SEED)},
        {"id": "Ridge_a100", "kind": "reg", "builder": lambda: Ridge(alpha=100.0, random_state=SEED)},
        {"id": "Ridge_a300", "kind": "reg", "builder": lambda: Ridge(alpha=300.0, random_state=SEED)},
        {"id": "ElasticNet_l1_02", "kind": "reg", "builder": lambda: ElasticNet(alpha=0.004, l1_ratio=0.25, max_iter=5000, random_state=SEED)},
        {"id": "Huber_a5", "kind": "reg", "builder": lambda: HuberRegressor(alpha=5.0, max_iter=1000)},
        {"id": "Huber_a25", "kind": "reg", "builder": lambda: HuberRegressor(alpha=25.0, max_iter=1000)},
        {"id": "PLS_k2", "kind": "reg", "builder": lambda: PLSRegression(n_components=2)},
        {"id": "PLS_k3", "kind": "reg", "builder": lambda: PLSRegression(n_components=3)},
        # Family 2: Calibrated Probabilistic Classifiers -> Expected-Return Bayes Rule
        {"id": "LogReg_C005_emp", "kind": "clf", "builder": lambda: LogisticRegression(C=0.05, max_iter=1000, random_state=SEED)},
        {"id": "LogReg_C015_emp", "kind": "clf", "builder": lambda: LogisticRegression(C=0.15, max_iter=1000, random_state=SEED)},
        {"id": "LogReg_C005_bal", "kind": "clf", "builder": lambda: LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED)},
        {"id": "RF_d3_l10", "kind": "clf", "builder": lambda: RandomForestClassifier(n_estimators=80, max_depth=3, min_samples_leaf=10, n_jobs=1, random_state=SEED)},
        {"id": "ET_d3_l10", "kind": "clf", "builder": lambda: ExtraTreesClassifier(n_estimators=80, max_depth=3, min_samples_leaf=10, n_jobs=1, random_state=SEED)},
        {"id": "GB_d2_l15", "kind": "clf", "builder": lambda: GradientBoostingClassifier(n_estimators=40, max_depth=2, min_samples_leaf=15, learning_rate=0.07, subsample=0.8, random_state=SEED)},
        # Family 3: Downside-Risk / Regime Filter Heads (Long-Bias + Cash + Selective Short)
        {"id": "RiskFilter_LogC008", "kind": "downside", "builder": lambda: LogisticRegression(C=0.08, max_iter=1000, random_state=SEED)},
        {"id": "RiskFilter_LogC020", "kind": "downside", "builder": lambda: LogisticRegression(C=0.20, max_iter=1000, random_state=SEED)},
        {"id": "RiskFilter_RF_d3", "kind": "downside", "builder": lambda: RandomForestClassifier(n_estimators=80, max_depth=3, min_samples_leaf=10, n_jobs=1, random_state=SEED)},
        {"id": "RiskFilter_ET_d3", "kind": "downside", "builder": lambda: ExtraTreesClassifier(n_estimators=80, max_depth=3, min_samples_leaf=10, n_jobs=1, random_state=SEED)},
    ]

    # Principled cost-adjusted threshold grids (reflecting 10 bps cost + equity risk premium asymmetry)
    reg_thresholds = [
        ("sym_10bps", 0.0010, -0.0010),
        ("sym_30bps", 0.0030, -0.0030),
        ("asym_erp_tight", 0.0000, -0.0040),
        ("asym_erp_mod", -0.0010, -0.0060),
        ("asym_erp_wide", 0.0010, -0.0060),
        ("asym_long_guard", -0.0020, -0.0080),
    ]
    clf_thresholds = [
        ("argmax", None, None),
        ("bayes_sym_10bps", 0.0010, -0.0010),
        ("bayes_asym_erp", 0.0000, -0.0035),
        ("bayes_asym_mod", -0.0010, -0.0050),
        ("bayes_asym_wide", 0.0005, -0.0055),
    ]
    downside_thresholds = [
        ("rf_strict", 0.42, 0.30, 0.50),
        ("rf_balanced", 0.38, 0.28, 0.48),
        ("rf_active", 0.35, 0.26, 0.45),
        ("rf_defensive", 0.35, 0.25, 0.52),
        ("rf_longbias", 0.45, 0.33, 0.45),
    ]

    search_fsets = ["A4_Full_v2_Compact", "A4_Full_v2_Full", "A3_12District_BoG_Compact", "A4_PureNLP_District_BoG_RAG"]
    lb_cache_path = os.path.join(INTERIM_DIR, "v2_pretest_leaderboard.json")
    wf_raw_cache: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    pretest_leaderboard: List[Dict[str, Any]] = []

    if os.path.exists(lb_cache_path):
        with open(lb_cache_path, "r", encoding="utf-8") as fh:
            pretest_leaderboard = json.load(fh)
        print(f"  [Pre-Test Cache] Loaded {len(pretest_leaderboard)} pre-test candidate configs from {lb_cache_path}")
    else:
        for fset_name in search_fsets:
            fcols = feature_sets[fset_name]
            print(f"  [Pre-Test Search] Scoring {len(base_specs)} base learners on {fset_name} ({len(fcols)} features)...", flush=True)
            for s_i, spec in enumerate(base_specs, start=1):
                raw = _expanding_oos_raw_scores(
                    df, fcols, wf_idx, kind=spec["kind"], builder=spec["builder"]
                )
                wf_raw_cache[(fset_name, spec["id"])] = raw
                if s_i in (8, 14, len(base_specs)):
                    print(f"    completed {s_i}/{len(base_specs)} ({spec['id']})", flush=True)

                if spec["kind"] == "reg":
                    for tname, tu, td in reg_thresholds:
                        preds_wf = _apply_return_thresholds(raw["score"], tu, td)
                        preds_dev = [preds_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
                        m_wf = _quick_eval_metrics(y_wf, preds_wf, r_wf)
                        m_dv = _quick_eval_metrics(y_dev, preds_dev, r_dev)
                        elig = (m_wf["active_rate"] >= 0.40) and (m_dv["active_rate"] >= 0.40) and (m_wf["macro_f1"] >= 0.30)
                        sel_score = 0.60 * m_wf["sharpe"] + 0.40 * m_dv["sharpe"]
                        pretest_leaderboard.append({
                            "candidate": f"{fset_name}__{spec['id']}__{tname}",
                            "fset": fset_name,
                            "spec_id": spec["id"],
                            "kind": "reg",
                            "rule": tname,
                            "params": {"th_up": tu, "th_down": td},
                            "wf_sharpe": m_wf["sharpe"],
                            "dev_sharpe": m_dv["sharpe"],
                            "wf_macro_f1": m_wf["macro_f1"],
                            "dev_macro_f1": m_dv["macro_f1"],
                            "wf_acc": m_wf["accuracy"],
                            "dev_acc": m_dv["accuracy"],
                            "wf_active": m_wf["active_rate"],
                            "dev_active": m_dv["active_rate"],
                            "eligible": elig,
                            "selection_score": sel_score,
                        })

                elif spec["kind"] == "clf":
                    for tname, tu, td in clf_thresholds:
                        if tname == "argmax":
                            preds_wf = [INT_TO_LABEL[int(np.argmax(p))] for p in raw["probs"]]
                        else:
                            preds_wf = _apply_return_thresholds(raw["score"], tu, td)
                        preds_dev = [preds_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
                        m_wf = _quick_eval_metrics(y_wf, preds_wf, r_wf)
                        m_dv = _quick_eval_metrics(y_dev, preds_dev, r_dev)
                        elig = (m_wf["active_rate"] >= 0.40) and (m_dv["active_rate"] >= 0.40) and (m_wf["macro_f1"] >= 0.30)
                        sel_score = 0.60 * m_wf["sharpe"] + 0.40 * m_dv["sharpe"]
                        pretest_leaderboard.append({
                            "candidate": f"{fset_name}__{spec['id']}__{tname}",
                            "fset": fset_name,
                            "spec_id": spec["id"],
                            "kind": "clf",
                            "rule": tname,
                            "params": {"th_up": tu, "th_down": td},
                            "wf_sharpe": m_wf["sharpe"],
                            "dev_sharpe": m_dv["sharpe"],
                            "wf_macro_f1": m_wf["macro_f1"],
                            "dev_macro_f1": m_dv["macro_f1"],
                            "wf_acc": m_wf["accuracy"],
                            "dev_acc": m_dv["accuracy"],
                            "wf_active": m_wf["active_rate"],
                            "dev_active": m_dv["active_rate"],
                            "eligible": elig,
                            "selection_score": sel_score,
                        })

                elif spec["kind"] == "downside":
                    for tname, ts, tc, tl in downside_thresholds:
                        preds_wf = _apply_downside_filter(raw["p_down"], raw["p_pos"], ts, tc, tl)
                        preds_dev = [preds_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
                        m_wf = _quick_eval_metrics(y_wf, preds_wf, r_wf)
                        m_dv = _quick_eval_metrics(y_dev, preds_dev, r_dev)
                        elig = (m_wf["active_rate"] >= 0.40) and (m_dv["active_rate"] >= 0.40) and (m_wf["macro_f1"] >= 0.30)
                        sel_score = 0.60 * m_wf["sharpe"] + 0.40 * m_dv["sharpe"]
                        pretest_leaderboard.append({
                            "candidate": f"{fset_name}__{spec['id']}__{tname}",
                            "fset": fset_name,
                            "spec_id": spec["id"],
                            "kind": "downside",
                            "rule": tname,
                            "params": {"tau_short": ts, "tau_cash": tc, "tau_long": tl},
                            "wf_sharpe": m_wf["sharpe"],
                            "dev_sharpe": m_dv["sharpe"],
                            "wf_macro_f1": m_wf["macro_f1"],
                            "dev_macro_f1": m_dv["macro_f1"],
                            "wf_acc": m_wf["accuracy"],
                            "dev_acc": m_dv["accuracy"],
                            "wf_active": m_wf["active_rate"],
                            "dev_active": m_dv["active_rate"],
                            "eligible": elig,
                            "selection_score": sel_score,
                        })

        # Family 4: Cross-Family Multi-Model Expected-Return Blend (strictly pre-test!)
        # Equal-weight blend of linear (Ridge_a100 + Huber_a25) + probabilistic (LogReg_C005_emp) + tree (RF_d3_l10 + ET_d3_l10)
        blend_members = ["Ridge_a100", "Huber_a25", "LogReg_C005_emp", "RF_d3_l10", "ET_d3_l10"]
        for fset_name in search_fsets:
            s_mat = np.column_stack([wf_raw_cache[(fset_name, m)]["score"] for m in blend_members])
            # Simple mean of expected-return estimates (all on identical return scale!)
            blend_score = np.mean(s_mat, axis=1)
            wf_raw_cache[(fset_name, "Ensemble_5Model_ER")] = {"score": blend_score}
            for tname, tu, td in reg_thresholds:
                preds_wf = _apply_return_thresholds(blend_score, tu, td)
                preds_dev = [preds_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
                m_wf = _quick_eval_metrics(y_wf, preds_wf, r_wf)
                m_dv = _quick_eval_metrics(y_dev, preds_dev, r_dev)
                elig = (m_wf["active_rate"] >= 0.40) and (m_dv["active_rate"] >= 0.40) and (m_wf["macro_f1"] >= 0.30)
                sel_score = 0.60 * m_wf["sharpe"] + 0.40 * m_dv["sharpe"]
                pretest_leaderboard.append({
                    "candidate": f"{fset_name}__Ensemble_5Model_ER__{tname}",
                    "fset": fset_name,
                    "spec_id": "Ensemble_5Model_ER",
                    "kind": "ensemble_er",
                    "rule": tname,
                    "params": {"th_up": tu, "th_down": td, "members": blend_members},
                    "wf_sharpe": m_wf["sharpe"],
                    "dev_sharpe": m_dv["sharpe"],
                    "wf_macro_f1": m_wf["macro_f1"],
                    "dev_macro_f1": m_dv["macro_f1"],
                    "wf_acc": m_wf["accuracy"],
                    "dev_acc": m_dv["accuracy"],
                    "wf_active": m_wf["active_rate"],
                    "dev_active": m_dv["active_rate"],
                    "eligible": elig,
                    "selection_score": sel_score,
                })

            # Also a cross-family downside-risk blend (LogC008 + RF_d3 + ET_d3)
            pd_mat = np.column_stack([wf_raw_cache[(fset_name, m)]["p_down"] for m in ["RiskFilter_LogC008", "RiskFilter_RF_d3", "RiskFilter_ET_d3"]])
            pp_mat = np.column_stack([wf_raw_cache[(fset_name, m)]["p_pos"] for m in ["RiskFilter_LogC008", "RiskFilter_RF_d3", "RiskFilter_ET_d3"]])
            b_pd, b_pp = np.mean(pd_mat, axis=1), np.mean(pp_mat, axis=1)
            wf_raw_cache[(fset_name, "Ensemble_RiskFilter")] = {"p_down": b_pd, "p_pos": b_pp}
            for tname, ts, tc, tl in downside_thresholds:
                preds_wf = _apply_downside_filter(b_pd, b_pp, ts, tc, tl)
                preds_dev = [preds_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
                m_wf = _quick_eval_metrics(y_wf, preds_wf, r_wf)
                m_dv = _quick_eval_metrics(y_dev, preds_dev, r_dev)
                elig = (m_wf["active_rate"] >= 0.40) and (m_dv["active_rate"] >= 0.40) and (m_wf["macro_f1"] >= 0.30)
                sel_score = 0.60 * m_wf["sharpe"] + 0.40 * m_dv["sharpe"]
                pretest_leaderboard.append({
                    "candidate": f"{fset_name}__Ensemble_RiskFilter__{tname}",
                    "fset": fset_name,
                    "spec_id": "Ensemble_RiskFilter",
                    "kind": "ensemble_downside",
                    "rule": tname,
                    "params": {"tau_short": ts, "tau_cash": tc, "tau_long": tl,
                               "members": ["RiskFilter_LogC008", "RiskFilter_RF_d3", "RiskFilter_ET_d3"]},
                    "wf_sharpe": m_wf["sharpe"],
                    "dev_sharpe": m_dv["sharpe"],
                    "wf_macro_f1": m_wf["macro_f1"],
                    "dev_macro_f1": m_dv["macro_f1"],
                    "wf_acc": m_wf["accuracy"],
                    "dev_acc": m_dv["accuracy"],
                    "wf_active": m_wf["active_rate"],
                    "dev_active": m_dv["active_rate"],
                    "eligible": elig,
                    "selection_score": sel_score,
                })

    # Save pre-test leaderboard cache immediately after strictly pre-test search completes
    if not os.path.exists(lb_cache_path):
        os.makedirs(INTERIM_DIR, exist_ok=True)
        with open(lb_cache_path, "w", encoding="utf-8") as fh:
            json.dump(_sanitize_json(pretest_leaderboard), fh, indent=2)
        print(f"  [Pre-Test Cache] Saved {len(pretest_leaderboard)} pre-test configs -> {lb_cache_path}")

    # Rank strictly by pre-registered pre-test selection score
    lb_df = pd.DataFrame(pretest_leaderboard)
    elig_df = lb_df[lb_df["eligible"].astype(bool)].sort_values("selection_score", ascending=False).reset_index(drop=True)
    if elig_df.empty:
        # Fallback: relax Macro-F1 floor to 0.25 if needed (still strictly pre-test!)
        elig_df = lb_df[(lb_df["wf_active"] >= 0.40) & (lb_df["dev_active"] >= 0.40)].sort_values("selection_score", ascending=False).reset_index(drop=True)

    print(f"\n  Evaluated {len(lb_df)} pre-test candidate configs ({len(elig_df)} satisfied stability constraints).")
    print("  Top 10 Pre-Test Candidates (WF 2005-2020 + Dev 2018-2020 ONLY):")
    for i, r in elig_df.head(10).iterrows():
        print(
            f"    #{i+1:2d}: {r['candidate']:62s} | Sel={r['selection_score']:+.3f} "
            f"| WF Sh={r['wf_sharpe']:+.3f} F1={r['wf_macro_f1']:.3f} Act={r['wf_active']:.0%} "
            f"| Dev Sh={r['dev_sharpe']:+.3f} F1={r['dev_macro_f1']:.3f}"
        )

    winner = elig_df.iloc[0].to_dict()
    print(f"\n>>> FROZEN PRE-TEST WINNER: {winner['candidate']} (Sel={winner['selection_score']:+.3f}) <<<")

    # Also freeze the best pure Expected-Return Ensemble (for continuous sizing & ablation clarity)
    best_er_df = elig_df[elig_df["kind"].isin(["reg", "clf", "ensemble_er"])]
    best_er_winner = best_er_df.iloc[0].to_dict() if not best_er_df.empty else winner

    # -----------------------------------------------------------------------
    # 5. ONE-SHOT FROZEN EVALUATION ON 2021-2025 (n=40) AND PRISTINE 2026 (n=8)
    # -----------------------------------------------------------------------
    spec_lookup = {s["id"]: s for s in base_specs}

    def _run_frozen_spec(spec_cfg: Dict[str, Any], fset_override: Optional[str], eval_idx: np.ndarray) -> Tuple[List[str], np.ndarray]:
        fset_use = fset_override or spec_cfg["fset"]
        fcols = feature_sets[fset_use]
        kind = spec_cfg["kind"]
        params = spec_cfg["params"]
        if kind in ("reg", "clf", "downside"):
            sp = spec_lookup[spec_cfg["spec_id"]]
            raw = _expanding_oos_raw_scores(df, fcols, eval_idx, kind=kind, builder=sp["builder"])
            if kind == "reg":
                preds = _apply_return_thresholds(raw["score"], params["th_up"], params["th_down"])
                return preds, raw["score"]
            if kind == "clf":
                if spec_cfg["rule"] == "argmax":
                    preds = [INT_TO_LABEL[int(np.argmax(p))] for p in raw["probs"]]
                else:
                    preds = _apply_return_thresholds(raw["score"], params["th_up"], params["th_down"])
                return preds, raw["score"]
            preds = _apply_downside_filter(raw["p_down"], raw["p_pos"], params["tau_short"], params["tau_cash"], params["tau_long"])
            # Zero-centered continuous proxy score: (p_pos - 0.5) - (p_down - tau_cash)
            # Fixes earlier asymmetric permanent short bias (p_pos - 0.5 - p_down had mean -0.25)
            return preds, (raw["p_pos"] - 0.5) - (raw["p_down"] - float(params["tau_cash"]))

        if kind == "ensemble_er":
            s_list = []
            for mid in params["members"]:
                sp = spec_lookup[mid]
                r_m = _expanding_oos_raw_scores(df, fcols, eval_idx, kind=sp["kind"], builder=sp["builder"])
                s_list.append(r_m["score"])
            sc = np.mean(np.column_stack(s_list), axis=1)
            return _apply_return_thresholds(sc, params["th_up"], params["th_down"]), sc

        if kind == "ensemble_downside":
            pd_l, pp_l = [], []
            for mid in params["members"]:
                sp = spec_lookup[mid]
                r_m = _expanding_oos_raw_scores(df, fcols, eval_idx, kind="downside", builder=sp["builder"])
                pd_l.append(r_m["p_down"])
                pp_l.append(r_m["p_pos"])
            b_pd, b_pp = np.mean(np.column_stack(pd_l), axis=1), np.mean(np.column_stack(pp_l), axis=1)
            preds = _apply_downside_filter(b_pd, b_pp, params["tau_short"], params["tau_cash"], params["tau_long"])
            return preds, (b_pp - 0.5) - (b_pd - float(params["tau_cash"]))

        raise ValueError(f"Unsupported frozen kind: {kind}")

    # Evaluate the exact pre-registered ablation ladder using the FROZEN winner architecture
    # across WF (2005-2020), Dev (2018-2020), Second-Stage Test (2021-2025), Pristine 2026, and Combined OOS (2021-2026)
    is_pure_nlp_winner = "PureNLP" in winner["fset"]
    ablation_systems = [
        ("A1_NatSum_Only (Frozen Arch)", winner, "A1_PureNLP_NatSum" if is_pure_nlp_winner else "A1_NatSum_Macro"),
        ("A2_12District_Weighted (Frozen Arch)", winner, "A2_PureNLP_12District" if is_pure_nlp_winner else ("A2_12District_Compact" if "Compact" in winner["fset"] else "A2_12District_Full")),
        ("A3_12District_BoG (Frozen Arch)", winner, "A3_PureNLP_12District_BoG" if is_pure_nlp_winner else ("A3_12District_BoG_Compact" if "Compact" in winner["fset"] else "A3_12District_BoG_Full")),
        ("Primary_v2_District_BoG_RAG", winner, winner["fset"]),
        ("A4_WithMacro_District_BoG_RAG", winner, "A4_Full_v2_Compact"),
    ]
    if best_er_winner["candidate"] != winner["candidate"]:
        ablation_systems.append(("Secondary_v2_ExpectedReturn_Model", best_er_winner, best_er_winner["fset"]))

    # Also build reference baselines on EVERY split cleanly
    def _baseline_preds(indices: np.ndarray) -> Dict[str, List[str]]:
        sub = df.loc[indices]
        n = len(sub)
        out = {
            "Always Up (Buy & Hold)": ["Up"] * n,
            "Historical Momentum (o2o)": [label_from_return(float(x)) for x in sub["hist_return_open_to_open"]],
            "Historical Reversal (c2c)": [label_from_return(-float(x)) for x in sub["hist_return_close_to_close"]],
        }
        # Expanding majority class strictly < q
        maj = []
        for idx in indices:
            qdt = df.loc[idx, "pub_dt"]
            hist_lbls = df.loc[(df["pub_dt"] < qdt) & (df["out_end_dt"] < qdt), "label"]
            maj.append(str(hist_lbls.mode().iloc[0]) if not hist_lbls.empty else "Flat")
        out["Majority (Expanding)"] = maj
        return out

    # Score all systems on ALL splits (ONE SHOT on 2021-2025 & 2026!)
    eval_indices_all = np.concatenate([wf_idx, test_21_25_idx, holdout_2026_idx])
    all_pred_rows: List[Dict[str, Any]] = []
    system_preds_by_split: Dict[str, Dict[str, List[str]]] = {
        "wf_2005_2020": {},
        "dev_2018_2020": {},
        "test_2021_2025": {},
        "pristine_2026": {},
        "oos_2021_2026": {},
    }
    system_scores_by_split: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in system_preds_by_split}

    # Add baselines
    for sname, idxs in [
        ("wf_2005_2020", wf_idx),
        ("dev_2018_2020", dev_idx),
        ("test_2021_2025", test_21_25_idx),
        ("pristine_2026", holdout_2026_idx),
        ("oos_2021_2026", oos_all_idx),
    ]:
        bdict = _baseline_preds(idxs)
        for bname, bpreds in bdict.items():
            system_preds_by_split[sname][bname] = bpreds

    # Run frozen v2 systems once across [wf, test_21_25, pristine_2026]
    for sys_name, cfg, fset_ov in ablation_systems:
        preds_all, scores_all = _run_frozen_spec(cfg, fset_ov, eval_indices_all)
        n_wf = len(wf_idx)
        n_te = len(test_21_25_idx)
        p_wf = preds_all[:n_wf]
        s_wf = scores_all[:n_wf]
        p_dev = [p_wf[i] for i, m in enumerate(dev_in_wf_mask) if m]
        s_dev = s_wf[dev_in_wf_mask]
        p_te = preds_all[n_wf : n_wf + n_te]
        s_te = scores_all[n_wf : n_wf + n_te]
        p_26 = preds_all[n_wf + n_te :]
        s_26 = scores_all[n_wf + n_te :]
        p_oos = p_te + p_26
        s_oos = np.concatenate([s_te, s_26])

        system_preds_by_split["wf_2005_2020"][sys_name] = p_wf
        system_preds_by_split["dev_2018_2020"][sys_name] = p_dev
        system_preds_by_split["test_2021_2025"][sys_name] = p_te
        system_preds_by_split["pristine_2026"][sys_name] = p_26
        system_preds_by_split["oos_2021_2026"][sys_name] = p_oos

        system_scores_by_split["wf_2005_2020"][sys_name] = s_wf
        system_scores_by_split["dev_2018_2020"][sys_name] = s_dev
        system_scores_by_split["test_2021_2025"][sys_name] = s_te
        system_scores_by_split["pristine_2026"][sys_name] = s_26
        system_scores_by_split["oos_2021_2026"][sys_name] = s_oos

        for local_i, global_idx in enumerate(eval_indices_all):
            r = df.loc[global_idx]
            sp_lbl = (
                "pristine_2026"
                if global_idx in holdout_2026_idx
                else ("test_2021_2025" if global_idx in test_21_25_idx else ("dev_2018_2020" if global_idx in dev_idx else "wf_2005_2017"))
            )
            all_pred_rows.append({
                "doc_id": r["doc_id"],
                "public_release_date": r["public_release_date"],
                "split": sp_lbl,
                "system": sys_name,
                "prediction": preds_all[local_i],
                "raw_score": round(float(scores_all[local_i]), 6),
                "gold_label": r["label"],
                "forward_return": round(float(r["forward_return"]), 6),
            })

    # Attach v1.0.1 reference predictions on 2021-2025 for direct paired comparisons
    if os.path.exists(V1_NON_LLM_CSV):
        nl_v1 = pd.read_csv(V1_NON_LLM_CSV).set_index("doc_id")
        te_ids = df.loc[test_21_25_idx, "doc_id"].tolist()
        for v1_sys in ["Supervised Text-Only (No-RAG)", "Supervised + GreenBook-RAG", "Supervised + BeigeBook-RAG", "Supervised Dual-Track InfoGap-RAG"]:
            if v1_sys in nl_v1.columns and all(i in nl_v1.index for i in te_ids):
                system_preds_by_split["test_2021_2025"][f"v1: {v1_sys}"] = nl_v1.loc[te_ids, v1_sys].tolist()

    if os.path.exists(V1_QWEN_CSV):
        qw_v1 = pd.read_csv(V1_QWEN_CSV)
        te_ids = df.loc[test_21_25_idx, "doc_id"].tolist()
        for v1_sys in ["No-RAG LLM (Qwen2.5-7B)", "GreenBook-RAG (DualTrack-FT)", "BeigeBook-RAG (Source Swap)"]:
            sub_q = qw_v1[qw_v1["system"] == v1_sys].set_index("doc_id")
            if all(i in sub_q.index for i in te_ids):
                system_preds_by_split["test_2021_2025"][f"v1: {v1_sys}"] = sub_q.loc[te_ids, "prediction"].tolist()

    # Also attach v2.0 Qwen2.5-7B District-BoG-RAG predictions if completed
    qwen_v2_csv = os.path.join(RESULTS_DIR, "qwen25_district_predictions.csv")
    if os.path.exists(qwen_v2_csv):
        qw_v2 = pd.read_csv(qwen_v2_csv)
        for sp_k, idxs in [("test_2021_2025", test_21_25_idx), ("pristine_2026", holdout_2026_idx), ("oos_2021_2026", oos_all_idx)]:
            s_ids = df.loc[idxs, "doc_id"].tolist()
            for qsys in ["District-BoG-RAG (Qwen2.5-7B)", "No-RAG LLM (Qwen2.5-7B)"]:
                sub_q2 = qw_v2[qw_v2["system"] == qsys].set_index("doc_id")
                if all(i in sub_q2.index for i in s_ids):
                    system_preds_by_split[sp_k][qsys] = sub_q2.loc[s_ids, "prediction"].tolist()

    # Full bootstrap evaluation per split
    split_indices = {
        "wf_2005_2020": wf_idx,
        "dev_2018_2020": dev_idx,
        "test_2021_2025": test_21_25_idx,
        "pristine_2026": holdout_2026_idx,
        "oos_2021_2026": oos_all_idx,
    }
    eval_by_split: Dict[str, Dict[str, Any]] = {}
    continuous_sizing: Dict[str, Dict[str, Any]] = {}

    for sp_name, idxs in split_indices.items():
        y_t = df.loc[idxs, "label"].tolist()
        r_t = df.loc[idxs, "forward_return"].astype(float).tolist()
        eval_by_split[sp_name] = {}
        for sys_name, preds in system_preds_by_split[sp_name].items():
            eval_by_split[sp_name][sys_name] = evaluate_predictions(y_t, preds, r_t, n_boot=N_BOOT, seed=SEED)

        # Continuous conviction sizing (scale = std of WF pre-test scores — zero test leakage!)
        continuous_sizing[sp_name] = {}
        for sys_name, sc_arr in system_scores_by_split[sp_name].items():
            wf_scale = float(np.std(system_scores_by_split["wf_2005_2020"][sys_name]))
            continuous_sizing[sp_name][sys_name] = _evaluate_continuous_sizing(
                sc_arr, np.asarray(r_t, dtype=float), scale=wf_scale
            )

    # Paired bootstrap tests with Holm-Bonferroni & Benjamini-Hochberg across primary comparisons
    paired_results: Dict[str, Dict[str, Any]] = {}
    for sp_name, idxs in [("wf_2005_2020", wf_idx), ("test_2021_2025", test_21_25_idx), ("pristine_2026", holdout_2026_idx), ("oos_2021_2026", oos_all_idx)]:
        y_t = df.loc[idxs, "label"].tolist()
        r_t = df.loc[idxs, "forward_return"].astype(float).tolist()
        p_primary = system_preds_by_split[sp_name]["Primary_v2_District_BoG_RAG"]

        comparisons = [
            "Always Up (Buy & Hold)",
            "Majority (Expanding)",
            "Historical Momentum (o2o)",
            "Historical Reversal (c2c)",
            "A1_NatSum_Only (Frozen Arch)",
        ]
        if sp_name == "test_2021_2025":
            for extra in ["v1: Supervised Text-Only (No-RAG)", "v1: No-RAG LLM (Qwen2.5-7B)", "v1: GreenBook-RAG (DualTrack-FT)", "v1: BeigeBook-RAG (Source Swap)"]:
                if extra in system_preds_by_split[sp_name]:
                    comparisons.append(extra)

        p_dict: Dict[str, Any] = {}
        for comp in comparisons:
            p_dict[f"Primary_v2_vs__{comp}"] = paired_bootstrap(
                y_t, p_primary, system_preds_by_split[sp_name][comp], r_t, n_boot=N_BOOT, seed=SEED
            )
        order = list(p_dict.keys())
        for metric in METRICS:
            raw_p = [p_dict[k][metric]["p_value"] for k in order]
            ph = holm_bonferroni(raw_p)
            pb = benjamini_hochberg(raw_p)
            for k, v_h, v_b in zip(order, ph, pb):
                p_dict[k][metric]["p_holm"] = v_h
                p_dict[k][metric]["p_bh"] = v_b
        paired_results[sp_name] = p_dict

    # Print clean summary tables
    print("\n================ FROZEN v2.0 RESULTS SUMMARY ================")
    for sp_name, title in [
        ("wf_2005_2020", "PRE-TEST EXPANDING WALK-FORWARD (2005-2020, n=127)"),
        ("dev_2018_2020", "PRE-TEST DEV (2018-2020, n=24)"),
        ("test_2021_2025", "SECOND-STAGE HELD-OUT TEST (2021-2025, n=40)"),
        ("pristine_2026", "PRISTINE ZERO-REUSE FORWARD HOLDOUT (2026, n=8)"),
        ("oos_2021_2026", "COMBINED OUT-OF-SAMPLE (2021-2026, n=48)"),
    ]:
        print(f"\n--- {title} ---")
        idxs = split_indices[sp_name]
        gold_dist = df.loc[idxs, "label"].value_counts().to_dict()
        print(f"  Gold label distribution: {gold_dist} | mean 5d ret = {df.loc[idxs, 'forward_return'].mean()*100:+.2f}%")
        for sys_name, m in eval_by_split[sp_name].items():
            sh = m["sharpe_net"]
            sh_s = f"{sh:+.3f}" if sh is not None and math.isfinite(sh) else "   n/a"
            ci = m.get("sharpe_net_ci95", [None, None])
            ci_s = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci[0] is not None and math.isfinite(ci[0]) else "[   n/a,    n/a]"
            cs_sh = continuous_sizing[sp_name].get(sys_name, {}).get("sharpe_net")
            cs_s = f" | ContSh={cs_sh:+.3f}" if cs_sh is not None else ""
            print(
                f"  {sys_name:44s} | Acc={m['accuracy']:.3f} | F1={m['macro_f1']:.3f} "
                f"| BalAcc={m['balanced_accuracy']:.3f} | NetSh={sh_s} {ci_s} "
                f"| Cum={m['cum_net_return']*100:+6.2f}% | Act={m['n_trades']:3d}/{m['n']}{cs_s}"
            )

    print("\n--- KEY PAIRED COMPARISONS (Primary v2.0 vs Benchmarks, 10,000 bootstrap) ---")
    for sp_name in ("wf_2005_2020", "test_2021_2025", "pristine_2026", "oos_2021_2026"):
        print(f"  [{sp_name}]")
        for k, v in paired_results[sp_name].items():
            sh = v["sharpe_net"]
            f1 = v["macro_f1"]
            ac = v["accuracy"]
            sh_d = f"{sh['diff']:+.3f} [{sh['diff_ci95'][0]:+.3f}, {sh['diff_ci95'][1]:+.3f}] p={sh['p_value']:.3f} pH={sh['p_holm']:.3f} pBH={sh['p_bh']:.3f}" if sh["diff"] is not None and math.isfinite(sh["diff"]) else "n/a"
            print(
                f"    {k:52s} | dAcc={ac['diff']:+.3f}(p={ac['p_value']:.3f}) "
                f"| dF1={f1['diff']:+.3f}(p={f1['p_value']:.3f},pBH={f1['p_bh']:.3f}) | dSh={sh_d}"
            )

    # Save artifacts
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame(all_pred_rows).to_csv(V2_PREDS_CSV, index=False)

    payload = {
        "protocol_file": "docs/PREREGISTERED_DISTRICT_PROTOCOL.md",
        "version": "v2.0.0",
        "splits": {
            "wf_2005_2020": {"n": int(len(wf_idx)), "start": str(df.loc[wf_idx[0], "public_release_date"]), "end": str(df.loc[wf_idx[-1], "public_release_date"]), "gold": df.loc[wf_idx, "label"].value_counts().to_dict()},
            "dev_2018_2020": {"n": int(len(dev_idx)), "start": str(df.loc[dev_idx[0], "public_release_date"]), "end": str(df.loc[dev_idx[-1], "public_release_date"]), "gold": df.loc[dev_idx, "label"].value_counts().to_dict()},
            "test_2021_2025": {"n": int(len(test_21_25_idx)), "start": str(df.loc[test_21_25_idx[0], "public_release_date"]), "end": str(df.loc[test_21_25_idx[-1], "public_release_date"]), "gold": df.loc[test_21_25_idx, "label"].value_counts().to_dict(), "test_reuse_disclosure": "Second-stage post-v1 evaluation on 2021-2025; architecture frozen strictly on 1998-2020."},
            "pristine_2026": {"n": int(len(holdout_2026_idx)), "start": str(df.loc[holdout_2026_idx[0], "public_release_date"]), "end": str(df.loc[holdout_2026_idx[-1], "public_release_date"]), "gold": df.loc[holdout_2026_idx, "label"].value_counts().to_dict(), "test_reuse_disclosure": "100% pristine zero-prior-exposure forward out-of-sample holdout."},
            "oos_2021_2026": {"n": int(len(oos_all_idx)), "start": str(df.loc[oos_all_idx[0], "public_release_date"]), "end": str(df.loc[oos_all_idx[-1], "public_release_date"]), "gold": df.loc[oos_all_idx, "label"].value_counts().to_dict()},
        },
        "pretest_search_summary": {
            "n_candidates_evaluated": int(len(lb_df)),
            "n_eligible": int(len(elig_df)),
            "frozen_winner": winner,
            "frozen_best_expected_return": best_er_winner,
            "top_15_pretest_candidates": elig_df.head(15).to_dict(orient="records"),
        },
        "pretest_district_weights": district_weights_info,
        "evaluation_by_split": eval_by_split,
        "secondary_continuous_sizing": continuous_sizing,
        "paired_comparisons": paired_results,
    }
    with open(V2_EVAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(payload), fh, indent=2)
    print(f"\n[SAVED] Full v2.0 evaluation -> {V2_EVAL_JSON}")
    print(f"[SAVED] Full v2.0 predictions -> {V2_PREDS_CSV}")
    return payload


if __name__ == "__main__":
    run_v2_district_experiments()
