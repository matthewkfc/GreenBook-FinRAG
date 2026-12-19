"""
src/forecast_models.py
Supervised Dual-Track Forecasting Models & Non-LLM Baselines for GreenBook-FinRAG.

Strict Chronological Protocol (Zero Leakage):
- Train: pre-2018 Beige Books (1998-2017 in v1) — fits scalers, PCA, and classifiers ONLY here.
- Dev:   2018-2020 (n=24 Beige Books) — selects regularization C and probability calibration ONLY here.
- Test:  2021-2025 (n=40 Beige Books) — scored ONCE after freezing all hyperparameters on Dev.
- Every retrieved Greenbook satisfies BOTH public_release_date < q AND outcome_end_date < q.
- Every retrieved Beige Book satisfies public_release_date < q AND outcome_end_date < q.

Saves all non-LLM + supervised predictions for Dev and Test to results/non_llm_predictions.csv
and detailed summary metrics to results/supervised_models_summary.json.
"""

import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModel, AutoTokenizer

from src.baselines import LABELS, label_from_return, run_constant, run_historical, run_majority
from src.data_cleaning import CLEANING_VERSION, COVERAGE_WINDOW_ID, PROCESSED_V1_CSV, load_v1_compat
from src.evaluate import evaluate_predictions, paired_bootstrap
from src.event_study import DEV_BEFORE, FINBERT_CACHE_CSV, TRAIN_BEFORE
from src.retrieval_train import (
    BASE_ENCODER_NAME,
    BM25Index,
    encode_documents,
    train_dual_track_retriever,
)
from src.runtime import get_run_env, resolve_device

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NON_LLM_PREDS_CSV = os.path.join(ROOT_DIR, "results", "non_llm_predictions.csv")
SUPERVISED_JSON = os.path.join(ROOT_DIR, "results", "supervised_models_summary.json")


def _vote(labels: List[str], default: str = "Flat") -> str:
    if not labels:
        return default
    return max(labels, key=lambda lbl: (labels.count(lbl), -labels.index(lbl)))


def _build_retrieval_features(
    df: pd.DataFrame,
    scores_df: pd.DataFrame,
    gb_vecs: np.ndarray,
    bb_vecs: np.ndarray,
    gb_vecs_frozen: np.ndarray,
    bb_vecs_frozen: np.ndarray,
    k: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    For every Beige Book query q, computes strictly time-gated features from:
      - Track A (Greenbook corpus via DualTrack-FT; public_release_date < q & outcome_end_date < q)
      - Track B (BeigeBook corpus via BM25; public_release_date < q & outcome_end_date < q)
      - Historical Information-Gap (for eligible Greenbooks whose paired Beige Book is also < q)
    Also computes non-LLM retrieval-vote baselines across retrieval methods & label clocks.
    """
    merged = df.merge(scores_df.drop(columns=["source"]), on="doc_id", how="left")
    gb_df = merged[merged["source"] == "Greenbook"].reset_index(drop=True)
    bb_df = merged[merged["source"] == "BeigeBook"].reset_index(drop=True)
    by_id = merged.set_index("doc_id")

    gb_pub = pd.to_datetime(gb_df["public_release_date"])
    gb_out = pd.to_datetime(gb_df["outcome_end_date"])
    bb_pub = pd.to_datetime(bb_df["public_release_date"])
    bb_out = pd.to_datetime(bb_df["outcome_end_date"])

    bm25_gb = BM25Index(gb_df["text"].tolist())
    bm25_bb = BM25Index(bb_df["text"].tolist())

    vote_gb_frozen_postpub: List[str] = []
    vote_gb_ft_contemp: List[str] = []
    vote_bb_bm25: List[str] = []

    feat_rows: List[Dict[str, float]] = []

    for i, row in bb_df.iterrows():
        q_dt = pd.to_datetime(row["public_release_date"])
        q_text = str(row["text"])

        # --- Strict time-gated Greenbook retrieval ---
        elig_gb = np.where((gb_pub < q_dt) & (gb_out < q_dt))[0]
        if len(elig_gb) > 0:
            sim_f = gb_vecs_frozen[elig_gb] @ bb_vecs_frozen[i]
            top_f = elig_gb[np.argsort(-sim_f)[: min(k, len(elig_gb))]]
            vote_gb_frozen_postpub.append(_vote(gb_df.iloc[top_f]["target_label"].tolist()))

            sim_ft = gb_vecs[elig_gb] @ bb_vecs[i]
            top_ft = elig_gb[np.argsort(-sim_ft)[: min(k, len(elig_gb))]]
            top_ft_sims = np.sort(sim_ft)[::-1][: len(top_ft)]
            w_gb = np.exp(5.0 * (top_ft_sims - top_ft_sims.max()))
            w_gb = w_gb / w_gb.sum()

            top_gb_rows = gb_df.iloc[top_ft]
            vote_gb_ft_contemp.append(_vote(top_gb_rows["contemp_label"].tolist()))

            gb_w_contemp_ret = float(np.sum(w_gb * top_gb_rows["contemp_5d_return"].to_numpy(dtype=float)))
            gb_w_finbert = float(np.sum(w_gb * top_gb_rows["finbert_net"].to_numpy(dtype=float)))
            gb_w_unc = float(np.sum(w_gb * top_gb_rows["uncertainty_rate"].to_numpy(dtype=float)))
            gb_mean_sim = float(top_ft_sims.mean())
            gb_regime_match = float(
                np.mean([str(r) == str(row["policy_regime"]) for r in top_gb_rows["policy_regime"]])
            )

            # Historical Information Gap of retrieved Greenbooks (GB_j finbert minus paired BB_j finbert)
            gaps = []
            for _, gr in top_gb_rows.iterrows():
                pid = str(gr.get("paired_doc_id", ""))
                if pid and pid in by_id.index:
                    gaps.append(float(gr["finbert_net"]) - float(by_id.loc[pid, "finbert_net"]))
            gb_hist_infogap = float(np.mean(gaps)) if gaps else 0.0
            # Expected latent Greenbook tone implied by retrieved historical gap
            implied_gb_gap_surprise = float(row["finbert_net"]) - gb_w_finbert
        else:
            vote_gb_frozen_postpub.append("Flat")
            vote_gb_ft_contemp.append("Flat")
            gb_w_contemp_ret = 0.0
            gb_w_finbert = 0.0
            gb_w_unc = 0.0
            gb_mean_sim = 0.0
            gb_regime_match = 0.0
            gb_hist_infogap = 0.0
            implied_gb_gap_surprise = 0.0

        # --- Strict time-gated Beige Book retrieval (Source Swap, Proposal Ablation 3) ---
        elig_bb = np.where((bb_pub < q_dt) & (bb_out < q_dt))[0]
        if len(elig_bb) > 0:
            sc_bb = bm25_bb.score_all(q_text)[elig_bb]
            top_bb = elig_bb[np.argsort(-sc_bb)[: min(k, len(elig_bb))]]
            top_bb_sc = np.sort(sc_bb)[::-1][: len(top_bb)]
            w_bb = top_bb_sc / max(top_bb_sc.sum(), 1e-9)
            top_bb_rows = bb_df.iloc[top_bb]
            vote_bb_bm25.append(_vote(top_bb_rows["target_label"].tolist()))

            bb_w_ret = float(np.sum(w_bb * top_bb_rows["forward_5d_return"].to_numpy(dtype=float)))
            bb_w_finbert = float(np.sum(w_bb * top_bb_rows["finbert_net"].to_numpy(dtype=float)))
            bb_regime_match = float(
                np.mean([str(r) == str(row["policy_regime"]) for r in top_bb_rows["policy_regime"]])
            )
            bb_tone_surprise = float(row["finbert_net"]) - bb_w_finbert
        else:
            vote_bb_bm25.append("Flat")
            bb_w_ret = 0.0
            bb_w_finbert = 0.0
            bb_regime_match = 0.0
            bb_tone_surprise = 0.0

        feat_rows.append(
            {
                # Base text + strictly observable pre-query macro state
                "bb_finbert_net": float(row["finbert_net"]),
                "bb_p_pos": float(row["p_positive"]),
                "bb_p_neg": float(row["p_negative"]),
                "bb_unc": float(row["uncertainty_rate"]),
                "bb_hawk": float(row["hawk_rate"]),
                "bb_dove": float(row["dove_rate"]),
                "hist_o2o": float(row["hist_return_open_to_open"]),
                "prior_20d_ret": float(row["prior_20d_ret"]),
                "prior_20d_vol": float(row["prior_20d_vol"]),
                "vix_level": float(row["vix_level"]),
                "irx_chg_90d": float(row["irx_chg_90d"]),
                # Track A: Time-gated Greenbook RAG features
                "gb_w_contemp_ret": gb_w_contemp_ret,
                "gb_w_finbert": gb_w_finbert,
                "gb_w_unc": gb_w_unc,
                "gb_mean_sim": gb_mean_sim,
                "gb_regime_match": gb_regime_match,
                "gb_hist_infogap": gb_hist_infogap,
                "implied_gb_gap_surprise": implied_gb_gap_surprise,
                # Track B: Time-gated BeigeBook Source-Swap features
                "bb_w_ret": bb_w_ret,
                "bb_w_finbert": bb_w_finbert,
                "bb_regime_match": bb_regime_match,
                "bb_tone_surprise": bb_tone_surprise,
            }
        )

    votes = {
        "Retrieval vote (GB Frozen, post-pub)": vote_gb_frozen_postpub,
        "Retrieval vote (GB DualTrack-FT, contemp)": vote_gb_ft_contemp,
        "Retrieval vote (BB-swap, BM25)": vote_bb_bm25,
    }
    return pd.DataFrame(feat_rows, index=bb_df["doc_id"]), votes


def _fit_select_predict(
    X_all: np.ndarray,
    bb_df: pd.DataFrame,
    c_grid: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Strictly chronological Train -> Dev hyperparameter selection -> frozen Test prediction.
    Selects regularization C and class_weight on Dev (2018-2020) Macro-F1 (primary directional
    balance metric) strictly without touching Held-out Test (2021-2025).
    """
    q = pd.to_datetime(bb_df["public_release_date"])
    train_m = (q < TRAIN_BEFORE).to_numpy()
    dev_m = ((q >= TRAIN_BEFORE) & (q < DEV_BEFORE)).to_numpy()
    test_m = (q >= DEV_BEFORE).to_numpy()

    y_all = bb_df["target_label"].to_numpy()
    r_all = bb_df["forward_5d_return"].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_all[train_m])
    X_dv = scaler.transform(X_all[dev_m])

    best_score = -1e9
    best_cfg = None
    best_dev_preds = None

    for C in c_grid:
        for cw in (None, "balanced"):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=42)
            clf.fit(X_tr, y_all[train_m])
            dv_p = clf.predict(X_dv).tolist()
            m_dv = evaluate_predictions(y_all[dev_m].tolist(), dv_p, r_all[dev_m].tolist(), n_boot=500, seed=42)
            # Select strictly on Dev Macro-F1 (tie-break on Dev Accuracy)
            score = m_dv["macro_f1"] + 0.05 * m_dv["accuracy"]
            if score > best_score:
                best_score = score
                best_cfg = {"C": C, "class_weight": cw, "dev_macro_f1": m_dv["macro_f1"], "dev_acc": m_dv["accuracy"]}
                best_dev_preds = dv_p

    # Refit chosen config strictly on Train+Dev (all < 2021-01-01) to predict Held-out Test (2021-2025)
    # Wait: keep Train-only model for Dev predictions and Train+Dev refit (same frozen C/cw) for Test
    scaler_td = StandardScaler()
    td_m = train_m | dev_m
    X_td = scaler_td.fit_transform(X_all[td_m])
    X_te = scaler_td.transform(X_all[test_m])

    clf_tr = LogisticRegression(C=best_cfg["C"], class_weight=best_cfg["class_weight"], max_iter=1000, random_state=42)
    clf_tr.fit(X_tr, y_all[train_m])
    tr_preds = clf_tr.predict(X_tr).tolist()

    clf_td = LogisticRegression(C=best_cfg["C"], class_weight=best_cfg["class_weight"], max_iter=1000, random_state=42)
    clf_td.fit(X_td, y_all[td_m])
    te_preds = clf_td.predict(X_te).tolist()

    full_preds = [""] * len(bb_df)
    for idx_i, p in zip(np.where(train_m)[0], tr_preds):
        full_preds[idx_i] = p
    for idx_i, p in zip(np.where(dev_m)[0], best_dev_preds):
        full_preds[idx_i] = p
    for idx_i, p in zip(np.where(test_m)[0], te_preds):
        full_preds[idx_i] = p

    return full_preds, best_cfg


def run_all_non_llm_and_supervised(df: pd.DataFrame) -> Dict[str, Any]:
    scores_df = pd.read_csv(FINBERT_CACHE_CSV)
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(BASE_ENCODER_NAME)
    frozen_model = AutoModel.from_pretrained(BASE_ENCODER_NAME, attn_implementation="eager").to(device).eval()
    ft_model, _, _ = train_dual_track_retriever(df, force_retrain=False)

    gb_df = df[df["source"] == "Greenbook"].reset_index(drop=True)
    bb_df = df[df["source"] == "BeigeBook"].reset_index(drop=True)

    gb_ft = encode_documents(ft_model, tokenizer, gb_df["text"].tolist(), device, chunked=True)
    bb_ft = encode_documents(ft_model, tokenizer, bb_df["text"].tolist(), device, chunked=True)
    gb_fr = encode_documents(frozen_model, tokenizer, gb_df["text"].tolist(), device, chunked=False)
    bb_fr = encode_documents(frozen_model, tokenizer, bb_df["text"].tolist(), device, chunked=False)

    feat_df, votes = _build_retrieval_features(df, scores_df, gb_ft, bb_ft, gb_fr, bb_fr, k=3)

    # Fit PCA(8) strictly on Train Beige Book embeddings to avoid any leakage
    q = pd.to_datetime(bb_df["public_release_date"])
    train_m = (q < TRAIN_BEFORE).to_numpy()
    pca = PCA(n_components=8, random_state=42)
    pca.fit(bb_ft[train_m])
    bb_pca = pca.transform(bb_ft)

    base_cols = [
        "bb_finbert_net", "bb_p_pos", "bb_p_neg", "bb_unc", "bb_hawk", "bb_dove",
        "hist_o2o", "prior_20d_ret", "prior_20d_vol", "vix_level", "irx_chg_90d",
    ]
    gb_cols = [
        "gb_w_contemp_ret", "gb_w_finbert", "gb_w_unc", "gb_mean_sim",
        "gb_regime_match", "gb_hist_infogap", "implied_gb_gap_surprise",
    ]
    bb_swap_cols = ["bb_w_ret", "bb_w_finbert", "bb_regime_match", "bb_tone_surprise"]

    X_text_only = np.hstack([feat_df[base_cols].to_numpy(), bb_pca])
    X_gb_rag = np.hstack([feat_df[base_cols + gb_cols].to_numpy(), bb_pca])
    X_bb_rag = np.hstack([feat_df[base_cols + bb_swap_cols].to_numpy(), bb_pca])
    X_dual_rag = np.hstack([feat_df[base_cols + gb_cols + bb_swap_cols].to_numpy(), bb_pca])

    sup_preds = {}
    sup_cfgs = {}
    for name, X_mat in (
        ("Supervised Text-Only (No-RAG)", X_text_only),
        ("Supervised + GreenBook-RAG", X_gb_rag),
        ("Supervised + BeigeBook-RAG", X_bb_rag),
        ("Supervised Dual-Track InfoGap-RAG", X_dual_rag),
    ):
        p_list, cfg = _fit_select_predict(X_mat, bb_df)
        sup_preds[name] = p_list
        sup_cfgs[name] = cfg

    # FinBERT zero-shot directly from cached scores (argmax p_pos / p_neg / p_neu)
    bb_sc = bb_df[["doc_id"]].merge(scores_df, on="doc_id", how="left")
    fb_argmax = np.argmax(bb_sc[["p_positive", "p_negative", "p_neutral"]].to_numpy(), axis=1)
    fb_preds = [LABELS[i] for i in fb_argmax]

    all_preds: Dict[str, List[str]] = {
        "Majority (expanding)": run_majority(df).tolist(),
        "Always Up (buy & hold)": run_constant(df, "Up").tolist(),
        "Historical momentum (o2o)": run_historical(df, mode="momentum", price_basis="open_to_open").tolist(),
        "Historical reversal (o2o)": run_historical(df, mode="reversal", price_basis="open_to_open").tolist(),
        "Historical momentum (c2c)": run_historical(df, mode="momentum", price_basis="close_to_close").tolist(),
        "Historical reversal (c2c)": run_historical(df, mode="reversal", price_basis="close_to_close").tolist(),
        "FinBERT (zero-shot)": fb_preds,
    }
    all_preds.update(votes)
    all_preds.update(sup_preds)

    # Save prediction matrix
    pred_table = pd.DataFrame({"doc_id": bb_df["doc_id"], "public_release_date": bb_df["public_release_date"], "target_label": bb_df["target_label"], "forward_5d_return": bb_df["forward_5d_return"]})
    for k_name, v_list in all_preds.items():
        pred_table[k_name] = v_list
    pred_table.to_csv(NON_LLM_PREDS_CSV, index=False)

    # Score on Held-Out Test (2021-2025, n=40)
    test_m = (q >= DEV_BEFORE).to_numpy()
    y_test = bb_df.loc[test_m, "target_label"].tolist()
    r_test = bb_df.loc[test_m, "forward_5d_return"].astype(float).tolist()

    print(f"\n=== NON-LLM & SUPERVISED MODELS — HELD-OUT TEST (2021-2025, n={len(y_test)}) ===")
    summary: Dict[str, Any] = {
        "metadata": {
            "cleaning_version": CLEANING_VERSION,
            "coverage_window": COVERAGE_WINDOW_ID,
            "run_env": get_run_env(),
            "device": device,
            "n_train": int(train_m.sum()),
            "n_dev": int(((q >= TRAIN_BEFORE) & (q < DEV_BEFORE)).sum()),
            "n_test": int(len(y_test)),
        },
        "n_test": len(y_test),
        "selected_configs": sup_cfgs,
        "test_systems": {},
        "paired_comparisons": {},
    }
    for name, plist in all_preds.items():
        yp = [p for p, m in zip(plist, test_m) if m]
        m = evaluate_predictions(y_test, yp, r_test, n_boot=10_000, seed=42)
        summary["test_systems"][name] = m
        sh_str = "n/a" if not np.isfinite(m["sharpe_net"]) else f"{m['sharpe_net']:+.3f} [{m['sharpe_net_ci95'][0]:+.3f}, {m['sharpe_net_ci95'][1]:+.3f}]"
        print(
            f"  {name:42s} | Acc={m['accuracy']:.3f} [{m['accuracy_ci95'][0]:.3f},{m['accuracy_ci95'][1]:.3f}] "
            f"| F1={m['macro_f1']:.3f} [{m['macro_f1_ci95'][0]:.3f},{m['macro_f1_ci95'][1]:.3f}] "
            f"| Bal={m['balanced_accuracy']:.3f} | SR={sh_str:24s} | Tr={m['n_trades']:2d}"
        )

    # Paired checks between Supervised Dual-Track and Supervised Text-Only / Always Up
    for a_name, b_name in (
        ("Supervised Dual-Track InfoGap-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised + GreenBook-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised + BeigeBook-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised Dual-Track InfoGap-RAG", "Always Up (buy & hold)"),
        ("Supervised Dual-Track InfoGap-RAG", "FinBERT (zero-shot)"),
    ):
        ya = [p for p, m in zip(all_preds[a_name], test_m) if m]
        yb = [p for p, m in zip(all_preds[b_name], test_m) if m]
        pb = paired_bootstrap(y_test, ya, yb, r_test, n_boot=10_000, seed=42)
        summary["paired_comparisons"][f"{a_name} - {b_name}"] = pb
        print(
            f"  Paired {a_name} - {b_name}:\n"
            f"    Acc {pb['accuracy']['diff']:+.3f} [{pb['accuracy']['diff_ci95'][0]:+.3f},{pb['accuracy']['diff_ci95'][1]:+.3f}] (p={pb['accuracy']['p_value']:.3f}) | "
            f"F1 {pb['macro_f1']['diff']:+.3f} [{pb['macro_f1']['diff_ci95'][0]:+.3f},{pb['macro_f1']['diff_ci95'][1]:+.3f}] (p={pb['macro_f1']['p_value']:.3f}) | "
            f"SR {pb['sharpe_net']['diff']:+.3f} [{pb['sharpe_net']['diff_ci95'][0]:+.3f},{pb['sharpe_net']['diff_ci95'][1]:+.3f}] (p={pb['sharpe_net']['p_value']:.3f})"
        )

    with open(SUPERVISED_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    df = load_v1_compat(PROCESSED_V1_CSV)
    run_all_non_llm_and_supervised(df)


if __name__ == "__main__":
    main()
