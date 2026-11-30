"""Key results for the app, read from the committed files in results/.

Nothing here is computed from scratch: every number is looked up in a table
written by the pipeline (the same tables that feed the README and report), and
formatted with the same rounding rules as `minesense.numbers`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
PI_FT, SVM = "PI-FT-Transformer (physics features + loss)", "SVM (RBF)"
PROBS = [f"p{k}" for k in range(5)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pval(x: float) -> str:
    """Same rule as the README: '< 0.001', 2 significant figures below 0.01, etc."""
    if x < 0.001:
        return "< 0.001"
    return "= " + (f"{x:.2g}" if x < 0.01 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}")


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


@st.cache_data(show_spinner=False)
def key_numbers() -> dict:
    """The headline numbers used by the Home, Results and About pages."""
    s3 = table("stage3_summary.csv").set_index("model")
    sig = table("significance_tests.csv")
    acc_test = sig[(sig.model_a == PI_FT) & (sig.model_b == SVM) & (sig.metric == "accuracy")].iloc[0]
    noise = table("noise_robustness.csv").set_index(["model", "sigma"])
    ntest = table("noise_robustness_tests.csv").set_index(["sigma", "metric"]).loc[(0.5, "mine_missed")]
    sel = table("selective_prediction.csv").set_index(["model", "score"])
    stest = table("selective_prediction_tests.csv").set_index(["baseline", "metric"]).loc[(SVM, "acc_at_50")]
    unc = table("mc_dropout_uncertainty.csv").set_index(["model", "flag_policy"]).loc[
        (PI_FT, "softmax entropy (1 pass)")]
    loso = [float(v.split(" ")[0]) for v in table("loso_summary.csv")["accuracy"]]
    edge = json.loads((TABLES / "edge_export.json").read_text())
    audit = json.loads((TABLES / "data_audit.json").read_text())["quality"]
    return {
        "rows": audit["rows"], "class_min": min(audit["class_counts"].values()),
        "class_max": max(audit["class_counts"].values()),
        "pi_acc": pct(s3.loc[PI_FT, "accuracy"]), "svm_acc": pct(s3.loc[SVM, "accuracy"]),
        "acc_gap": f"{100 * (s3.loc[SVM, 'accuracy'] - s3.loc[PI_FT, 'accuracy']):.1f}",
        "pi_acc_min": pct(s3.loc[PI_FT, "accuracy_min"]), "pi_acc_max": pct(s3.loc[PI_FT, "accuracy_max"]),
        "pi_det": pct(s3.loc[PI_FT, "detection"]),
        "acc_p": pval(acc_test.p_corrected_t),
        "pi_miss": pct(s3.loc[PI_FT, "mine_missed"]), "svm_miss": pct(s3.loc[SVM, "mine_missed"]),
        "pi_fa": pct(s3.loc[PI_FT, "false_alarm"]), "svm_fa": pct(s3.loc[SVM, "false_alarm"]),
        # Gaussian test-time noise of 0.5x each input's training spread
        "noise_pi_miss": pct(noise.loc[(PI_FT, 0.5), "mine_missed_mean"]),
        "noise_svm_miss": pct(noise.loc[(SVM, 0.5), "mine_missed_mean"]),
        "noise_fewer": int(ntest.losses),          # folds where PI-FT missed fewer mines
        "noise_p": pval(ntest.p_corrected_t),
        # only the 50% most confident readings decided automatically
        "sel_pi": pct(sel.loc[(PI_FT, "MC-dropout entropy"), "acc_at_50_mean"]),
        "sel_svm": pct(sel.loc[(SVM, "max probability"), "acc_at_50_mean"]),
        "sel_wins": int(stest.wins), "sel_losses": int(stest.losses),
        "sel_p_wilcoxon": pval(stest.p_wilcoxon), "sel_p": pval(stest.p_corrected_t),
        # the deployed one-pass flag
        "flag_share": pct(unc.flagged_share), "flag_acc_conf": pct(unc.accuracy_confident),
        "flag_acc_flagged": pct(unc.accuracy_flagged), "flag_miss": pct(unc.mine_missed_unflagged),
        "loso_min": pct(min(loso)), "loso_max": pct(max(loso)),
        "int8_kb": f"{edge['size_kb']['onnx_int8']:.0f}", "fp32_kb": f"{edge['size_kb']['onnx_fp32']:.0f}",
        "int8_agree": f"{100 * edge['parity_vs_pytorch']['int8']['argmax_agreement_random']:.2f}%",
        "int8_us": f"{1000 * edge['timing_one_cpu_thread']['onnx_int8']['batch1_ms']:.0f}",
        "params": f"{edge['parameters']:,}",
    }


def noise_frame(metric: str) -> pd.DataFrame:
    """noise_robustness.csv as plotted: one row per model and noise level, the
    chosen column as 'value', and PI-FT / SVM / other models as 'group'."""
    nz = table("noise_robustness.csv")
    group = nz["model"].map({PI_FT: "PI-FT (physics-informed)", SVM: "SVM"}).fillna("Other models")
    return pd.DataFrame({"model": nz["model"], "sigma": nz["sigma"], "value": nz[metric],
                         "group": group})


def risk_coverage(correct: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy among the most confident fraction, for every coverage level
    (same definition as minesense.reliability.risk_coverage)."""
    order = np.argsort(-score, kind="stable")
    acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    return np.arange(1, len(order) + 1) / len(order), acc


@st.cache_data(show_spinner=False)
def coverage_curves() -> pd.DataFrame:
    """Risk-coverage curves of PI-FT and the SVM from the saved CV predictions."""
    dl = pd.read_csv(ROOT / "results" / "reliability" / "dl_predictions.csv")
    pi = dl[dl.model == "pi_ft"]
    svm = pd.read_csv(ROOT / "results" / "cv" / "svm" / "predictions.csv").sort_values(
        ["seed", "fold", "row"])
    p_mc = pi[[f"mc_{c}" for c in PROBS]].to_numpy()
    p_svm = svm[PROBS].to_numpy()
    out = []
    for label, correct, score in (
            ("PI-FT (physics-informed)", p_mc.argmax(1) == pi.y.to_numpy(), -pi.entropy.to_numpy()),
            ("SVM", p_svm.argmax(1) == svm.y.to_numpy(), p_svm.max(1))):
        cov, acc = risk_coverage(correct, score)
        keep = np.linspace(0, len(cov) - 1, 120).astype(int)   # 120 points draw a smooth line
        out.append(pd.DataFrame({"model": label, "coverage": cov[keep], "accuracy": acc[keep]}))
    return pd.concat(out, ignore_index=True)
