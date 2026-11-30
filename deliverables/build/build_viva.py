"""Build deliverables/viva_notes.md: the 15 most likely viva questions with short
answers. Every number is a {{key}} placeholder filled from results/.

    python deliverables/build/build_viva.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
from common import T  # noqa: E402

QA = [
    ("The SVM is more accurate. Why did you choose the deep learning model?",
     "The accuracy gap is small and not significant: SVM {{accpct_svm}}% against PI-FT "
     "{{accpct_pi_ft}}% (corrected t-test p {{pt_pi_ft_vs_svm_accuracy}}). PI-FT wins where "
     "safety matters: on the 50% of readings it is most confident about it is right "
     "{{sel_pi_ft_mc_fifty}}% of the time (SVM {{sel_svm_mp_fifty}}%), and with sensor noise "
     "of 0.5× each input's spread it misses {{noise_pi_ft_half_miss}}% of mines against "
     "{{noise_svm_half_miss}}% (fewer in {{noiselosses_half_mine_missed}} of 25 folds, "
     "p {{noisep_half_mine_missed}}). It also comes with an *inspect manually* flag and "
     "exports to a {{edge_kb_int8}} KB model."),
    ("What exactly is “physics-informed” in your model?",
     "Two things. (1) **Features:** the field of a magnetic dipole falls as 1/r³, so the model "
     "computes an effective distance r = H + d0 (d0 fitted on training data) and adds log V, "
     "V·r³, V/r, a soil-corrected anomaly and a saturation flag. (2) **Loss:** we move a "
     "reading to another height in theory using the 1/r³ law, and penalise the model if its "
     "prediction changes (a KL-divergence consistency loss)."),
    ("Did the physics actually help?",
     "Only a little, and not significantly: +{{physgain_pi_ft_vs_ft}} points for the "
     "FT-Transformer (p {{pt_pi_ft_vs_ft_accuracy}}) and +{{physgain_pi_mlp_vs_mlp}} for the "
     "MLP (p {{pt_pi_mlp_vs_mlp_accuracy}}). The reason: the fitted offset d0 (median "
     "{{d0_median}}) is larger than the whole height range, so over 0–20 cm the 1/r³ curve is "
     "almost a straight line, which the network can learn from H anyway. We report this "
     "honestly."),
    ("Why an FT-Transformer and not just an MLP?",
     "The FT-Transformer turns every feature into a token and uses self-attention to learn "
     "how features interact (for example voltage and soil). It was more accurate than the "
     "MLP ({{acc_ft}} against {{acc_mlp}}), although that gap is not significant "
     "(p {{pt_ft_vs_mlp_accuracy}})."),
    ("What is nested cross-validation and why did you use it?",
     "An outer loop (stratified 5-fold, repeated with 5 seeds = 25 test folds) measures "
     "performance; an inner loop inside each training part tunes hyperparameters with "
     "Optuna. The test fold never influences any choice, so the result is not optimistic. "
     "With only {{rows}} readings, a single split would be too noisy."),
    ("Why is your accuracy lower than the 85.8% of Yilmaz et al. (2018)?",
     "The protocols differ. They used one random split of 113 test readings and tuned "
     "feature weights with a fitness computed on test observations. We average 25 strictly "
     "held-out folds; our single folds range from {{accmin_pi_ft}}% to {{accmax_pi_ft}}%, so "
     "one lucky split can move the number a lot. We do not claim to beat or lose to their "
     "figure."),
    ("How does the “Uncertain – inspect manually” flag work?",
     "We compute the entropy of the five predicted probabilities: low entropy means one class "
     "dominates, high entropy means the model is torn. If the entropy is above the 80th "
     "percentile measured on validation data ({{final_threshold}} for the deployed model), "
     "the reading is flagged. It refers {{unc_pi_ft_sm_flagged_share}}% of readings; accuracy "
     "is {{unc_pi_ft_sm_accuracy_confident}}% on the rest and {{unc_pi_ft_sm_accuracy_flagged}}% "
     "on the flagged ones."),
    ("What is MC dropout, and why does the app use only one pass?",
     "MC dropout keeps dropout on at test time and averages many (here 50) random passes, "
     "which approximates Bayesian uncertainty. In our experiments one normal pass ranked "
     "readings just as well (area under the risk–coverage curve {{unc_pi_ft_sm_aurc}} against "
     "{{unc_pi_ft_mc_aurc}}), so the deployed model uses one pass: 50 times cheaper."),
    ("Why does your model raise more false alarms?",
     "On purpose. The loss has a safety penalty (weight λ = 2, fixed in advance) for calling a "
     "real mine *no mine*. A missed mine can kill; a false alarm costs a manual check. PI-FT "
     "has {{fa_pi_ft}}% false alarms against {{fa_svm}}% for the SVM. Our sweep of λ shows "
     "the trade-off: λ = 0 gives {{sw_pi_ft_zero_miss}}% missed mines, λ = 8 gives "
     "{{sw_pi_ft_eight_miss}}%, with more false alarms."),
    ("What happens with a soil type the model has never seen?",
     "It fails, like every model we tried: leave-one-soil-out accuracy is "
     "{{loso_min}}–{{loso_max}}%. The same mine gives a different voltage in each soil, so a "
     "new soil needs new calibration readings. This is our main open problem."),
    ("How do you know there is no data leakage?",
     "Three checks: the data audit found no duplicate rows; all scaling, the physics offset "
     "d0 and the soil background are fitted on training rows only; and with shuffled "
     "training labels the models score {{perm_min}}–{{perm_max}}%, which is chance level for "
     "five classes."),
    ("Which statistical tests did you use and why?",
     "Scores from repeated cross-validation are not independent (training sets overlap), so "
     "a plain t-test is too optimistic. We use the corrected repeated k-fold t-test "
     "(Nadeau–Bengio), plus the Wilcoxon signed-rank and McNemar tests, with Holm correction "
     "for multiple comparisons. We call a result significant only if the corrected t-test "
     "gives p < 0.05."),
    ("How is “Why this prediction?” in the app computed?",
     "Exact Shapley values. With three inputs there are only 2³ = 8 combinations of “real "
     "value” or “typical value” for voltage, height and soil. The app runs all of them "
     "through the ONNX model in one batch (a few milliseconds) and averages each input's "
     "effect over every order of adding the inputs. The three bars add up exactly to this "
     "reading's probability minus the probability for a typical reading. Across all test "
     "readings voltage carries {{shapv_pi_ft}}% of the explanation."),
    ("What is ONNX and INT8, and why use them?",
     "ONNX is a standard file format for neural networks; ONNX Runtime runs it without "
     "PyTorch, which keeps the app small. INT8 quantisation stores weights as 8-bit integers: "
     "the model shrinks from {{edge_kb_fp32}} KB to {{edge_kb_int8}} KB and agrees with the "
     "full model on {{parity_int8_agree}}% of test readings. One reading takes about "
     "{{lat_onnx_int8}} µs on one laptop CPU thread."),
    ("Is the minefield simulation real data?",
     "No, and the app says so. Readings are generated from the inverse-cube law fitted to "
     "the real data for each mine type and soil (R² = {{sim_r2}}), plus noise. It shows how "
     "the model would be used in the field; the accuracy numbers come only from the nested "
     "cross-validation on real readings."),
]


def build() -> str:
    lines = ["# MineSense: viva notes",
             "",
             T("Short answers to the 15 most likely questions. Every number comes from the "
               "project's results files (nested cross-validation, 25 test folds, {{rows}} "
               "readings).", "viva"),
             "",
             f"Live app: {K.LIVE_URL} · Code: {K.REPO_URL}",
             ""]
    for i, (q, a) in enumerate(QA, 1):
        lines += [f"## {i}. {q}", "", T(a, f"viva Q{i}"), ""]
    lines += ["## Key numbers to remember", "",
              "| | PI-FT (ours) | SVM |", "|---|---|---|",
              T("| Accuracy (5 classes) | {{accpct_pi_ft}}% | {{accpct_svm}}% |", "viva"),
              T("| Detection (mine vs none) | {{det_pi_ft}}% | {{det_svm}}% |", "viva"),
              T("| Mines missed | {{miss_pi_ft}}% | {{miss_svm}}% |", "viva"),
              T("| False alarms | {{fa_pi_ft}}% | {{fa_svm}}% |", "viva"),
              T("| Accuracy on most confident 50% | {{sel_pi_ft_mc_fifty}}% | "
                "{{sel_svm_mp_fifty}}% |", "viva"),
              T("| Mines missed, noise 0.5× | {{noise_pi_ft_half_miss}}% | "
                "{{noise_svm_half_miss}}% |", "viva"),
              ""]
    return "\n".join(lines)


def main():
    text = build()
    problems = K.check_templates()
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    (K.OUT / "viva_notes.md").write_text(text)
    print("wrote viva_notes.md")


if __name__ == "__main__":
    main()
