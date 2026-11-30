# MineSense: viva notes

Short answers to the 15 most likely questions. Every number comes from the project's results files (nested cross-validation, 25 test folds, 338 readings).

Live app: https://minesense.streamlit.app · Code: https://github.com/aastha2214/minesense

## 1. The SVM is more accurate. Why did you choose the deep learning model?

The accuracy gap is small and not significant: SVM 71.9% against PI-FT 70.3% (corrected t-test p = 0.66). PI-FT wins where safety matters: on the 50% of readings it is most confident about it is right 90.5% of the time (SVM 84.4%), and with sensor noise of 0.5× each input's spread it misses 14.8% of mines against 19.3% (fewer in 24 of 25 folds, p = 0.0031). It also comes with an *inspect manually* flag and exports to a 101 KB model.

## 2. What exactly is “physics-informed” in your model?

Two things. (1) **Features:** the field of a magnetic dipole falls as 1/r³, so the model computes an effective distance r = H + d0 (d0 fitted on training data) and adds log V, V·r³, V/r, a soil-corrected anomaly and a saturation flag. (2) **Loss:** we move a reading to another height in theory using the 1/r³ law, and penalise the model if its prediction changes (a KL-divergence consistency loss).

## 3. Did the physics actually help?

Only a little, and not significantly: +1.1 points for the FT-Transformer (p = 0.66) and +2.8 for the MLP (p = 0.36). The reason: the fitted offset d0 (median 1.73) is larger than the whole height range, so over 0–20 cm the 1/r³ curve is almost a straight line, which the network can learn from H anyway. We report this honestly.

## 4. Why an FT-Transformer and not just an MLP?

The FT-Transformer turns every feature into a token and uses self-attention to learn how features interact (for example voltage and soil). It was more accurate than the MLP (0.692 against 0.648), although that gap is not significant (p = 0.068).

## 5. What is nested cross-validation and why did you use it?

An outer loop (stratified 5-fold, repeated with 5 seeds = 25 test folds) measures performance; an inner loop inside each training part tunes hyperparameters with Optuna. The test fold never influences any choice, so the result is not optimistic. With only 338 readings, a single split would be too noisy.

## 6. Why is your accuracy lower than the 85.8% of Yilmaz et al. (2018)?

The protocols differ. They used one random split of 113 test readings and tuned feature weights with a fitness computed on test observations. We average 25 strictly held-out folds; our single folds range from 58.8% to 83.8%, so one lucky split can move the number a lot. We do not claim to beat or lose to their figure.

## 7. How does the “Uncertain – inspect manually” flag work?

We compute the entropy of the five predicted probabilities: low entropy means one class dominates, high entropy means the model is torn. If the entropy is above the 80th percentile measured on validation data (0.798 for the deployed model), the reading is flagged. It refers 19.5% of readings; accuracy is 77.2% on the rest and 41.6% on the flagged ones.

## 8. What is MC dropout, and why does the app use only one pass?

MC dropout keeps dropout on at test time and averages many (here 50) random passes, which approximates Bayesian uncertainty. In our experiments one normal pass ranked readings just as well (area under the risk–coverage curve 0.114 against 0.115), so the deployed model uses one pass: 50 times cheaper.

## 9. Why does your model raise more false alarms?

On purpose. The loss has a safety penalty (weight λ = 2, fixed in advance) for calling a real mine *no mine*. A missed mine can kill; a false alarm costs a manual check. PI-FT has 20.9% false alarms against 11.3% for the SVM. Our sweep of λ shows the trade-off: λ = 0 gives 6.0% missed mines, λ = 8 gives 3.4%, with more false alarms.

## 10. What happens with a soil type the model has never seen?

It fails, like every model we tried: leave-one-soil-out accuracy is 34.8–42.8%. The same mine gives a different voltage in each soil, so a new soil needs new calibration readings. This is our main open problem.

## 11. How do you know there is no data leakage?

Three checks: the data audit found no duplicate rows; all scaling, the physics offset d0 and the soil background are fitted on training rows only; and with shuffled training labels the models score 19.4–22.3%, which is chance level for five classes.

## 12. Which statistical tests did you use and why?

Scores from repeated cross-validation are not independent (training sets overlap), so a plain t-test is too optimistic. We use the corrected repeated k-fold t-test (Nadeau–Bengio), plus the Wilcoxon signed-rank and McNemar tests, with Holm correction for multiple comparisons. We call a result significant only if the corrected t-test gives p < 0.05.

## 13. How is “Why this prediction?” in the app computed?

Exact Shapley values. With three inputs there are only 2³ = 8 combinations of “real value” or “typical value” for voltage, height and soil. The app runs all of them through the ONNX model in one batch (a few milliseconds) and averages each input's effect over every order of adding the inputs. The three bars add up exactly to this reading's probability minus the probability for a typical reading. Across all test readings voltage carries 54% of the explanation.

## 14. What is ONNX and INT8, and why use them?

ONNX is a standard file format for neural networks; ONNX Runtime runs it without PyTorch, which keeps the app small. INT8 quantisation stores weights as 8-bit integers: the model shrinks from 283 KB to 101 KB and agrees with the full model on 99.85% of test readings. One reading takes about 76 µs on one laptop CPU thread.

## 15. Is the minefield simulation real data?

No, and the app says so. Readings are generated from the inverse-cube law fitted to the real data for each mine type and soil (R² = 0.964), plus noise. It shows how the model would be used in the field; the accuracy numbers come only from the nested cross-validation on real readings.

## Key numbers to remember

| | PI-FT (ours) | SVM |
|---|---|---|
| Accuracy (5 classes) | 70.3% | 71.9% |
| Detection (mine vs none) | 92.4% | 93.1% |
| Mines missed | 4.0% | 5.8% |
| False alarms | 20.9% | 11.3% |
| Accuracy on most confident 50% | 90.5% | 84.4% |
| Mines missed, noise 0.5× | 14.8% | 19.3% |
