"""Page functions of the MineSense app (imported by streamlit_app.py and the tests)."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts  # noqa: E402
import minefield as mf  # noqa: E402
import results_data as rd  # noqa: E402
from inference import INPUTS, MODEL_FILES, entropy, explain, flagged, meta, predict, session  # noqa: E402

M = meta()
CLASSES, SOILS = M["class_names"], M["soil_names"]
H_LEVELS = M["simulator"]["h_levels"]
NO_MINE = M["no_mine"]
REPO = "https://github.com/aastha2214/minesense"
REPORT = f"{REPO}/blob/main/report/main.pdf"
PAGES: dict = {}   # filled by streamlit_app.py so the Home page can link to the other pages

# Example readings: (voltage, height level 0-11, soil index, one-line caption).
# Voltages are the inverse-cube fit to the real data for that mine type, soil and
# height (meta.json "simulator"); tests/test_app.py checks each verdict below.
EXAMPLES = {
    "Clear anti-tank": (0.672, 6, 3, "A typical anti-tank mine in humid sandy soil: "
                        "a strong signal, confidently a mine."),
    "Clear no mine": (0.315, 4, 3, "Typical empty ground in humid sandy soil: "
                      "confidently no mine."),
    "Uncertain case": (0.340, 11, 1, "An anti-tank mine with the sensor at full height in "
                       "dry humus: the signal is weak, so the model asks for a manual check."),
    "Noisy case": (0.364, 4, 3, "The same empty ground as 'Clear no mine', plus twice the "
                   "usual sensor noise: it now looks like a mine and is flagged."),
    "Look-alike mines": (0.370, 3, 0, "A typical M14 anti-personnel mine in dry sandy soil: "
                         "raised as a mine, but mistaken for the other anti-personnel type."),
}


def warm_up() -> None:
    """Load both models, the results tables and one prediction (all cached)."""
    for variant in MODEL_FILES:
        session(variant)
    predict(0.3, 0.5, 0)
    rd.key_numbers()


# ----------------------------------------------------------------------------- Home
def home() -> None:
    k = rd.key_numbers()
    st.title("🧭 MineSense")
    st.markdown("##### Deep learning that tells a mine from empty ground using a passive "
                "magnetic detector, and says when a human should double-check.")
    a, b, c, d = st.columns(4)
    off = dict(border=True, delta_color="off", delta_arrow="off")
    a.metric("Accuracy, 5 classes", k["pi_acc"], f"SVM baseline: {k['svm_acc']}", **off,
             help=f"Mean over 25 nested-CV test folds; the gap to the SVM is not significant "
                  f"(p {k['acc_p']}).")
    b.metric("Accuracy on confident half", k["sel_pi"], f"SVM baseline: {k['sel_svm']}", **off,
             help="When the 50% least certain readings go to manual inspection.")
    c.metric("Mines missed under noise", k["noise_pi_miss"], f"SVM baseline: {k['noise_svm_miss']}",
             **off, help="With added noise of 0.5× each input's spread.")
    d.metric("Edge model (INT8)", f"{k['int8_kb']} KB", f"{k['int8_us']} µs per reading", **off,
             help="Timed on one CPU thread of a laptop, not an embedded board.")
    st.write("")
    cards = [("single", "📟 Single reading", "Enter one detector reading and see the verdict, "
              "the confidence and why."),
             ("minefield", "🗺️ Minefield", "Watch the detector sweep a simulated field "
              "with hidden mines."),
             ("results", "📊 Results", "Why the physics-informed model is preferred, "
              "with the evidence."),
             ("about", "ℹ️ About", "Dataset, method, the comparison with the original study, "
              "and limitations.")]
    for col, (key, title, text) in zip(st.columns(4), cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
            if st.button("Open", key=f"go_{key}", width="stretch") and key in PAGES:
                st.switch_page(PAGES[key])


# ----------------------------------------------------------------- Single reading
def use_example(name: str) -> None:
    v, h_level, soil, _ = EXAMPLES[name]
    st.session_state.update(v=v, h=H_LEVELS[h_level], soil=soil, example=name)


def why_sentence(phi: np.ndarray, cls: str) -> str:
    order = np.argsort(-np.abs(phi))
    top, rest = order[0], order[1:]
    verb = "raised" if phi[top] >= 0 else "lowered"
    others = " and ".join(f"{INPUTS[i].lower()} {100 * phi[i]:+.0f}" for i in rest)
    return (f"**{INPUTS[top]}** mattered most: compared with a typical reading it {verb} the "
            f"chance of *{cls}* by {abs(100 * phi[top]):.0f} points ({others} points).")


def single_reading() -> None:
    st.title("Classify one detector reading")
    st.caption(f"Model: {M['model']}, running in ONNX Runtime. Inputs are on the dataset's "
               "normalised scale (voltage up to 1, height in 12 levels from 0 to 1).")
    kn = rd.key_numbers()

    st.markdown("**Try an example**")
    for col, (name, (*_, caption)) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        col.button(name, on_click=use_example, args=(name,), width="stretch",
                   type="primary" if st.session_state.get("example") == name else "secondary")
        col.caption(caption)

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        v = st.slider("Voltage V (normalised)", 0.0, 1.0, 0.35, 0.001, key="v")
        h = st.select_slider("Sensor height H (normalised)", options=H_LEVELS, value=H_LEVELS[3],
                             format_func=lambda x: f"{x:.3f}", key="h")
        soil = st.selectbox("Soil type", range(len(SOILS)), format_func=lambda i: SOILS[i],
                            key="soil")
        with st.expander("Advanced"):
            variant = st.radio("Model file", list(MODEL_FILES), horizontal=True, key="variant1",
                               help=f"INT8 is the quantised model for small devices "
                                    f"({kn['int8_kb']} KB instead of {kn['fp32_kb']} KB); it agrees "
                                    f"with FP32 on {kn['int8_agree']} of random test readings.")
    p = predict(v, h, soil, variant)[0]
    k = int(p.argmax())     # predicted class
    uncertain = bool(flagged(p[None])[0])
    with right:
        if k == NO_MINE:
            st.success(f"**{CLASSES[k]}** ({p[k]:.0%})", icon="✅")
        else:
            st.error(f"**Mine: {CLASSES[k]}** ({p[k]:.0%})", icon="🚩")
        if uncertain:
            st.badge("Uncertain - inspect manually", icon=":material/warning:", color="orange")
        else:
            st.badge("Confident", icon=":material/check_circle:", color="green")
        df = pd.DataFrame({"class": CLASSES, "probability": p})
        st.altair_chart(charts.probability_bars(df, CLASSES[k]), width="stretch")
        st.caption("Notice how much of the probability sits on the top class: "
                   "the more it is spread out, the less sure the model is.")
        with st.expander("Details"):
            st.markdown(
                f"- Predictive entropy: **{entropy(p[None])[0]:.3f}** (0 = completely sure, "
                f"{np.log(5):.2f} = all five classes equally likely)\n"
                f"- Flag threshold: **{M['flag_entropy_threshold']:.3f}**, the "
                f"{M['flag_quantile']:.0%} quantile of entropy on validation data, so about "
                f"{1 - M['flag_quantile']:.0%} of readings are flagged\n"
                f"- Model file: {variant}")

    st.subheader("Why this prediction?")
    phi, base = explain(float(v), float(h), int(soil), k, variant)
    why = pd.DataFrame({"feature": INPUTS, "push": phi})
    st.altair_chart(charts.why_bars(why), width="stretch")
    st.markdown(why_sentence(phi, CLASSES[k]))
    st.caption(f"Each bar is the input's exact Shapley value: its average effect on P({CLASSES[k]}) "
               f"when the real value replaces a typical one, over every order of adding the "
               f"inputs. Typical readings: the noise-free fit for all 5 classes × 6 soils × 12 "
               f"heights (P = {base:.0%}). The bars add up to {p[k]:.0%} − {base:.0%}.")


# ----------------------------------------------------------------------- Minefield
def field_frame(fld: mf.Field, reveal: bool, detector: tuple | None = None) -> pd.DataFrame:
    rows, cols = fld.truth.shape
    rr, cc = np.mgrid[0:rows, 0:cols]
    p = fld.probs.reshape(-1, 5)
    scanned = fld.scanned.ravel()
    risk = np.where(scanned, 1 - np.nan_to_num(p[:, NO_MINE]), np.nan)
    flag = np.zeros(len(p), bool)
    flag[scanned] = flagged(p[scanned])
    pred = np.where(scanned, np.nan_to_num(p).argmax(1), -1)
    truth = fld.truth.ravel()
    det = detector or (-1, -1)          # the detector's current cell, if sweeping
    return pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(), "risk": risk, "scanned": scanned, "flag": flag,
        "soil": [SOILS[s] for s in fld.soil.ravel()],
        "prediction": [CLASSES[k] if k >= 0 else "not scanned" for k in pred],
        "truth": [CLASSES[t] if reveal else "hidden" for t in truth],
        "mine": (truth != NO_MINE) & reveal,
        "detector": (rr.ravel() == det[0]) & (cc.ravel() == det[1])})


def show_score(fld: mf.Field, slot) -> None:
    s = mf.score(fld, flagged)
    with slot.container():
        a, b, c, d = st.columns(4)
        a.metric("Mines found", f"{s['found']} / {s['mines']}")
        b.metric("Mines missed", s["missed"],
                 help="Real mines classified as 'no mine'. Of these, the number flagged "
                      "for manual inspection is shown below.")
        c.metric("False alarms", s["false_alarms"])
        d.metric("Uncertain cells", s["flagged"])
        st.caption(f"{s['scanned']} cells scanned. Missed mines that were flagged for "
                   f"inspection anyway: {s['missed_but_flagged']}. Mine type correct for "
                   f"{s['type_correct']} of {s['mines']} mines.")


def minefield() -> None:
    st.title("Minefield sweep simulation")
    st.caption("Hidden mines in mixed soil; the detector sweeps cell by cell and the map shows "
               "the model's mine probability live. Readings are synthetic, generated from the "
               "inverse-cube height law fitted to the dataset, so this is a demonstration, not "
               "an accuracy test.")
    with st.expander("Field and detector settings"):
        c1, c2 = st.columns(2)
        rows = c1.slider("Rows", 6, 20, 12, key="rows")
        cols = c1.slider("Columns", 6, 24, 16, key="cols")
        density = c1.slider("Mine density", 0.05, 0.4, 0.15, 0.01)
        seed = c1.number_input("Random seed", 0, 10_000, 7)
        h = c2.select_slider("Sweep height (normalised)", options=H_LEVELS, value=H_LEVELS[5],
                             format_func=lambda x: f"{x:.2f}")
        noise = c2.slider("Sensor noise (× fitted noise)", 0.0, 5.0, 2.0, 0.25)
        variant = c2.radio("Model file", list(MODEL_FILES), key="variant2", horizontal=True)
        speed = c2.slider("Sweep speed", 1, 10, 5, key="speed")
    config = (rows, cols, density, seed, h, noise, variant)
    if st.session_state.get("config") != config:
        st.session_state.config = config
        st.session_state.field = mf.make_field(rows, cols, density, h, noise, int(seed))
        st.session_state.shown = 0
    fld: mf.Field = st.session_state.field
    n_cells = rows * cols

    b1, b2, b3, b4 = st.columns(4)
    run = b1.button("▶ Sweep", type="primary", width="stretch",
                    disabled=st.session_state.shown >= n_cells)
    replay = b2.button("↺ Replay", width="stretch",
                       disabled=st.session_state.shown < n_cells)
    if b3.button("New field", width="stretch"):
        st.session_state.new_fields = st.session_state.get("new_fields", 0) + 1
        st.session_state.field = fld = mf.make_field(rows, cols, density, h, noise,
                                                     int(seed) + st.session_state.new_fields)
        st.session_state.shown = 0
    reveal = b4.toggle("Reveal mines", value=False)

    score_slot = st.empty()
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.markdown("**Live risk map**")
        map_slot = st.empty()
        st.caption(f"Notice: {charts.palette()['strong']} cells are likely mines; **?** marks "
                   "readings flagged *uncertain - inspect manually*; red circles show the true "
                   "mines when revealed.")
    with right:
        st.markdown("**Soil map** (known to the operator)")
        st.altair_chart(charts.soil_map(field_frame(fld, False), rows, SOILS),
                        width="stretch")
        st.caption("Notice: the same mine gives a different voltage in each soil, "
                   "so the model is told the soil at every cell.")

    def draw(n: int, detector=None) -> None:
        view = mf.upto(fld, n)
        map_slot.altair_chart(charts.field_map(field_frame(view, reveal, detector), rows),
                              width="stretch")
        if n:
            show_score(view, score_slot)

    if run or replay:
        path = mf.sweep_path(rows, cols)
        if not fld.scanned.all():            # same readings as before: one batch per row
            for r in range(rows):
                mf.scan(fld, path[r * cols:(r + 1) * cols], M["simulator"],
                        lambda v, hh, s: predict(v, hh, s, variant))
        start = 0 if replay else st.session_state.shown
        step = speed                          # cells added per frame
        for n in range(start + step, n_cells + step, step):
            n = min(n, n_cells)
            draw(n, path[n - 1] if n < n_cells else None)
            time.sleep(0.03)
        st.session_state.shown = n_cells
        st.rerun()                            # refresh the Sweep / Replay buttons
    draw(st.session_state.shown)

    with st.container(border=True):
        st.markdown("**Why are there more false alarms than missed mines?** On purpose. "
                    "A missed mine can cost a life; a false alarm only costs a manual check."
                    " The model was trained with an extra penalty for calling "
                    "a real mine 'no mine', so when a reading is ambiguous it leans towards "
                    "'mine'.")


# ------------------------------------------------------------------------- Results
def takeaways(k: dict) -> None:
    with st.container(border=True):
        st.markdown("#### Key takeaways")
        st.markdown(
            f"- **Raw accuracy is a statistical tie.** The SVM baseline reaches {k['svm_acc']} and "
            f"the physics-informed FT-Transformer (PI-FT) {k['pi_acc']}; the {k['acc_gap']}-point "
            f"gap is not significant (p {k['acc_p']}).\n"
            f"- **PI-FT misses fewer mines when the sensor is noisy.** With noise of 0.5× each "
            f"input's spread it misses {k['noise_pi_miss']} of mines, the SVM {k['noise_svm_miss']}: "
            f"fewer misses in {k['noise_fewer']} of 25 test folds (p {k['noise_p']}).\n"
            f"- **PI-FT is clearly more accurate on the readings it is sure about.** If the 50% least "
            f"certain readings go to manual inspection, PI-FT is right on {k['sel_pi']} of the "
            f"rest and the SVM on {k['sel_svm']} ({k['sel_wins']} wins, {k['sel_losses']} losses "
            f"over 25 folds; Wilcoxon p {k['sel_p_wilcoxon']}, stricter corrected test "
            f"p {k['sel_p']}).\n"
            f"- **The price is more false alarms:** {k['pi_fa']} vs {k['svm_fa']} for the SVM "
            f"(without noise PI-FT misses {k['pi_miss']} of mines, the SVM {k['svm_miss']}). For "
            "mine clearance a false alarm is the cheap mistake.\n"
            f"- **That is why PI-FT is deployed**, with its *uncertain - inspect manually* flag: "
            f"it sends {k['flag_share']} of readings to a human and is right on "
            f"{k['flag_acc_conf']} of the rest.")


def results() -> None:
    st.title("Cross-validated results")
    k = rd.key_numbers()
    takeaways(k)
    st.caption("Nested cross-validation: stratified 5-fold × 5 seeds, hyperparameters tuned "
               "with Optuna inside every training fold. Values are means over the 25 test folds.")
    t = rd.table("stage3_summary.csv").sort_values("accuracy", ascending=False)
    show = pd.DataFrame({
        "Model": t["model"],
        "Accuracy": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t["accuracy"], t["accuracy_std"])],
        "Macro F1": t["macro_f1"].map("{:.3f}".format),
        "Detection (mine vs none)": t["detection"].map("{:.3f}".format),
        "Mines missed": t["mine_missed"].map("{:.1%}".format),
        "False alarms": t["false_alarm"].map("{:.1%}".format)})
    st.dataframe(show, hide_index=True, width="stretch")

    st.subheader("Robustness to sensor noise")
    nz = rd.table("noise_robustness.csv")
    nz["group"] = nz["model"].map({rd.PI_FT: "PI-FT (physics-informed)", rd.SVM: "SVM"}).fillna(
        "Other models")
    a, b = st.columns(2)
    for col, metric, title in ((a, "accuracy_mean", "Accuracy"),
                               (b, "mine_missed_mean", "Mines missed")):
        col.altair_chart(charts.noise_lines(nz.assign(value=nz[metric]), metric, title),
                         width="stretch")
    st.caption("Notice: as noise grows every model loses accuracy at a similar pace, but the blue "
               "PI-FT line stays below the orange SVM line for missed mines at every noise level.")

    st.subheader("Accuracy when uncertain readings are referred")
    st.altair_chart(charts.coverage_lines(rd.coverage_curves()), width="stretch")
    st.caption("Notice: moving left (sending more uncertain readings to a human), PI-FT's accuracy "
               "climbs faster than the SVM's; the dashed line marks 50%. Curves pool all 25 test "
               "folds; the takeaway above uses the per-fold mean.")

    st.subheader("Accuracy on a soil never seen in training")
    by = rd.table("loso_accuracy_by_soil.csv").rename(columns={"Unnamed: 0": "model"})
    st.altair_chart(charts.loso_heatmap(by.melt("model", var_name="soil", value_name="accuracy")),
                    width="stretch")
    st.caption(f"Notice: on an unseen soil every model drops to {k['loso_min']}-{k['loso_max']} "
               "on average, so a new soil type needs new calibration readings.")


# --------------------------------------------------------------------------- About
def about() -> None:
    k = rd.key_numbers()
    st.title("About MineSense")
    st.markdown(f"[GitHub repository]({REPO}) · [Project report (PDF)]({REPORT})")

    st.subheader("Dataset")
    st.markdown(
        f"UCI *Land Mines* (Yilmaz, Kahraman and Söyler, 2018): **{k['rows']} readings** from a "
        "passive fluxgate magnetic detector. Each reading has a voltage **V**, the sensor "
        f"height **H** (12 levels, 0-20 cm) and the soil type **S** ({len(SOILS)} types: dry or "
        f"humid × sandy, humus or limy). Five classes, {k['class_min']}-{k['class_max']} readings "
        "each: no mine, anti-tank, anti-personnel, booby-trapped anti-personnel and M14 "
        "anti-personnel. Licence CC BY 4.0.")

    st.subheader("Method in brief")
    st.markdown(
        "- **Model:** an FT-Transformer (a transformer for table data) with physics added: "
        "features from the 1/r³ decay of a magnetic anomaly with distance, and a loss that asks "
        "for the same answer when a reading is moved to another height with that law.\n"
        "- **Safety:** an extra training penalty for calling a real mine 'no mine', and an "
        "*uncertain - inspect manually* flag when the predicted probabilities are spread out.\n"
        "- **Fair testing:** nested cross-validation (5 folds × 5 seeds, tuning inside each "
        "training fold), significance tests, and four classical baselines (k-NN, SVM, random "
        "forest, XGBoost).\n"
        f"- **Deployment:** exported to ONNX and quantised to INT8 ({k['params']} parameters, "
        f"{k['int8_kb']} KB); this app needs no PyTorch.")

    st.subheader("Honest comparison with Yilmaz et al. (2018)")
    st.markdown(
        "The original study reports **85.8%** classification accuracy with a meta-heuristic "
        "k-NN, from **one random split of 113 test readings**, with feature weights optimised "
        "by a fitness computed on \"test observations\" (p. 47877). Our PI-FT averages "
        f"**{k['pi_acc']}** over 25 strictly held-out test folds, and single folds range from {k['pi_acc_min']} to {k['pi_acc_max']}: one "
        "lucky split can move the number a lot. The two figures are therefore not directly "
        "comparable, and we do not claim to beat theirs.")
    bm = rd.table("benchmark_yilmaz2018.csv")
    bm = bm[(bm.source != "This work") | bm.model.isin([rd.PI_FT, rd.SVM])]
    st.dataframe(bm[["source", "model", "classification_accuracy", "detection_accuracy"]].rename(
        columns={"source": "Source", "model": "Model", "classification_accuracy": "Classification",
                 "detection_accuracy": "Detection (mine vs none)"}), hide_index=True, width="stretch")

    st.subheader("Limitations")
    st.markdown(
        f"- **Small dataset:** {k['rows']} readings, so results vary from fold to fold "
        "(see the ± values).\n"
        f"- **New soils:** on a soil type never seen in training, accuracy falls to "
        f"{k['loso_min']}-{k['loso_max']}.\n"
        "- **Similar mines are confused:** the anti-personnel types give similar signals.\n"
        "- **More false alarms than the SVM:** the price of missing fewer mines.\n"
        "- **The minefield is simulated:** its readings are generated from a fitted law, not "
        "measured.\n"
        "- **Speed was measured on a laptop**, not on an embedded detector.")
