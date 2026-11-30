"""Tests for the Streamlit app and the minefield engine (need app/assets)."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
pytestmark = pytest.mark.skipif(not (APP / "assets" / "meta.json").exists(),
                                reason="run `python -m minesense.export` first")
sys.path.insert(0, str(APP))


# ----------------------------------------------------------------- model and engine
def test_onnx_predictions_are_probabilities():
    from minesense_inference import predict

    p = predict(np.linspace(0, 1, 50), np.full(50, 0.5), np.arange(50) % 6)
    assert p.shape == (50, 5)
    assert np.allclose(p.sum(1), 1, atol=1e-5) and (p >= 0).all()


def test_int8_model_mostly_agrees_with_fp32():
    from minesense_inference import predict

    rng = np.random.default_rng(1)
    v, h, s = rng.uniform(0, 1, 500), rng.uniform(0, 1, 500), rng.integers(0, 6, 500)
    a = predict(v, h, s, "FP32").argmax(1)
    b = predict(v, h, s, "INT8 (quantised)").argmax(1)
    assert (a == b).mean() > 0.95


def test_minefield_sweep_scores_add_up():
    import minesense_minefield as mf
    from minesense_inference import flagged, meta, predict

    m = meta()
    fld = mf.make_field(8, 9, 0.2, m["simulator"]["h_levels"][2], 1.0, seed=3)
    mf.scan(fld, mf.sweep_path(8, 9), m["simulator"], lambda v, h, s: predict(v, h, s))
    s = mf.score(fld, flagged)
    assert s["scanned"] == 72
    assert s["found"] + s["missed"] == s["mines"] == int((fld.truth > 0).sum())
    assert s["missed_but_flagged"] <= s["missed"]


def test_upto_shows_first_cells_of_the_sweep():
    import minesense_minefield as mf
    from minesense_inference import meta, predict

    m = meta()
    fld = mf.make_field(5, 6, 0.2, 0.5, 1.0, seed=4)
    mf.scan(fld, mf.sweep_path(5, 6), m["simulator"], lambda v, h, s: predict(v, h, s))
    for n in (0, 1, 7, 30):
        view = mf.upto(fld, n)
        assert view.scanned.sum() == n
        assert np.isnan(view.probs[~view.scanned]).all()
        assert np.array_equal(view.probs[view.scanned], fld.probs[view.scanned])
    assert mf.upto(fld, 7).scanned[1, 5]          # row 1 runs right to left
    assert fld.scanned.all()                      # the original is untouched


# ----------------------------------------------------------- "Why this prediction?"
@pytest.mark.parametrize("variant", ["FP32", "INT8 (quantised)"])
def test_explanation_adds_up_to_the_prediction(variant):
    from minesense_inference import explain, predict

    for v, h, soil in ((0.672, 0.545, 3), (0.315, 0.364, 3), (0.9, 0.0, 5), (0.25, 1.0, 1)):
        p = predict(v, h, soil, variant)[0]
        k = int(p.argmax())
        phi, base = explain(v, h, soil, k, variant)
        assert phi.shape == (3,)
        assert abs(phi.sum() + base - p[k]) < 1e-5     # Shapley efficiency


def test_explanation_is_fast_and_needs_no_pytorch():
    code = ("import sys, time; sys.path.insert(0, %r)\n"
            "from minesense_inference import explain, predict\n"
            "predict(0.3, 0.5, 0)\n"
            "t = time.perf_counter(); explain(0.41, 0.27, 2, 1)\n"
            "print(time.perf_counter() - t); assert 'torch' not in sys.modules" % str(APP))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.split()[-1]) < 0.5      # about 0.05 s on a laptop


def test_why_sentence_names_the_biggest_input():
    import minesense_pages as pages

    text = pages.why_sentence(np.array([0.02, -0.30, 0.05]), "Anti-tank")
    assert text.startswith("**Height** mattered most") and "lowered" in text


# ------------------------------------------------------------------------- examples
def test_examples_give_the_described_verdicts():
    import minesense_pages as pages
    from minesense_inference import flagged, predict

    def verdict(name):
        v, level, soil, _ = pages.EXAMPLES[name]
        p = predict(v, pages.H_LEVELS[level], soil)[0]
        return int(p.argmax()), bool(flagged(p[None])[0])

    assert verdict("Clear anti-tank") == (1, False)
    assert verdict("Clear no mine") == (0, False)
    assert verdict("Uncertain case")[1]
    cls, flag = verdict("Noisy case")
    assert cls != 0 and flag
    assert verdict("Look-alike mines") == (2, False)   # an M14 read as anti-personnel


def test_example_settings_match_the_simulator():
    """Each example voltage is the fitted noise-free reading (or, for the noisy
    case, that reading plus 2x the fitted noise) to 3 decimals."""
    import minesense_pages as pages
    from minesense_inference import meta

    sim = meta()["simulator"]
    fit = {(s["class"], s["soil"]): s for s in sim["series"]}
    truth = {"Clear anti-tank": 1, "Clear no mine": 0, "Uncertain case": 1,
             "Noisy case": 0, "Look-alike mines": 4}
    for name, cls in truth.items():
        v, level, soil, _ = pages.EXAMPLES[name]
        s = fit[(cls, soil)]
        mean = s["a"] + s["b"] * (pages.H_LEVELS[level] + sim["d0"]) ** -3
        expected = mean + 2 * s["sd"] if name == "Noisy case" else mean
        assert abs(v - expected) < 0.001, name


# ------------------------------------------------------------- results and numbers
def test_key_numbers_match_the_readme():
    """Every number the app shows is also in the README, which check_docs ties to results/."""
    import minesense_results as rd

    k = rd.key_numbers()
    readme = (ROOT / "README.md").read_text()
    assert f"reaches {float(k['svm_acc'][:-1]) / 100:.3f}" in readme
    for key in ("pi_acc_min", "pi_acc_max", "pi_det", "noise_pi_miss",
                "noise_svm_miss", "sel_pi", "sel_svm", "flag_share", "flag_acc_conf",
                "flag_acc_flagged", "flag_miss"):
        assert k[key] in readme, key
    assert f"accuracy is {k['pi_acc']} on average" in readme
    assert f"*p* {k['acc_p']}" in readme and f"*p* {k['noise_p']}" in readme
    assert f"*p* {k['sel_p']}" in readme and f"*p* {k['sel_p_wilcoxon']}" in readme
    assert f"{k['sel_wins']} wins and {k['sel_losses']} losses" in readme
    assert f"fewer misses in {k['noise_fewer']} of 25 folds" in readme
    assert f"{k['acc_gap']}-point gap" in readme
    assert f"{k['loso_min'][:-1]}-{k['loso_max']}" in readme
    assert f"{k['int8_kb']} KB" in readme and f"{k['int8_us']} µs" in readme
    assert k["params"] in readme and str(k["rows"]) in readme
    assert f"{k['svm_miss']} | {k['svm_fa']}" in readme
    assert f"{k['pi_miss']} | {k['pi_fa']}" in readme


def test_coverage_curves_end_at_overall_accuracy():
    import minesense_results as rd

    c = rd.coverage_curves()
    full = c[c.coverage == 1].set_index("model")["accuracy"]
    assert set(full.index) == {"PI-FT (physics-informed)", "SVM"}
    assert (c.accuracy.between(0, 1)).all()


def test_noise_chart_plots_the_robustness_results():
    import minesense_charts as charts
    import pandas as pd
    import minesense_results as rd

    raw = pd.read_csv(ROOT / "results" / "tables" / "noise_robustness.csv")
    for metric in ("accuracy_mean", "mine_missed_mean"):
        df = rd.noise_frame(metric)
        assert np.array_equal(df["value"].to_numpy(), raw[metric].to_numpy())
        assert np.array_equal(df["sigma"].to_numpy(), raw["sigma"].to_numpy())
    acc = rd.noise_frame("accuracy_mean").set_index(["model", "sigma"])["value"]
    assert acc[(rd.SVM, 1.0)] == pytest.approx(0.3367)
    assert acc[(rd.PI_FT, 1.0)] == pytest.approx(0.3225)
    assert acc.min() >= 0.3                     # nothing is cut off by the 30% axis start
    spec = charts.noise_lines(rd.noise_frame("accuracy_mean"), "Accuracy", 0.3).to_dict()
    assert spec["encoding"]["y"]["scale"]["domainMin"] == 0.3


def test_why_chart_has_one_bar_per_input():
    import minesense_charts as charts
    import pandas as pd
    from minesense_inference import INPUTS

    df = pd.DataFrame({"feature": INPUTS, "push": [0.4, -0.1, 0.05]})
    spec = charts.why_bars(df).to_dict()
    bars = spec["layer"][0]
    assert bars["encoding"]["y"]["field"] == "feature"
    assert bars["encoding"]["y"]["sort"] == ["Voltage", "Height", "Soil"]
    assert "height" not in (bars["mark"] if isinstance(bars["mark"], dict) else {})
    assert spec["height"] == {"step": 36}       # one fixed row per input
    rows = next(v for v in spec["datasets"].values() if len(v) == 3)
    assert [r["feature"] for r in rows] == INPUTS


def test_dark_palette_has_no_white():
    import minesense_charts as charts

    dark = charts.palette(dark=True)
    assert "#ffffff" not in str(dark).lower()
    assert charts.palette(dark=False)["bg"] == "#ffffff"


# --------------------------------------------------------------------------- pages
def page(name: str):
    from streamlit.testing.v1 import AppTest

    script = f"import sys\nsys.path.insert(0, {str(APP)!r})\nimport minesense_pages\nminesense_pages.{name}()\n"
    return AppTest.from_string(script, default_timeout=120)


def texts(at) -> str:
    return "\n".join(str(e.value) for e in (*at.markdown, *at.caption, *at.metric))


def test_entry_point_shows_home_page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) == 4
    assert [b.label for b in at.button] == ["Open"] * 4
    at.button[0].click().run()                # opens the Single reading page
    assert not at.exception


def test_entry_point_survives_name_clashes_and_any_working_directory(tmp_path, monkeypatch):
    """Streamlit Cloud crashed when another module called `views` was already
    loaded. The app modules now have unique names; simulate that server here."""
    import types

    from streamlit.testing.v1 import AppTest

    for name in ("views", "charts", "inference", "minefield", "results_data"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.chdir(tmp_path)                   # not the repo root, not app/
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) == 4


def test_single_reading_page():
    at = page("single_reading").run()
    assert not at.exception
    for v in (0.2, 0.35, 0.9):
        at.slider(key="v").set_value(v).run()
        assert not at.exception
        assert at.error or at.success              # a verdict is shown
        t = texts(at)
        assert ("Confident" in t) != ("Uncertain - inspect manually" in t)
        assert "mattered most" in t                # "Why this prediction?"
    assert [e.label for e in at.expander] == ["Advanced", "Details"]


def test_example_buttons_fill_the_inputs():
    import minesense_pages as pages

    at = page("single_reading").run()
    for name, (v, level, soil, _) in pages.EXAMPLES.items():
        next(b for b in at.button if b.label == name).click().run()
        assert not at.exception
        assert at.slider(key="v").value == pytest.approx(v)
        assert at.select_slider(key="h").value == pytest.approx(pages.H_LEVELS[level])
        assert at.selectbox(key="soil").value == soil
    assert "Uncertain - inspect manually" not in texts(at)   # look-alike case is confident


def test_minefield_page_sweeps_replays_and_scores():
    at = page("minefield").run()
    assert not at.exception
    at.slider(key="rows").set_value(6)
    at.slider(key="cols").set_value(6)
    at.slider(key="speed").set_value(10)
    at.run()
    t0 = time.perf_counter()
    at.button[0].click().run()                 # "Sweep"
    assert not at.exception
    assert any("Mines found" in m.label for m in at.metric)
    assert at.button[0].disabled and not at.button[1].disabled
    at.button[1].click().run()                 # "Replay"
    assert not at.exception
    at.toggle[0].set_value(True).run()         # reveal mines
    assert not at.exception
    assert "more false alarms than missed mines" in texts(at)
    assert time.perf_counter() - t0 < 30


def test_results_page():
    at = page("results").run()
    assert not at.exception
    assert at.dataframe
    t = texts(at)
    assert "Key takeaways" in t and "statistical tie" in t
    assert t.count("Notice") >= 3              # every chart has a "what to notice" caption


def test_about_page():
    at = page("about").run()
    assert not at.exception
    t = texts(at)
    for part in ("Dataset", "Method in brief", "Yilmaz", "Limitations",
                 "github.com/aastha2214/minesense", "main.pdf"):
        assert part in t or any(part in s.value for s in at.subheader), part
