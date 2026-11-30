"""Build deliverables/MineSense_Presentation.pptx (11 slides, about 8 minutes of
talk plus a 2-minute live demo).

    python deliverables/build/build_slides.py

Charts are native PowerPoint charts filled from results/; text goes through the
same {{key}} templates and hand-typed-number check as the report.
"""
import sys
from pathlib import Path

import pandas as pd
import qrcode
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
from common import T  # noqa: E402

sys.path.insert(0, str(K.ROOT / "app"))

NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x27, 0x33)
MUTED = RGBColor(0x5B, 0x66, 0x75)
AMBER = RGBColor(0xE0, 0x7A, 0x1F)      # PI-FT and the "inspect" flag
STEEL = RGBColor(0x8D, 0x99, 0xAE)      # SVM baseline
TINT = RGBColor(0xF1, 0xF4, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x8B, 0x57)
FONT = "Arial"
TIMES = {}                               # slide title -> target seconds


def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, align="left",
         anchor="top", name=None, line_spacing=1.1):
    """content: str or list of paragraphs; a paragraph is a str or [(text, {opts})]."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE,
                          "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                       "right": PP_ALIGN.RIGHT}[align]
        p.line_spacing = line_spacing
        runs = para if isinstance(para, list) else [(para, {})]
        for t, opt in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", False)
            f.color.rgb = opt.get("color", color)
        if isinstance(para, list) and para and para[0][1].get("space_after"):
            p.space_after = Pt(para[0][1]["space_after"])
    return box


def card(slide, x, y, w, h, fill=TINT, line=None, radius=0.08, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w),
                               Inches(h))
    s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def circle(slide, x, y, d, fill, label, size=16, color=WHITE):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, FONT
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2),
                                   Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                          {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def title(slide, t, sub=None):
    text(slide, 0.6, 0.4, 12.1, 0.8, t, size=34, bold=True, color=NAVY, name="Title")
    if sub:
        text(slide, 0.6, 1.15, 12.1, 0.5, sub, size=16, color=MUTED, name="Subtitle")


def notes(slide, key, seconds, body):
    TIMES[key] = seconds
    slide.notes_slide.notes_text_frame.text = T(
        f"[Target time: {seconds} s]\n\n{body}", f"notes:{key}")


def footer(slide, n):
    text(slide, 0.6, 7.0, 9.0, 0.3, "MineSense · PAI-104 Deep Learning · Group 10", size=10,
         color=MUTED)
    text(slide, 12.2, 7.0, 0.5, 0.3, str(n), size=10, color=MUTED, align="right")


def style_chart(chart, size=14):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    chart.font.color.rgb = INK


def dark_bg(slide):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY


def qr_png() -> Path:
    path = K.ASSETS / "qr_live_app.png"
    img = qrcode.make(K.LIVE_URL, box_size=12, border=2)
    img.save(path)
    return path


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    qr = qr_png()

    # 1 ------------------------------------------------------------------- title
    s = prs.slides.add_slide(blank)
    dark_bg(s)
    text(s, 0.8, 1.2, 11.7, 0.5, "PAI-104 Deep Learning  ·  Group 10", size=18,
         color=RGBColor(0xFC, 0xC0, 0x7A))
    text(s, 0.8, 1.8, 11.7, 2.0, "MineSense: Physics-Informed Deep Learning with Uncertainty "
         "Estimation for Landmine Detection and Classification", size=36, bold=True, color=WHITE,
         line_spacing=1.05)
    names = "   ·   ".join(n for n, _ in K.TEAM)
    text(s, 0.8, 4.6, 11.7, 0.5, names, size=18, color=WHITE)
    text(s, 0.8, 5.2, 11.7, 0.8, [K.DEPT, "Thapar Institute of Engineering and Technology, "
                                         "Patiala"], size=14, color=RGBColor(0xC9, 0xD3, 0xE3))
    notes(s, "title", 30,
          "Good morning. We are Group 10, and our project is MineSense. It is a deep learning "
          "model that reads a passive magnetic landmine detector, decides whether there is a "
          "mine and which type, and, just as importantly, tells the operator when it is not "
          "sure. In the next eight minutes we will show the problem, our approach, the results "
          "against strong baselines, and then a short live demo of the web app.")

    # 2 ------------------------------------------------------- problem & motivation
    s = prs.slides.add_slide(blank)
    title(s, "Problem & motivation", "Can one sensor reading tell us if there is a mine, "
          "and which type?")
    rows = [("1", "A passive magnetic sensor", "Measures how a buried metal object distorts "
             "the Earth's field. The signal depends on the mine, the height and the soil."),
            ("2", "Errors are not equal", "A missed mine can cost a life; a false alarm only "
             "costs a manual check."),
            ("3", "The model must know when it is unsure", "Uncertain readings should go to a "
             "human, not be guessed.")]
    for i, (n, head, body) in enumerate(rows):
        y = 1.95 + i * 1.55
        circle(s, 0.7, y, 0.62, AMBER if i == 1 else NAVY, n, 20)
        text(s, 1.55, y - 0.05, 5.6, 0.45, head, size=20, bold=True)
        text(s, 1.55, y + 0.42, 5.6, 0.9, body, size=15, color=MUTED)
    # sensor sketch: detector above ground, buried mine, distance r
    card(s, 7.6, 1.9, 5.1, 4.7, fill=TINT, name="Sketch panel")
    ground = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.6), Inches(4.75), Inches(5.1),
                                Inches(1.85))
    ground.fill.solid()
    ground.fill.fore_color.rgb = RGBColor(0xC9, 0xA0, 0x66)
    ground.line.fill.background()
    mine = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(9.55), Inches(5.35), Inches(1.2),
                              Inches(0.5))
    mine.fill.solid()
    mine.fill.fore_color.rgb = RGBColor(0x3A, 0x3F, 0x47)
    mine.line.fill.background()
    sensor = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.35), Inches(2.4),
                                Inches(1.6), Inches(0.55))
    sensor.fill.solid()
    sensor.fill.fore_color.rgb = NAVY
    sensor.line.fill.background()
    sensor.text_frame.text = "Sensor"
    for r in sensor.text_frame.paragraphs[0].runs:
        r.font.size, r.font.color.rgb, r.font.bold, r.font.name = Pt(14), WHITE, True, FONT
    sensor.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    arrow(s, 10.15, 2.98, 10.15, 5.3, color=AMBER, width=2.5)
    text(s, 10.3, 3.45, 2.3, 1.1, ["height H", [("signal ∝ 1/r³", {"bold": True,
                                                                     "color": AMBER})]],
         size=15, color=INK)
    text(s, 7.8, 6.1, 4.7, 0.4, "soil type S (6 types)", size=13, color=WHITE)
    footer(s, 2)
    notes(s, "problem", 50,
          "Landmines stay in the ground for decades after a war. The detector in our dataset is "
          "passive: it does not send anything out, it only measures how a buried metal object "
          "distorts the Earth's magnetic field. That signal gets weaker very fast as the sensor "
          "rises, roughly with the cube of the distance, and it also depends on the soil. Two "
          "things make this problem special. First, the two kinds of error are not equal: "
          "missing a mine can kill someone, while a false alarm just means a manual check. "
          "Second, a useful model must say when it is unsure, so that a human can look at "
          "those readings instead of the model guessing.")

    # 3 -------------------------------------------------------------------- dataset
    s = prs.slides.add_slide(blank)
    title(s, "Dataset", "UCI Land Mines (Yilmaz et al., IEEE Access 2018)")
    stats = [(T("{{rows}}", "slide"), "readings"), ("5", "classes: no mine + 4 mine types"),
             ("6", "soil types"), ("12", "sensor heights")]
    for i, (big, small) in enumerate(stats):
        y = 1.85 + i * 1.22
        card(s, 0.6, y, 4.3, 1.05)
        text(s, 0.85, y + 0.12, 1.6, 0.8, big, size=34, bold=True, color=NAVY, anchor="middle")
        text(s, 2.35, y + 0.12, 2.45, 0.8, small, size=15, color=INK, anchor="middle")
    s.shapes.add_picture(str(K.FIGS / "fig05_voltage_vs_height_by_class.png"), Inches(5.55),
                         Inches(1.75), width=Inches(6.95))
    text(s, 5.3, 6.32, 7.45, 0.55, "Voltage falls with height. Anti-tank mines are easy; the "
         "three anti-personnel types overlap.", size=14, color=MUTED)
    footer(s, 3)
    notes(s, "dataset", 50,
          "We use the public UCI Land Mines dataset from Yilmaz and colleagues, 2018. It is "
          "small: {{rows}} readings. Each reading has three inputs, the voltage, the sensor "
          "height and the soil type, and one of five classes: no mine, or four mine types. "
          "The plot shows voltage against height for each class. You can see the signal "
          "falling as the sensor rises. Anti-tank mines give a strong signal and are easy, but "
          "the three anti-personnel types overlap a lot, and that is where every model makes "
          "most of its mistakes.")

    # 4 ------------------------------------------------------------------- approach
    s = prs.slides.add_slide(blank)
    title(s, "Approach: physics-informed FT-Transformer",
          "Physics in the features, safety in the loss, honesty in the output")
    boxes = [("Reading", ["voltage V", "height H", "soil S"], NAVY),
             ("Physics features", ["distance r = H + d0", "log V, V·r³", "soil-corrected signal"],
              NAVY),
             ("FT-Transformer", ["each feature = a token", "self-attention learns",
                                 "how they interact"], NAVY),
             ("Prediction", ["a probability for", "no mine and each", "of the 4 mine types"],
              NAVY)]
    bw, gap, y0 = 2.6, 0.55, 1.95
    for i, (head, body, col) in enumerate(boxes):
        x = 0.6 + i * (bw + gap)
        card(s, x, y0, bw, 1.85, fill=TINT, line=col)
        text(s, x + 0.15, y0 + 0.12, bw - 0.3, 0.45, head, size=17, bold=True, color=NAVY,
             align="center")
        text(s, x + 0.15, y0 + 0.62, bw - 0.3, 1.15, body, size=13.5, color=INK,
             align="center")
        if i < len(boxes) - 1:
            arrow(s, x + bw + 0.05, y0 + 0.92, x + bw + gap - 0.05, y0 + 0.92)
    # uncertainty flag
    xo = 0.6 + 3 * (bw + gap) + bw / 2
    arrow(s, xo, y0 + 1.9, xo, 4.3)
    card(s, 9.1, 4.35, 3.6, 1.45, fill=RGBColor(0xFD, 0xF0, 0xE3), line=AMBER)
    text(s, 9.25, 4.45, 3.3, 1.3, [[("Entropy check", {"bold": True, "size": 16})],
                                   [("low → ", {}), ("Confident", {"bold": True, "color": GREEN})],
                                   [("high → ", {}), ("Uncertain – inspect manually",
                                                      {"bold": True, "color": AMBER})]],
         size=14)
    # training objective
    card(s, 0.6, 4.35, 8.1, 2.35, fill=TINT)
    text(s, 0.85, 4.45, 7.6, 0.45, "Training loss = three parts", size=17, bold=True,
         color=NAVY)
    parts = [("Cross-entropy", "learn the 5 classes"),
             ("Safety penalty (λ = 2)", "extra cost for calling a real mine 'no mine'"),
             ("Physics consistency", "move the sensor in theory (1/r³ law); the answer "
                                     "must not change")]
    for i, (a, b) in enumerate(parts):
        text(s, 0.85, 5.0 + i * 0.52, 7.6, 0.5, [[(a + ": ", {"bold": True}), (b, {})]],
             size=14.5)
    footer(s, 4)
    notes(s, "approach", 60,
          "Here is our model. A reading goes first into a physics feature layer. It computes "
          "the effective distance between sensor and mine and features based on the "
          "inverse-cube law, including a soil-corrected signal. Then an FT-Transformer turns "
          "each feature into a token and uses self-attention to learn how they interact. The "
          "output is a probability for each of the five classes. Training has three parts: "
          "normal cross-entropy, a safety penalty that adds extra cost whenever a real mine is "
          "called empty ground, and a physics-consistency loss: if we move the sensor in "
          "theory using the 1/r³ law, the prediction should not change. Finally, if the "
          "probabilities are spread out, the entropy is high and the reading is flagged: "
          "uncertain, inspect manually.")

    # 5 ------------------------------------------------------------ evaluation setup
    s = prs.slides.add_slide(blank)
    title(s, "Evaluation setup", "Built so that no test reading influences any choice")
    steps = [("Nested cross-validation", "5 folds × 5 seeds = 25 test folds; every model sees "
              "the same splits"),
             ("Tuning inside each training fold", "Optuna, 40 trials (neural) / 60 "
              "(baselines), scored on inner folds only"),
             ("10 models", "6 neural variants vs 4 tuned baselines: SVM, random forest, "
              "XGBoost, k-NN"),
             ("Honest statistics", "corrected repeated-CV t-test, Wilcoxon, Holm correction"),
             ("Leakage check", T("shuffled labels give {{perm_min}}–{{perm_max}}% = chance "
                                 "level", "slide"))]
    for i, (head, body) in enumerate(steps):
        y = 1.85 + i * 0.98
        circle(s, 0.7, y + 0.05, 0.6, NAVY, str(i + 1), 18)
        text(s, 1.55, y, 4.6, 0.5, head, size=19, bold=True)
        text(s, 6.0, y + 0.02, 6.8, 0.75, body, size=15.5, color=MUTED)
    footer(s, 5)
    notes(s, "setup", 45,
          "With only {{rows}} readings, how we evaluate matters as much as the model. We use "
          "nested cross-validation: 5 folds repeated with 5 seeds, so 25 test folds. All "
          "hyperparameter tuning with Optuna happens inside each training fold, so the test "
          "fold is used only once, for scoring. We compare 6 neural variants with 4 tuned "
          "classical baselines, use statistical tests that account for overlapping training "
          "sets, and as a sanity check, shuffled labels give chance-level accuracy, so there "
          "is no leakage.")

    # 6 ----------------------------------------------------------------- key results
    s = prs.slides.add_slide(blank)
    title(s, "Key results: physics-informed model vs SVM",
          "Mean over 25 test folds; the SVM was the strongest baseline")
    cards = [("Accuracy, 5 classes", "{{accpct_pi_ft}}%", "{{accpct_svm}}%",
              "statistical tie (p {{pt_pi_ft_vs_svm_accuracy}})"),
             ("Accuracy on the 50% most confident", "{{sel_pi_ft_mc_fifty}}%",
              "{{sel_svm_mp_fifty}}%", "{{selwins_svm_acc_at_50}} wins, "
              "{{sellosses_svm_acc_at_50}} losses in 25 folds"),
             ("Mines missed under sensor noise", "{{noise_pi_ft_half_miss}}%",
              "{{noise_svm_half_miss}}%", "fewer in {{noiselosses_half_mine_missed}} of 25 folds "
              "(p {{noisep_half_mine_missed}})")]
    for i, (head, ours, svm, note_) in enumerate(cards):
        x = 0.6 + i * 4.12
        card(s, x, 1.85, 3.85, 3.55)
        text(s, x + 0.25, 1.98, 3.4, 0.75, head, size=16, bold=True, color=NAVY)
        text(s, x + 0.25, 2.75, 3.4, 1.05, T(ours, "slide"), size=54, bold=True, color=AMBER)
        text(s, x + 0.25, 3.8, 3.4, 0.45, "PI-FT (ours)", size=13, color=MUTED)
        text(s, x + 0.25, 4.25, 3.4, 0.5, [[("SVM: ", {}), (T(svm, "slide"), {"bold": True})]],
             size=20, color=STEEL)
        text(s, x + 0.25, 4.75, 3.4, 0.6, T(note_, "slide"), size=12.5, color=MUTED)
    card(s, 0.6, 5.65, 12.09, 1.05, fill=RGBColor(0xFD, 0xF0, 0xE3))
    text(s, 0.85, 5.72, 11.6, 0.9,
         [[("The price: ", {"bold": True}),
           (T("more false alarms ({{fa_pi_ft}}% vs {{fa_svm}}%). In mine clearance a false "
              "alarm is the cheap mistake. Edge model: {{edge_kb_int8}} KB, about "
              "{{lat_onnx_int8}} µs per reading.", "slide"), {})]], size=16, anchor="middle")
    footer(s, 6)
    notes(s, "results", 60,
          "These are the key numbers, always our physics-informed model against the SVM, "
          "which was the strongest baseline. On plain accuracy it is a tie: {{accpct_pi_ft}} "
          "against {{accpct_svm}} percent, and the difference is not significant. But look at "
          "safety. If the half of the readings the model is least sure about goes to a human, "
          "our model is right on {{sel_pi_ft_mc_fifty}} percent of the rest, the SVM on "
          "{{sel_svm_mp_fifty}}. And with sensor noise, our model misses {{noise_pi_ft_half_miss}} "
          "percent of mines against {{noise_svm_half_miss}} for the SVM, fewer in "
          "{{noiselosses_half_mine_missed}} of 25 folds. The price is more false alarms, which "
          "in demining is the cheap mistake. And the whole model is only {{edge_kb_int8}} "
          "kilobytes.")

    # 7 ------------------------------------------------------- robustness & referral
    s = prs.slides.add_slide(blank)
    title(s, "Robustness & referral", "Where the physics-informed model earns its place")
    nz = pd.read_csv(K.ROOT / "results" / "tables" / "noise_robustness.csv")
    lab = {"PI-FT-Transformer (physics features + loss)": "PI-FT (ours)", "SVM (RBF)": "SVM"}
    sig = sorted(nz["sigma"].unique())
    cd = CategoryChartData()
    cd.categories = [f"{x:g}" for x in sig]
    for full, short in lab.items():
        t = nz[nz["model"] == full].set_index("sigma")["mine_missed_mean"]
        cd.add_series(short, [round(100 * t[x], 1) for x in sig])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(2.25), Inches(6.1),
                            Inches(4.1), cd)
    ch = gf.chart
    style_chart(ch, 13)
    ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
    for ser, col in zip(ch.series, (AMBER, STEEL)):
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(3.5)
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
        ser.smooth = False
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xED)
    va.has_title = True
    va.axis_title.text_frame.text = "Mines missed (%)"
    ca = ch.category_axis
    ca.has_title = True
    ca.axis_title.text_frame.text = "Added sensor noise (× each input's spread)"
    for ax in (va, ca):
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    text(s, 0.6, 1.7, 6.0, 0.5, "Robustness: fewer mines missed under noise", size=16,
         bold=True)

    import minesense_results as rd                           # same curves as the app
    cov = rd.coverage_curves()
    xy = XyChartData()
    for name, short in (("PI-FT (physics-informed)", "PI-FT (ours)"), ("SVM", "SVM")):
        ser = xy.add_series(short)
        d = cov[cov["model"] == name]
        for c_, a_ in zip(d["coverage"], d["accuracy"]):
            ser.add_data_point(round(100 * c_, 2), round(100 * a_, 2))
    gf2 = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(6.85),
                             Inches(2.25), Inches(6.0), Inches(4.1), xy)
    ch2 = gf2.chart
    style_chart(ch2, 13)
    ch2.has_legend, ch2.legend.position, ch2.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
    for ser, col in zip(ch2.series, (AMBER, STEEL)):
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(3.5)
        ser.smooth = False
    va2, ca2 = ch2.value_axis, ch2.category_axis
    va2.minimum_scale, va2.maximum_scale = 50, 100
    ca2.minimum_scale, ca2.maximum_scale = 0, 100
    va2.has_major_gridlines = True
    va2.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xED)
    ca2.has_major_gridlines = False
    va2.has_title = True
    va2.axis_title.text_frame.text = "Accuracy on those readings (%)"
    ca2.has_title = True
    ca2.axis_title.text_frame.text = "Readings decided automatically (%)"
    for ax in (va2, ca2):
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    text(s, 6.95, 1.7, 5.9, 0.5, "Referral: better when unsure readings go to a human", size=16,
         bold=True)
    footer(s, 7)
    notes(s, "robust", 60,
          "Two charts. On the left, we add increasing sensor noise at test time. Both models "
          "lose accuracy at a similar rate, but the SVM starts calling mines empty ground. Our "
          "model, in orange, misses fewer mines at every noise level; at half a standard "
          "deviation of noise it is {{noise_pi_ft_half_miss}} against "
          "{{noise_svm_half_miss}} percent. On the right is referral. Moving left means "
          "sending more of the least certain readings to a human. Our model's accuracy climbs "
          "faster than the SVM's, because its confidence is more trustworthy. In practice, "
          "the deployed flag sends about one reading in five to a human.")

    # 8 -------------------------------------------------------------- explainability
    s = prs.slides.add_slide(blank)
    title(s, "Explainability: why this prediction?",
          "Exact Shapley values: with 3 inputs, all 8 combinations can be computed")
    cd = CategoryChartData()
    cd.categories = ["Voltage", "Height", "Soil"]
    cd.add_series("PI-FT (ours)", [float(K.N[k]) for k in ("shapv_pi_ft", "shaph_pi_ft",
                                                           "shaps_pi_ft")])
    cd.add_series("SVM", [float(K.N[k]) for k in ("shapv_svm", "shaph_svm", "shaps_svm")])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(2.2),
                            Inches(5.7), Inches(4.1), cd)
    ch = gf.chart
    style_chart(ch, 14)
    ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
    for ser, col in zip(ch.series, (AMBER, STEEL)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.number_format = '0"%"'
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(13)
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    text(s, 0.6, 1.7, 5.6, 0.5, "Share of the explanation, all test readings", size=16,
         bold=True)
    s.shapes.add_picture(str(K.SCREENS / "single_why.png"), Inches(6.55), Inches(1.75),
                         width=Inches(6.2))
    text(s, 6.6, 4.85, 6.1, 1.2, "Live in the app for any reading: how much voltage, height "
         "and soil pushed the prediction, in one plain-English sentence.", size=15,
         color=MUTED)
    footer(s, 8)
    notes(s, "explain", 45,
          "We can also explain each prediction. Because there are only three inputs, we can "
          "compute exact Shapley values: all eight combinations of real and typical inputs. "
          "Across all test readings, voltage carries about {{shapv_pi_ft}} percent of the "
          "explanation, height {{shaph_pi_ft}} and soil {{shaps_pi_ft}}, very similar to the "
          "SVM, which is reassuring. The app computes the same thing live for any reading, "
          "as you will see in the demo.")

    # 9 ------------------------------------------------------------------ live demo
    s = prs.slides.add_slide(blank)
    title(s, "Live demo", "Streamlit web app · ONNX model, no PyTorch needed")
    s.shapes.add_picture(str(K.SCREENS / "home.png"), Inches(0.6), Inches(1.8),
                         width=Inches(8.3))
    card(s, 9.3, 1.8, 3.4, 4.85, fill=TINT)
    s.shapes.add_picture(str(qr), Inches(9.6), Inches(2.0), width=Inches(2.8))
    text(s, 9.4, 4.95, 3.2, 0.5, "minesense.streamlit.app", size=15, bold=True, color=NAVY,
         align="center")
    text(s, 9.4, 5.45, 3.2, 1.1, "Single reading · Minefield · Results · About", size=13,
         color=MUTED, align="center")
    footer(s, 9)
    TIMES["demo"] = 120
    s.notes_slide.notes_text_frame.text = T(
        "[Target time: 120 s – live demo, not counted in the 8-minute talk]\n\n"
        "Switch to the browser (minesense.streamlit.app, opened before the talk).\n"
        "1. Home (10 s): the four cards are read live from our results files.\n"
        "2. Single reading (50 s): click 'Clear anti-tank' – Mine, Confident. Click 'Noisy "
        "case' – the same empty ground plus sensor noise now looks like a mine and is flagged "
        "'Uncertain – inspect manually'. Scroll to 'Why this prediction?': voltage pushed it "
        "most.\n"
        "3. Minefield (45 s): press Sweep, talk while it runs. Turn on 'Reveal mines': red "
        "circles are real mines, question marks are flagged cells. Point at the note: more "
        "false alarms than missed mines, on purpose.\n"
        "4. Results (15 s): the Key takeaways box says the same as our slides.\n"
        "If the internet fails: run it locally (streamlit run app/streamlit_app.py) or use "
        "the screenshots in the app guide.", "notes:demo")

    # 10 ---------------------------------------------------- limitations & future work
    s = prs.slides.add_slide(blank)
    title(s, "Limitations & future work")
    lim = [T("Small dataset ({{rows}} readings) from one experimental set-up", "slide"),
           T("Unseen soils: accuracy falls to {{loso_min}}–{{loso_max}}%", "slide"),
           "The three anti-personnel types are often confused",
           "Physics features gave only small, non-significant gains",
           "Minefield demo is simulated; speed measured on a laptop"]
    fut = ["Collect data over more heights and soils",
           "Test on real embedded hardware (handheld or drone)",
           "Fuse with other sensors such as ground-penetrating radar",
           "Set the referral threshold from real costs"]
    for col, (head, items, colr) in enumerate((("Limitations", lim, STEEL),
                                               ("Future work", fut, AMBER))):
        x = 0.6 + col * 6.2
        card(s, x, 1.55, 5.9, 5.1, fill=TINT)
        text(s, x + 0.3, 1.7, 5.3, 0.55, head, size=22, bold=True, color=NAVY)
        for i, it in enumerate(items):
            y = 2.45 + i * 0.82
            dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.32), Inches(y + 0.12),
                                     Inches(0.16), Inches(0.16))
            dot.fill.solid()
            dot.fill.fore_color.rgb = colr
            dot.line.fill.background()
            text(s, x + 0.65, y, 5.0, 0.8, it, size=16)
    footer(s, 10)
    notes(s, "limits", 45,
          "We want to be honest about the limits. The dataset is small and comes from one "
          "set-up. No model, including ours, works well on a soil type it has never seen: "
          "accuracy drops to {{loso_min}} to {{loso_max}} percent. The anti-personnel mine types are often "
          "confused, and the physics features helped only a little, because over 0 to 20 "
          "centimetres the 1/r³ curve is almost a straight line. Next steps are more data "
          "over more heights and soils, testing on real embedded hardware, and combining this "
          "sensor with others like ground-penetrating radar.")

    # 11 ------------------------------------------------------------------- thanks
    s = prs.slides.add_slide(blank)
    dark_bg(s)
    text(s, 0.8, 1.6, 8.0, 1.2, "Thank you", size=54, bold=True, color=WHITE)
    text(s, 0.8, 2.8, 8.0, 0.6, "Questions?", size=28, color=RGBColor(0xFC, 0xC0, 0x7A))
    text(s, 0.8, 4.2, 8.0, 1.3, [K.LIVE_URL, K.REPO_URL], size=18,
         color=RGBColor(0xC9, 0xD3, 0xE3))
    text(s, 0.8, 5.6, 8.0, 0.5, names, size=15, color=WHITE)
    card(s, 9.6, 1.6, 3.0, 3.0, fill=WHITE)
    s.shapes.add_picture(str(qr), Inches(9.75), Inches(1.75), width=Inches(2.7))
    text(s, 9.6, 4.75, 3.0, 0.4, "Scan to try the app", size=14, color=WHITE, align="center")
    notes(s, "thanks", 15,
          "Thank you. The app and all our code are public at these links, and the QR code "
          "opens the app. We are happy to take your questions.")
    return prs


def main():
    prs = build()
    problems = K.check_templates()
    talk = sum(v for k, v in TIMES.items() if k != "demo")
    print(f"talk {talk} s + demo {TIMES['demo']} s = {talk + TIMES['demo']} s")
    assert talk + TIMES["demo"] < 600, "over 10 minutes"
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    out = K.OUT / "MineSense_Presentation.pptx"
    prs.save(out)
    print("wrote", out.name, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
