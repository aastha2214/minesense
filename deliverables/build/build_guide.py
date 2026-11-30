"""Build deliverables/MineSense_App_Guide.docx and .pdf: a plain-language guide to
every page of the app, for the viva.

    python deliverables/build/build_guide.py      (screenshots from screenshots.py)
"""
import math
import sys
from pathlib import Path

from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import docx_kit as D  # noqa: E402
from common import SCREENS, T  # noqa: E402


# computed constant, not a result: the largest possible entropy for 5 classes
K.N["max_entropy"] = f"{math.log(5):.2f}"


def build():
    doc = D.new_document(body_font="Arial", body_size=11, head_font="Arial", line_spacing=1.15)
    caps = D.Captions()

    def P(text, **kw):
        return D.para(doc, T(text, "guide"), **kw)

    def B(items):
        D.bullets(doc, [T(i, "guide") for i in items])

    def NUM(items):
        D.numbered(doc, [T(i, "guide") for i in items])

    def H1(t):
        doc.add_heading(t, 1)

    def H2(t):
        doc.add_heading(t, 2)

    def SHOT(name, caption, width=6.3):
        D.figure(doc, caps, SCREENS / f"{name}.png", T(caption, "guide caption"), width)

    def ELEMENTS(rows, caption="What each numbered element means"):
        D.table(doc, caps, ["No.", "Element", "What it means"],
                [[str(i), a, T(b, "guide")] for i, (a, b) in enumerate(rows, 1)],
                caption, [0.45, 1.55, 4.5], font_size=9.5, center=False)

    def QA(pairs):
        for q, a in pairs:
            p = doc.add_paragraph()
            D.add_runs(p, "**Q: " + T(q, "guide") + "**")
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = True
            D.para(doc, T("A: " + a, "guide"), space_after=6)

    sec = doc.sections[0]
    D.page_numbers(sec)

    # ------------------------------------------------------------- overview
    D.para(doc, "MineSense App Guide", style="Title")
    D.para(doc, "How every page works and how to explain it in the viva", size=12,
           color=D.GREY, space_after=12)
    P(f"Live app: **{K.LIVE_URL}**  ·  Code: {K.REPO_URL}")
    H2("What MineSense does")
    P("A passive magnetic landmine detector gives one reading: a **voltage V** at a **sensor "
      "height H** over a **soil type S**. MineSense takes that reading and answers two "
      "questions: *is there a mine, and which of four types?* and *how sure am I?* If it is "
      "not sure, it says **Uncertain – inspect manually** so that a human checks that spot "
      "instead of the model guessing.")
    H2("The model behind it")
    B(["**PI-FT (physics-informed FT-Transformer):** a Transformer for table data, with extra "
       "features from the physics of the sensor (the signal falls as 1/r³ with distance) and a "
       "training loss that punishes missed mines more than false alarms.",
       "**Trained and tested fairly:** nested cross-validation with 25 test folds on the "
       "{{rows}} readings of the UCI Land Mines dataset. Accuracy {{accpct_pi_ft}}% (SVM "
       "baseline {{accpct_svm}}%, a statistical tie), but {{sel_pi_ft_mc_fifty}}% on the readings "
       "it is confident about.",
       "**Deployed as a small ONNX file:** the app runs it with ONNX Runtime, no PyTorch. The "
       "INT8 version is {{edge_kb_int8}} KB."])
    H2("How the app is organised")
    D.table(doc, caps, ["Page", "Purpose", "Use it to show"],
            [["Home", "First impression and navigation", "the four headline numbers"],
             ["Single reading", "Classify one reading and explain it",
              "verdict, confidence badge, “Why this prediction?”"],
             ["Minefield simulation", "The model used in a field sweep",
              "live risk map, flagged cells, missed mines vs false alarms"],
             ["Results", "The evidence", "key takeaways and the three result charts"],
             ["About", "Background and honesty", "dataset, method, comparison, limitations"]],
            "The five pages of the app (left sidebar, or the buttons on Home)", [1.5, 2.4, 2.6],
            font_size=9.5, center=False)
    P("**Typical flow:** Home → Single reading (try the examples) → Minefield (press Sweep) → "
      "Results → About. Every number the app shows is read from the project's results files, "
      "and automated tests check that they match the report.", space_after=0)

    # ----------------------------------------------------------------- Home
    D.page_break(doc)
    H1("1. Home")
    SHOT("home_annotated", "Home page with numbered elements.", 6.2)
    P("**(a) What it shows and why.** A one-line pitch, four headline numbers and a button to "
      "each page. It exists so that anyone opening the link understands the project in ten "
      "seconds.")
    P("**(b) How to use it.** Read the four cards; hover over a (?) icon for the exact "
      "meaning; click **Open** on a card (or use the left sidebar) to go to a page.")
    ELEMENTS([
        ("Accuracy, 5 classes", "PI-FT is right on {{accpct_pi_ft}}% of test readings across "
         "the five classes. Grey label: SVM baseline {{accpct_svm}}%. The gap is not "
         "statistically significant."),
        ("Confident accuracy", "If the 50% least certain readings go to a human, PI-FT is right "
         "on {{sel_pi_ft_mc_fifty}}% of the rest (SVM {{sel_svm_mp_fifty}}%)."),
        ("Missed mines, noisy", "With added sensor noise (0.5× each input's spread), PI-FT "
         "misses {{noise_pi_ft_half_miss}}% of real mines (SVM {{noise_svm_half_miss}}%)."),
        ("Edge model (INT8)", "The quantised model file is {{edge_kb_int8}} KB and takes about "
         "{{lat_onnx_int8}} µs per reading on one laptop CPU thread."),
        ("Page cards and Open", "One card per page with a one-line description."),
        ("Sidebar", "The same five pages; always available.")])
    P("**(d) Behind the scenes.** The cards are not typed in: the page reads the results tables "
      "in results/tables (the same files behind the report) and formats them. On the first "
      "visit after a restart a short “Warming up the model…” spinner appears while the model "
      "and tables load; after that they are cached and the app is instant.")
    H2("(e) Likely viva questions")
    QA([("Why is the SVM shown on your home page if it is more accurate?",
         "To be honest. The accuracy gap is not significant (p {{pt_pi_ft_vs_svm_accuracy}}), "
         "and the other two cards show where our model is better: confident readings and "
         "missed mines under noise."),
        ("Where do these numbers come from?",
         "From the nested cross-validation results files; the app reads them, so they always "
         "match the report."),
        ("What does INT8 mean?",
         "Weights stored as 8-bit integers instead of 32-bit floats: about a third of the "
         "size, with {{parity_int8_agree}}% the same predictions.")])

    # -------------------------------------------------------- Single reading
    H1("2. Single reading")
    SHOT("single_confident_annotated", "Single reading with the “Clear anti-tank” example "
         "loaded.", 5.6)
    P("**(a) What it shows and why.** It classifies one detector reading, says how confident "
      "the model is, and explains the prediction. This is the core of the project in one "
      "screen.")
    P("**(b) How to use it.**")
    NUM(["Click an example button (or move the sliders and choose a soil).",
         "Read the verdict box and the badge below it.",
         "Look at the probability bars to see how sure the model is.",
         "Open **Details** for the technical numbers; open **Advanced** to switch between the "
         "FP32 and INT8 model files.",
         "Scroll down to **Why this prediction?**."])
    ELEMENTS([
        ("Example buttons", "Five prepared readings: clear anti-tank, clear no mine, uncertain "
         "case, noisy case, look-alike mines. Each has a one-line caption. They are typical "
         "readings from the physics law fitted to the real data."),
        ("Voltage slider", "Sensor voltage, normalised to at most 1 (as in the dataset)."),
        ("Height slider", "One of the 12 sensor heights, normalised from 0 to 1 (0–20 cm)."),
        ("Soil type", "One of six soils: dry or humid × sandy, humus or limy."),
        ("Advanced", "Choose the model file: FP32 (full precision) or INT8 (quantised)."),
        ("Verdict box", "Green with ✅ for *No mine*, red with 🚩 for a mine type; the "
         "percentage is the model's probability for that class."),
        ("Badge", "**Confident** (green) or **Uncertain – inspect manually** (orange)."),
        ("Probability bars", "The probability of each of the five classes; the predicted class "
         "is blue. One tall bar = sure; several medium bars = unsure."),
        ("Details", "Entropy, the flag threshold and the model file (see below).")])
    SHOT("single_uncertain_details_annotated", "The “Uncertain case” example with Details and "
         "Advanced open.", 5.4)
    P("In this example a real anti-tank mine is read at full height in dry humus, so the "
      "signal is weak. The model's best guess is wrong (booby-trapped anti-personnel), but its "
      "probabilities are spread out, so the badge says **Uncertain – inspect manually** "
      "(element 2). **Details** (element 3) shows the predictive entropy (0 = completely sure, "
      "about {{max_entropy}} = ln 5 = all five classes equally likely) and the threshold "
      "{{final_threshold}}: "
      "readings above it are flagged. **Advanced** (element 4) switches the model file.")
    SHOT("single_why_annotated", "“Why this prediction?” for the same reading.", 6.2)
    P("**Why this prediction?** Element 1 is a bar per input: how much voltage, height and "
      "soil pushed the probability of the predicted class up (blue) or down (orange) compared "
      "with a typical reading. Element 2 says it in one sentence. Element 3 gives the method "
      "and shows that the bars add up to this reading's probability minus the typical one.")
    H2("(d) Behind the scenes")
    B(["**Prediction:** the three inputs go into the ONNX model (loaded once and cached), which "
       "returns five probabilities. No PyTorch is needed.",
       "**Badge:** the app computes the entropy of the five probabilities. Above the threshold "
       "{{final_threshold}} (the 80th percentile on validation data) means *Uncertain*; in "
       "testing this flags about one reading in five.",
       "**Why this prediction?:** exact Shapley values. Each input is either its real value or "
       "a typical value; with three inputs that is only 8 combinations. Typical values come "
       "from the fitted noise-free readings of all 5 classes × 6 soils × 12 heights. All "
       "combinations go through the model in one batch, so it takes a few milliseconds. Each "
       "input's bar is its average effect over every order of adding the inputs."])
    H2("(e) Likely viva questions")
    QA([("How does the model decide it is uncertain?",
         "Entropy of the probabilities above a threshold chosen on validation data (80th "
         "percentile). It refers {{unc_pi_ft_sm_flagged_share}}% of readings; accuracy on the "
         "rest is {{unc_pi_ft_sm_accuracy_confident}}%."),
        ("Are these Shapley values approximate, like SHAP sampling?",
         "No, exact: with three inputs all 8 combinations are computed, and the bars add up "
         "exactly to the change in probability."),
        ("The look-alike example is wrong but confident. Isn't that bad?",
         "It still raises a mine alarm; only the type is wrong. The three anti-personnel types "
         "give overlapping signals, which is a known limitation."),
        ("Why can I switch between FP32 and INT8?",
         "To show that the small INT8 model gives practically the same answers: it agrees with "
         "FP32 on {{parity_int8_agree}}% of test readings.")])

    # ------------------------------------------------------------- Minefield
    H1("3. Minefield simulation")
    SHOT("minefield_before_annotated", "Minefield before a sweep, with the settings open.", 4.7)
    P("**(a) What it shows and why.** A field with hidden mines and several soils. A detector "
      "sweeps it cell by cell and the map shows the model's mine probability live. It shows how "
      "the model would be used in practice, including the flag and the trade-off between "
      "missed mines and false alarms.")
    P("**(b) How to use it.**")
    NUM(["Optionally open **Field and detector settings** (element 1) to change the size, mine "
         "density, height, noise, model file or speed.",
         "Press **▶ Sweep** (2) and watch the map fill in.",
         "Turn on **Reveal mines** (5) to see where the real mines were.",
         "Press **↺ Replay** (3) to watch the same sweep again, or **New field** (4) for "
         "another random field."])
    ELEMENTS([
        ("Settings", "Rows and columns, mine density, random seed, sweep height, sensor noise "
         "(multiple of the fitted noise), model file and sweep speed."),
        ("Sweep", "Starts the sweep; disabled once the field is fully scanned."),
        ("Replay", "Replays the finished sweep from the start with the same readings."),
        ("New field", "Generates a new random field with the same settings."),
        ("Reveal mines", "Shows the true mines as red circles."),
        ("Live risk map", "One square per cell. Light = probably empty, dark blue = probably "
         "a mine (in dark mode: bright = mine). A **?** marks a reading flagged uncertain. "
         "During the sweep an orange square shows the detector."),
        ("Soil map", "Which soil each cell has; the operator knows this, so the model is told."),
        ("Note", "Why there are more false alarms than missed mines.")])
    SHOT("minefield_after_annotated", "After a sweep with the mines revealed.", 5.1)
    P("**Score cards after the sweep:** (1) mines found out of all mines, (2) mines missed "
      "(real mines called *no mine*; the (?) explains it), (3) false alarms (empty cells "
      "called a mine), (4) uncertain cells (flagged for manual inspection). The line below "
      "adds how many missed mines were flagged anyway and for how many mines the type was "
      "right. Element 5 is the risk map with red circles on the real mines; element 6 is its "
      "colour scale P(mine).")
    H2("(d) Behind the scenes")
    B(["**The field:** the area is split into a few soil regions; each cell gets a mine with "
       "the chosen density, and each mine a random type.",
       "**The readings are synthetic:** for each cell the app uses the inverse-cube law fitted "
       "to the real data for that mine type and soil (V = a + b/(H + d0)³), adds random noise "
       "of the fitted size times the noise setting, and keeps the result between 0 and 1. "
       "The fit explains R² = {{sim_r2}} of the real readings.",
       "**Classification:** each row of readings goes through the same ONNX model as on the "
       "Single reading page; the risk shown is 1 − P(no mine).",
       "**Animation:** all readings are computed first; the map then reveals them cell by "
       "cell, so Replay shows exactly the same sweep."])
    H2("(e) Likely viva questions")
    QA([("Is this real minefield data?",
         "No. The readings are generated from the law fitted to the real dataset. It is a "
         "demonstration; the accuracy numbers come only from cross-validation on real data."),
        ("Why are there more false alarms than missed mines?",
         "On purpose: the training loss has a safety penalty for calling a real mine “no "
         "mine”, because a missed mine can kill and a false alarm costs a manual check."),
        ("What do the question marks mean?",
         "Readings whose probabilities are spread out (high entropy): the model asks for a "
         "manual check there."),
        ("What happens if I raise the noise?",
         "Readings become less reliable, so more cells are flagged and errors increase, just "
         "like in the robustness experiment.")])

    # --------------------------------------------------------------- Results
    H1("4. Results")
    P("**(a) What it shows and why.** The evidence behind the project: a takeaways box, the "
      "full results table and three charts. It answers the question “why prefer the "
      "physics-informed model if the SVM is slightly more accurate?”")
    P("**(b) How to use it.** Read the Key takeaways box first, then the table; hover over a "
      "chart line or cell to see exact values. Each chart has a “Notice: …” line saying what "
      "to look at.")
    SHOT("results_takeaways", "The Key takeaways box.", 6.2)
    P("**(c) The takeaways.** Raw accuracy is a tie; PI-FT misses fewer mines under noise; "
      "PI-FT is more accurate on readings it is sure about; the price is more false alarms; "
      "that is why PI-FT is deployed with its flag.")
    P("**The results table** below the box lists all ten models. Columns: accuracy (± standard deviation over folds), macro F1 (average F1 over the five "
      "classes), detection (mine vs no mine), mines missed and false alarms.")
    SHOT("results_noise", "Robustness to sensor noise: accuracy (left) and missed mines "
         "(right).", 6.3)
    P("Orange line = SVM, blue line = PI-FT, grey = other models. As noise grows every model "
      "loses accuracy at a similar pace, but the blue line stays below the orange one for "
      "missed mines at every noise level.")
    SHOT("results_coverage", "Accuracy when uncertain readings are referred.", 6.2)
    P("The x-axis is the share of readings decided automatically. Moving left means sending "
      "more uncertain readings to a human; PI-FT's accuracy climbs faster than the SVM's. The "
      "dashed line marks 50%.")
    SHOT("results_loso", "Accuracy on a soil never seen in training.", 6.2)
    P("Each cell is the accuracy of one model when one soil (column) is left out of training. "
      "Every model drops to {{loso_min}}–{{loso_max}}% on average: new soils need new data.")
    H2("(d) Behind the scenes")
    P("The page reads the tables in results/tables and the saved cross-validation predictions; "
      "nothing is retrained. The charts are drawn with the app's theme, so they work in light "
      "and dark mode. The referral curve pools all test folds, while the takeaway uses the "
      "per-fold average, which is why the two numbers differ slightly.")
    H2("(e) Likely viva questions")
    QA([("Is the {{sel_pi_ft_mc_fifty}}% vs {{sel_svm_mp_fifty}}% difference significant?",
         "Wilcoxon p {{selpw_svm_acc_at_50}} ({{selwins_svm_acc_at_50}} wins, "
         "{{sellosses_svm_acc_at_50}} losses in 25 folds); the stricter corrected t-test gives "
         "p {{selp_svm_acc_at_50}}, so it is strong but not conclusive evidence."),
        ("Why does the accuracy axis start at 30%?",
         "So the differences are visible; the lowest plotted value is above it, so nothing is "
         "cut off."),
        ("What is macro F1?",
         "The F1 score (balance of precision and recall) computed for each class and "
         "averaged, so every class counts equally.")])

    # ----------------------------------------------------------------- About
    H1("5. About")
    SHOT("about_annotated", "The About page.", 3.9)
    P("**(a) What it shows and why.** Background for anyone who wants to know more: links (1), "
      "the dataset (2), the method in brief (3), the honest comparison with the original study "
      "(4) and the limitations (5).")
    P("**(b) How to use it.** Read top to bottom; the links open the GitHub repository and the "
      "report PDF.")
    P("**(c) The comparison table** lists the original study's results (85.8% for a "
      "meta-heuristic k-NN, 71.3% for their neural network, both from one split of 113 test "
      "readings) next to ours (averages over 25 test folds, with the range over single "
      "folds).")
    P("**(d) Behind the scenes.** The numbers come from the same results tables; the "
      "comparison rows come from a results table that quotes the paper with page numbers.")
    H2("(e) Likely viva questions")
    QA([("Why don't you claim to beat Yilmaz et al.?",
         "Their 85.8% comes from one split where test data helped tune the model; ours is an "
         "average over 25 clean folds, and our single folds range from {{accmin_pi_ft}}% to "
         "{{accmax_pi_ft}}%. The numbers are not comparable."),
        ("What is the biggest limitation?",
         "Unseen soils: accuracy falls to {{loso_min}}–{{loso_max}}%. A new soil needs new "
         "calibration readings."),
        ("What would you do next?",
         "More data over more heights and soils, tests on real embedded hardware, and "
         "combining the magnetic sensor with other sensors.")])

    # -------------------------------------------------------- demo cheat sheet
    D.page_break(doc)
    H1("Demo cheat sheet (2 minutes)")
    P("Open the app in a browser tab **before** the talk (the first load can take a few "
      "seconds). If the internet fails, run it locally: streamlit run app/streamlit_app.py.")
    D.table(doc, caps, ["Step", "Time", "Click", "Say"],
            [["1", "15 s", "Home", T("“These four numbers are read live from our results. "
                                     "Accuracy is a tie with the SVM, but look at confident "
                                     "accuracy and missed mines.”", "guide")],
             ["2", "15 s", "Single reading → Clear anti-tank",
              "“A strong signal: Mine, anti-tank, Confident.”"],
             ["3", "30 s", "Noisy case, then scroll to Why this prediction?",
              "“The same empty ground plus sensor noise now looks like a mine, so the model "
              "says Uncertain – inspect manually. The chart shows voltage pushed it most.”"],
             ["4", "45 s", "Minefield → Sweep, then Reveal mines",
              "“The detector sweeps the field live. Dark cells are likely mines, question "
              "marks are flagged readings. Revealed: red circles are the real mines. More "
              "false alarms than missed mines, on purpose.”"],
             ["5", "15 s", "Results",
              "“The Key takeaways box sums up why we deploy the physics-informed model.”"]],
            "Demo plan: five steps, about two minutes", [0.5, 0.6, 1.8, 3.6], font_size=10,
            center=False)
    H2("If something goes wrong")
    B(["**App is slow to start:** it is waking up on Streamlit Cloud; talk about the Home page "
       "while it loads.",
       "**No internet:** run the app locally or show the screenshots in this guide.",
       "**A question about a number:** the Results page and the viva notes have every number "
       "with its source."])
    return doc


def main():
    doc = build()
    problems = K.check_templates()
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    raw = K.BUILD / "_guide_draft.docx"
    doc.save(raw)
    K.finalize_docx(raw, K.OUT / "MineSense_App_Guide.docx", K.OUT / "MineSense_App_Guide.pdf")
    raw.unlink()
    print("wrote MineSense_App_Guide.docx and .pdf")


if __name__ == "__main__":
    main()
