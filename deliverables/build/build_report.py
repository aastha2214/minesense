"""Build deliverables/MineSense_Project_Report.docx and .pdf.

    python deliverables/build/build_report.py

Text is written with {{key}} placeholders filled from results/ (see common.py);
tables come from the IEEE report's own generators. The document is built twice
so that cross-references ("Figure 7") know their numbers, then LibreOffice fills
the contents, lists of figures/tables and page numbers and exports the PDF.
"""
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import docx_kit as D  # noqa: E402
from common import C, FIGS, SCREENS  # noqa: E402


def build(known: dict):
    doc = D.new_document(body_font="Times New Roman", body_size=12, head_font="Arial")
    caps = D.Captions(known)
    R = caps.ref
    K.CITED.clear()

    def P(text, **kw):
        kw.setdefault("align", "justify")
        return D.para(doc, C(text, "report"), **kw)

    def B(items):
        D.bullets(doc, [C(i, "report") for i in items])

    def H1(text):
        doc.add_heading(text, 1)

    def H2(text):
        doc.add_heading(text, 2)

    def FIG(name, caption, width=6.2, label=None, folder=FIGS):
        D.figure(doc, caps, folder / f"{name}.png", C(caption, "report caption"), width, label)

    # ------------------------------------------------------------------ cover page
    sec = doc.sections[0]
    D.page_numbers(sec, show=False)
    for _ in range(3):
        D.para(doc, "")
    D.para(doc, "Project Report", align="center", size=14, color=D.GREY, space_after=18)
    D.para(doc, K.TITLE, align="center", size=20, bold=True, color=D.ACCENT, space_after=24)
    D.para(doc, f"{K.COURSE}", align="center", size=13, bold=True)
    D.para(doc, K.GROUP, align="center", size=13, space_after=48)
    D.para(doc, "Submitted by", align="center", size=12, color=D.GREY, space_after=4)
    t = doc.add_table(rows=len(K.TEAM) + 1, cols=2)
    t.alignment = 1
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Name", "Roll number"
    for i, (name, roll) in enumerate(K.TEAM, 1):
        t.rows[i].cells[0].text, t.rows[i].cells[1].text = name, roll
    for ri, row in enumerate(t.rows):
        for c in row.cells:
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in c.paragraphs[0].runs:
                r.font.size = Pt(12)
                r.bold = ri == 0
    D.para(doc, "")
    D.para(doc, "")
    D.para(doc, "Submitted to: ______________________________", align="center", size=12,
           space_after=72)
    D.para(doc, K.DEPT, align="center", size=12, bold=True, space_after=2)
    D.para(doc, K.INST, align="center", size=12, space_after=18)
    D.para(doc, K.DATE, align="center", size=12)

    # ------------------------------------------------------------------ front matter
    sec = D.new_section(doc)
    D.page_numbers(sec, fmt="lowerRoman", start=1)
    D.para(doc, "Certificate", style="Title", align="center")
    D.para(doc, "[Placeholder: to be completed by the course instructor or the department.]",
           align="center", color=D.GREY, space_after=18)
    D.para(doc, f"This is to certify that the project report entitled “{K.TITLE}”, submitted "
                f"by {', '.join(n for n, _ in K.TEAM[:-1])} and {K.TEAM[-1][0]} ({K.GROUP}) "
                f"for the course {K.COURSE}, is a record of work carried out by the group "
                "under my supervision.", align="justify")
    for line in ("", "", "Signature: ______________________", "Name: __________________________",
                 "Designation: ____________________", "Date: __________________________"):
        D.para(doc, line)
    D.page_break(doc)

    D.para(doc, "Declaration", style="Title", align="center")
    D.para(doc, f"We declare that this project report, “{K.TITLE}”, is our own work. All "
                "results reported here were produced by the code in our project repository, "
                "and all sources we used are cited in the references.", align="justify",
           space_after=24)
    dt = doc.add_table(rows=len(K.TEAM) + 1, cols=3)
    dt.style = "Table Grid"
    for i, h in enumerate(("Name", "Roll number", "Signature")):
        dt.rows[0].cells[i].text = h
        dt.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for i, (name, roll) in enumerate(K.TEAM, 1):
        dt.rows[i].cells[0].text, dt.rows[i].cells[1].text = name, roll
        dt.rows[i].height = Pt(30)
    D.para(doc, "")
    D.para(doc, "Date: ______________    Place: Patiala")
    D.page_break(doc)

    D.para(doc, "Acknowledgement", style="Title", align="center")
    P("We thank our course instructor for guidance throughout this project, and the "
      "Department of Computer Science and Engineering, Thapar Institute of Engineering and "
      "Technology, for the opportunity and facilities to carry it out. We are grateful to "
      "C. Yilmaz, H. T. Kahraman and S. Söyler for publishing the Land Mines dataset in the UCI "
      "Machine Learning Repository, and to the developers of the open-source libraries this "
      "work builds on, in particular PyTorch, scikit-learn, XGBoost, Optuna, SHAP, ONNX Runtime "
      "and Streamlit.")
    D.page_break(doc)

    D.para(doc, "Abstract", style="Title", align="center")
    P("Landmines left behind after conflicts kill and injure civilians for decades. We study "
      "whether deep learning can classify the readings of a passive magnetic-anomaly detector "
      "into *no mine* or one of four mine types, using only the sensor voltage, the sensor "
      "height and the soil type from the public UCI Land Mines dataset of {{rows}} readings "
      "<cite:uci>. We propose a physics-informed FT-Transformer (PI-FT) that adds features "
      "from the inverse-cube decay of a magnetic dipole field, a physics-consistency loss, a "
      "safety-weighted loss that penalises missed mines, and an *uncertain – inspect "
      "manually* flag based on predictive entropy.")
    P("Six neural variants and four classical baselines are compared under nested "
      "cross-validation (stratified 5-fold, 5 repetitions, Optuna tuning inside every training "
      "fold) with corrected significance tests. PI-FT reaches {{acc_pi_ft}} ± {{accsd_pi_ft}} "
      "accuracy and {{det_pi_ft}}% mine/no-mine detection accuracy, statistically tied with a "
      "tuned RBF support vector machine ({{acc_svm}} ± {{accsd_svm}}; corrected t-test "
      "p {{pt_pi_ft_vs_svm_accuracy}}) and significantly better than random forest, XGBoost and "
      "k-NN. Its advantages are in safety-relevant behaviour: when the half of the readings it "
      "is least sure about is referred to a human, it is correct on {{sel_pi_ft_mc_fifty}}% of "
      "the rest against {{sel_svm_mp_fifty}}% for the SVM, and under sensor noise it misses "
      "fewer mines ({{noise_pi_ft_half_miss}}% against {{noise_svm_half_miss}}%). The one-pass "
      "flag refers {{unc_pi_ft_sm_flagged_share}}% of readings to manual inspection. Physics "
      "features give small, non-significant gains, and no model transfers to an unseen soil "
      "(at most {{loso_max}}% accuracy). The model is exported to a {{edge_kb_int8}} KB INT8 "
      "ONNX file that classifies a reading in about {{lat_onnx_int8}} µs on one laptop CPU "
      "thread, and is demonstrated in a public Streamlit web app.")
    D.para(doc, "**Keywords:** landmine detection, physics-informed deep learning, "
                "FT-Transformer, uncertainty estimation, calibration, nested cross-validation, "
                "edge deployment", align="justify")
    D.page_break(doc)

    D.para(doc, "Table of Contents", style="Title")
    D.toc(doc, "contents")
    D.page_break(doc)
    D.para(doc, "List of Figures", style="Title")
    D.toc(doc, "Figure")
    D.para(doc, "")
    D.para(doc, "List of Tables", style="Title")
    D.toc(doc, "Table")

    # ------------------------------------------------------------------ main body
    sec = D.new_section(doc)
    D.page_numbers(sec, fmt="decimal", start=1)

    H1("1 Introduction")
    H2("1.1 Problem statement")
    P("Buried landmines remain a humanitarian hazard long after a conflict ends. A *passive* "
      "magnetic detector does not emit any signal: it measures how a ferromagnetic object "
      "distorts the Earth's magnetic field. The measured anomaly depends on the object, on "
      "the distance between the sensor and the object, and on the soil around it. Yilmaz et "
      "al. built such a detector around a fluxgate sensor and recorded readings for four mine "
      "types and for empty ground, at several sensor heights in six soils <cite:yilmaz2018>. "
      "The task studied in this project is: **given one reading (voltage V, sensor height H, "
      "soil type S), decide whether there is a mine and, if so, which of the four types it "
      "is.**")
    H2("1.2 Motivation")
    P("Three observations motivate the project. First, the published results on this dataset "
      "come from a single random split whose feature weights were tuned with test "
      "observations, so it is unclear how well any model really performs. Second, the physics "
      "of the sensor is known: the field of a magnetic dipole decays with the cube of the "
      "distance <cite:jackson1999>, which could help a model with only a few hundred training "
      "readings. Third, in demining the two possible errors are not equally bad: a missed "
      "mine can cost a life, while a false alarm costs a manual check. A useful model should "
      "therefore miss few mines and say when it is unsure.")
    H2("1.3 Objectives")
    B(["Build a deep learning classifier for the five classes that uses the physics of the "
       "sensor (physics-informed features and loss).",
       "Evaluate it fairly: nested cross-validation, tuned classical baselines, paired "
       "significance tests and a leakage check.",
       "Make it safe to use: a loss that penalises missed mines, calibrated probabilities and "
       "an *uncertain – inspect manually* flag; test robustness to sensor noise and to soils "
       "never seen in training.",
       "Explain its predictions with Shapley values.",
       "Deploy it: export a small ONNX/INT8 model and build an interactive web application."])
    H2("1.4 Contributions")
    B(["A physics-informed FT-Transformer (PI-FT) with inverse-cube features, a height-shift "
       "consistency loss and a safety-weighted loss.",
       "A rigorous comparison of six neural variants and four classical baselines with nested "
       "cross-validation and corrected statistical tests, reported with negative results as "
       "plainly as positive ones.",
       "Uncertainty, calibration, robustness, leave-one-soil-out, ablation and Shapley "
       "analyses.",
       "An ONNX/INT8 edge model and a public Streamlit application with a minefield "
       "simulation."])
    H2("1.5 Organisation of the report")
    P("Chapter 2 reviews related work, Chapter 3 describes the dataset, Chapter 4 the models, "
      "Chapter 5 the experimental protocol and Chapter 6 the results. Chapter 7 covers "
      "deployment and the web application, Chapter 8 discusses the findings and their "
      "limitations, and Chapter 9 concludes.")

    H1("2 Literature Review")
    H2("2.1 Sensors for landmine detection")
    P("Landmines are detected with several kinds of sensor. Electromagnetic induction metal "
      "detectors and ground-penetrating radar are active sensors that emit a signal and "
      "measure the response <cite:daniels2004>. Passive magnetometers instead measure the "
      "distortion that a ferromagnetic object causes in the Earth's magnetic field; they need "
      "no transmitter, but their signal is small, falls quickly with distance and depends on "
      "the soil <cite:yilmaz2018>.")
    H2("2.2 The original study: Yilmaz et al. (2018)")
    P("Yilmaz, Kahraman and Söyler designed a passive detector with a fluxgate sensor and "
      "collected the dataset used here <cite:yilmaz2018,uci>. They compared artificial neural "
      "networks with classical and meta-heuristic k-nearest-neighbour (k-NN) classifiers and "
      "reported 98.2% detection accuracy and 85.8% classification accuracy for a k-NN with a "
      "fuzzy distance metric (k = 4) whose feature weights were tuned by a meta-heuristic. An "
      "artificial neural network with the inputs V, H and S reached 71.3%. Their evaluation "
      "used **one random split with 113 test readings**, and the meta-heuristic's fitness was "
      "computed on “test observations” (p. 47877), which makes the reported figure "
      "optimistic. Their study is the main reference point for this project, and Section 6.11 "
      "compares the two protocols.")
    H2("2.3 Deep learning for tabular data")
    P("Small tabular datasets are a hard setting for deep learning. Gradient-boosted trees "
      "<cite:chen2016>, random forests <cite:breiman2001> and kernel methods such as support "
      "vector machines <cite:cortes1995> are strong baselines. The FT-Transformer of Gorishniy "
      "et al. <cite:gorishniy2021> embeds every input feature as a token and applies "
      "Transformer layers <cite:vaswani2017>; it was found to be a strong general-purpose "
      "neural model for tables, and it is the backbone of our best model.")
    H2("2.4 Physics-informed machine learning")
    P("Physics-informed neural networks add the residual of a governing equation to the "
      "training loss <cite:raissi2019>. More generally, physical knowledge can enter a model "
      "through its input features, its architecture or its loss <cite:karniadakis2021>. Here "
      "the governing relation is simple: the field of a magnetic dipole decays as 1/r³ with "
      "distance r <cite:jackson1999>. We use it both for features and for a consistency "
      "loss.")
    H2("2.5 Uncertainty and calibration")
    P("Monte Carlo (MC) dropout keeps dropout active at test time and averages several "
      "stochastic passes, which approximates Bayesian inference <cite:gal2016>. Modern "
      "networks are often over-confident; temperature scaling is a simple remedy "
      "<cite:guo2017>, and the expected calibration error (ECE) summarises calibration "
      "<cite:naeini2015>. Selective classification measures how well a model's confidence "
      "ranks its own predictions when the least confident ones are rejected "
      "<cite:geifman2017>, which is exactly the setting of our *inspect manually* flag.")
    H2("2.6 Evaluation methodology")
    P("When hyperparameters are tuned and evaluated on the same data, error estimates are "
      "biased; nested cross-validation avoids this <cite:varma2006>. Scores from repeated "
      "cross-validation are not independent because training sets overlap, so plain t-tests "
      "are too optimistic; the corrected repeated k-fold t-test accounts for this "
      "<cite:nadeau2003,bouckaert2004>. We also use the Wilcoxon signed-rank test "
      "<cite:wilcoxon1945>, McNemar's test <cite:mcnemar1947> and Holm's correction for "
      "multiple comparisons <cite:holm1979>.")
    H2("2.7 Explainability")
    P("Shapley values from cooperative game theory <cite:shapley1953> split a prediction "
      "fairly among the inputs. SHAP <cite:lundberg2017> made them a standard tool for "
      "explaining machine learning models. With only three inputs, Shapley values can be "
      "computed exactly rather than approximated.")
    H2("2.8 Research gap")
    P("No study on this dataset combines (i) an evaluation protocol that keeps test data out "
      "of all model and hyperparameter choices, (ii) physics-informed deep learning, (iii) "
      "explicit uncertainty with a referral option and (iv) a deployable model. This project "
      "addresses all four.")

    H1("3 Dataset and Exploratory Data Analysis")
    H2("3.1 Data source and variables")
    P("The UCI Land Mines dataset <cite:uci> contains {{rows}} readings with four columns "
      f"({R('tab:vars')} lists them). The voltage and the height are published already "
      "normalised; the files do not document how. The height takes 12 equally spaced levels "
      "between 0 and 1, which correspond to 0–20 cm.")
    D.table(doc, caps, ["Variable", "Meaning", "Values"],
            [["V", "Sensor output voltage (magnetic anomaly)", "normalised, at most 1"],
             ["H", "Height of the sensor above the ground", "12 levels from 0 to 1 (0–20 cm)"],
             ["S", "Soil type: dry or humid; sandy, humus or limy", "6 categories"],
             ["M", "Class: no mine or one of four mine types", "5 classes"]],
            C("Variables of the UCI Land Mines dataset.", "report caption"),
            [0.8, 3.4, 2.2], label="tab:vars", bold_first_col=True)
    H2("3.2 Class balance")
    P(f"The classes are almost balanced ({R('fig:balance')}): no mine"
      " ({{count_No mine}} readings), "
      "anti-tank ({{count_Anti-tank}}), anti-personnel ({{count_Anti-personnel}}), "
      "booby-trapped anti-personnel ({{count_Booby-trapped AP}}) and M14 anti-personnel "
      "({{count_M14 AP}}). Accuracy is therefore a meaningful headline metric, and we also "
      "report macro-F1.")
    FIG("fig01_class_balance", "Number of readings per class.", 4.2, "fig:balance")
    H2("3.3 Data audit")
    P("There are no missing values and no duplicated rows or feature vectors. The Kaggle copy "
      "we used equals the official UCI archive (maximum absolute difference "
      "{{kaggle_uci_diff}}). The data come from a designed experiment: of the {{grid_cells}} "
      "combinations of soil, height and class, {{grid_observed}} are observed exactly once and "
      "{{grid_missing}} are missing ({{ref_design}}). Every reading is therefore unique. This "
      "rules out leakage through duplicates, but it also means that every test reading is a "
      "combination never seen in training.".replace("{{ref_design}}", R("fig:design")))
    FIG("fig02_design_coverage", "Design coverage: readings per soil type and class (a) and "
        "per height and class (b). Almost every combination is observed exactly once.",
        6.2, "fig:design")
    H2("3.4 Voltage distribution")
    P(f"{R('fig:vdist')} shows that most voltages are low, with a spike at the sensor's "
      "upper limit. {{saturated_rows}} anti-tank readings sit at that limit (the sensor "
      "saturates close to a large mine). The empty-ground readings form a narrow band, while "
      "the three anti-personnel types overlap strongly.")
    FIG("fig03_voltage_distribution", "Voltage distribution over all readings (a) and by "
        "class (b).", 6.2, "fig:vdist")
    H2("3.5 The height law")
    P("In all {{series_negative_rho}} (class, soil) series the voltage decreases as the "
      "sensor is raised (negative Spearman rank correlation; below −0.8 in "
      "{{series_rho_below}} series, " + R("fig:trend") + "). On the unsaturated readings a "
      "model V = a + b/(H + d0)³, with a shared offset d0 and per-series a and b, explains "
      "R² = {{eda_r2_cube}} of the variance, against {{eda_r2_linear}} for a straight line in "
      "H. The fitted offset is d0 = {{eda_d0}} in normalised height units, larger than the "
      "whole height range; we return to this in Chapter 8. The class alone explains "
      "R² = {{r2_class}} of the variance of V, class and height {{r2_class_height}}, and "
      "class, height and soil {{r2_all}}.")
    FIG("fig05_voltage_vs_height_by_class", "Voltage against sensor height for each class "
        "(one line per soil). Signals decay with height; anti-tank mines saturate the sensor "
        "close to the ground, and the three anti-personnel types overlap.", 6.2, "fig:vh")
    FIG("fig07_height_trend", "Rank correlation (Spearman ρ) between voltage and height for "
        "every class and soil.", 5.2, "fig:trend")
    H2("3.6 Effect of the soil")
    P(f"{R('fig:soil')} plots the same curves per soil. The same mine gives a different "
      "voltage in each soil, and empty ground has its own soil-dependent background level, "
      "so the model must know the soil.")
    FIG("fig04_voltage_vs_height_by_soil", "Voltage against height in each of the six soils "
        "(one line per class).", 6.2, "fig:soil")
    H2("3.7 Implications for modelling")
    B(["The dataset is small ({{rows}} readings), so tuning must be done carefully and "
       "results will vary between test folds.",
       "Anti-tank mines are easy; the three anti-personnel types are hard to separate.",
       "Voltage decays with height roughly as an inverse cube, which motivates physics "
       "features based on r = H + d0.",
       "The soil sets a background level, which motivates a soil-corrected anomaly feature."])

    H1("4 Methodology")
    H2("4.1 Overview")
    P(f"{R('fig:arch')} shows the proposed model. The raw reading (V, H, S) passes through a "
      "physics feature layer, a feature tokenizer and Transformer blocks; the output is a "
      "probability for each of the five classes, and the entropy of that distribution drives "
      "the *uncertain – inspect manually* flag. Training combines cross-entropy with a safety "
      "penalty, a physics-consistency loss and input-noise augmentation.")
    FIG("fig00_architecture", "The physics-informed FT-Transformer (PI-FT) and its training "
        "objective.", 6.4, "fig:arch")
    H2("4.2 Physics-informed features")
    P("All neural models receive the raw (V, H) and the soil index; feature construction is "
      "part of the network, so the exported model needs no separate preprocessing. The "
      "physics feature layer computes an effective distance r = H + d0, where d0 is fitted "
      "on the training rows of each split by minimising the error of the inverse-cube model "
      "of Section 3.5 (saturated readings excluded), and a soil background b(S), the mean "
      "no-mine voltage of that soil in the training rows. It adds five features: log V, V·r³, "
      "V/r, the distance-compensated anomaly (V − b(S))·r³ and a saturation flag. All "
      "features are standardised with training statistics.")
    H2("4.3 Multilayer perceptron (MLP)")
    P("The MLP concatenates the features with a learned soil embedding and applies one to "
      "three blocks of a linear layer, batch normalisation <cite:ioffe2015>, ReLU and dropout "
      "<cite:srivastava2014>. Its size and regularisation are tuned.")
    H2("4.4 FT-Transformer")
    P("The FT-Transformer <cite:gorishniy2021> maps every numeric feature xᵢ to a token "
      "xᵢ·wᵢ + bᵢ, adds a token for the soil embedding and a [CLS] token, and applies one to "
      "three pre-norm Transformer blocks of multi-head self-attention and a feed-forward "
      "layer. The final [CLS] state is classified into the five classes. Variants marked "
      "“+ physics features” use the physics layer; “PI” (physics-informed) variants also use "
      "the consistency loss below.")
    H2("4.5 Physics-consistency loss")
    P("Each training reading is moved to a new height H′ = H + δ, with δ drawn uniformly from "
      "(−0.25, 0.25), and its anomaly is rescaled with the inverse-cube law: "
      "V′ = b + (V − b)·(r/r′)³. The model must predict the same class distribution for the "
      "moved reading as for the original; the loss is the KL divergence between the two "
      "(the original prediction is treated as a fixed target, and saturated readings are "
      "excluded). Its weight λp is tuned.")
    H2("4.6 Safety-weighted loss")
    P("The training objective is")
    D.para(doc, "L = CE + λs · (1/n) Σ over true mines of −log(1 − p₀(x)) + λp · KL(p(x) ‖ p(x′))",
           align="center", size=11.5)
    P("where CE is the cross-entropy and p₀ is the predicted probability of *no mine*. The "
      "second term is a cost-sensitive safety penalty that grows without bound as the model "
      "becomes confident that a real mine is empty ground. Its weight λs = 2 was fixed before "
      "any experiment and never tuned on test data; Section 6.8 shows the full trade-off "
      "between missed mines and false alarms for other values. Inputs are also augmented "
      "with Gaussian noise whose scale, a multiple of each input's training standard "
      "deviation, is tuned. Models are trained with AdamW <cite:loshchilov2019> and early "
      "stopping on the validation cross-entropy.")
    H2("4.7 Uncertainty: MC dropout and the inspection flag")
    P("MC dropout <cite:gal2016> averages 50 stochastic forward passes. A reading is flagged "
      "*uncertain – inspect manually* if the entropy of its predicted class distribution is "
      "above the 80th percentile of the entropy on the split's validation rows; the "
      "threshold is fixed before the test fold is seen, so about 20% of readings are "
      "referred to a human. Temperature scaling <cite:guo2017> is fitted on the same "
      "validation rows. Section 6.5 shows that one deterministic pass ranks readings as well "
      "as 50 MC-dropout passes, so the deployed model uses the one-pass entropy.")
    H2("4.8 Classical baselines")
    P("Four classical models serve as baselines: k-NN, an RBF support vector machine "
      "<cite:cortes1995> with Platt scaling <cite:platt1999>, a random forest "
      "<cite:breiman2001> and XGBoost <cite:chen2016>, implemented with scikit-learn "
      "<cite:pedregosa2011>. They receive the soil one-hot encoded and are tuned with exactly "
      "the same nested procedure as the neural models.")

    H1("5 Experimental Setup")
    H2("5.1 Nested cross-validation")
    P("The outer loop is stratified 5-fold cross-validation repeated with 5 seeds, giving 25 "
      "test folds of {{test_fold_min}}–{{test_fold_max}} readings. Every model sees identical "
      "splits, so all comparisons are paired. A stratified 15% of each outer training part is "
      "held out for early stopping (for example {{train_first}} training and {{val_first}} "
      "validation rows in the first split). The outer test fold is used once, only for "
      "scoring <cite:varma2006>.")
    H2("5.2 Hyperparameter tuning with Optuna")
    P("Inside every outer training part, Optuna <cite:akiba2019> with the TPE sampler "
      "<cite:bergstra2011> and median pruning maximises macro-F1 over 3 stratified inner "
      "folds: 40 trials for neural models and 60 for baselines. A first SVM search capped "
      "the regularisation parameter C at 10³ and the tuned values reached that cap; we "
      "widened the range to [10⁻², 10⁵] (median tuned C = {{svm_c_median}}) and report the "
      "wider search, which scored {{acc_svm}} against {{acc_svm_narrow}} for the narrow one.")
    H2("5.3 Seeds and reproducibility")
    P("All random seeds are fixed, so every result can be regenerated with the commands in "
      "Appendix A. Every number in this report is generated from the saved results files and "
      "checked automatically against them. Training runs on the CPU: for these small models "
      "it was faster than Apple's MPS GPU backend on the development laptop "
      "(FT-Transformer: {{dev_ft_cpu}} s against {{dev_ft_mps}} s per 100 epochs). The "
      "implementation uses PyTorch <cite:paszke2019>.")
    H2("5.4 Metrics")
    B(["**Accuracy** over the five classes, and **macro-F1** (the mean F1 over classes).",
       "**Detection accuracy**: mine against no mine, ignoring the mine type.",
       "**Mines missed**: the share of real mines predicted as *no mine* (the dangerous "
       "error).",
       "**False alarms**: the share of empty readings predicted as a mine.",
       "**ECE** for calibration, and accuracy at a given **coverage** (the share of readings "
       "decided automatically) for selective prediction."])
    H2("5.5 Statistical tests")
    P("In addition to the Wilcoxon signed-rank test <cite:wilcoxon1945> we report the "
      "corrected repeated k-fold t-test <cite:nadeau2003,bouckaert2004>, which inflates the "
      "variance by the ratio of test to training size to account for overlapping training "
      "sets, and the exact McNemar test <cite:mcnemar1947> within each seed. Families of "
      "comparisons are Holm-corrected <cite:holm1979>. We call a difference significant only "
      "if the corrected t-test gives p < 0.05.")
    H2("5.6 Leakage check")
    P("Re-running the SVM, PI-MLP and PI-FT with shuffled training labels gives "
      "{{perm_min}}–{{perm_max}}% mean accuracy, which is chance level for five classes. "
      "This confirms that no information from the test folds leaks into training.")

    H1("6 Results")
    H2("6.1 Main results")
    P(f"{R('tab:main')} summarises the nested cross-validation. The SVM has the highest mean "
      "accuracy ({{acc_svm}}) and the fewest false alarms; PI-FT is the best neural model "
      "({{acc_pi_ft}}). Their difference ({{diff_pi_ft_vs_svm_accuracy}} points) is not "
      f"significant ({R('tab:sig')}), while PI-FT is significantly more accurate than random "
      "forest, XGBoost and k-NN. All neural models miss fewer mines than every baseline "
      "({{miss_pi_ft}}% for PI-FT, {{miss_svm}}% for the SVM) at the cost of more false "
      "alarms ({{fa_pi_ft}}% against {{fa_svm}}%), as intended by the safety loss. Detection "
      "accuracy (mine against no mine) is {{det_pi_ft}}% for PI-FT and {{det_svm}}% for the "
      f"SVM. {R('fig:cv')} shows the spread over the 25 test folds.")
    D.table(doc, caps, ["Model", "Accuracy", "Macro F1", "Detection (%)", "Mines missed (%)",
                        "False alarms (%)"],
            K.report_table("main_table"),
            C("Nested-CV results (mean over 25 test folds; accuracy ± standard deviation). The "
              "first six rows are neural models, the last four classical baselines.",
              "report caption"),
            [2.3, 1.15, 0.8, 0.9, 0.9, 0.9], font_size=9.5, label="tab:main", highlight_rows=(0,))
    D.table(doc, caps, ["Baseline", "Metric", "Difference", "W/T/L", "Wilcoxon p",
                        "Corrected t p"],
            K.report_table("significance"),
            C("PI-FT minus each baseline, paired over 25 folds (difference in percentage "
              "points; W/T/L = folds where PI-FT is higher/tied/lower). Holm-corrected "
              "p-values.", "report caption"),
            [1.4, 1.2, 1.0, 0.9, 1.0, 1.1], font_size=9.5, label="tab:sig")
    FIG("fig08_nested_cv_results", "Per-fold accuracy and mine-missed rate for every model "
        "(dots: the 25 test folds; black: mean ± standard deviation). Neural models in blue.",
        6.2, "fig:cv")
    H2("6.2 Where the models make mistakes")
    P(f"{R('fig:cm')} shows the confusion matrices. Anti-tank mines and empty ground are "
      "recognised well. All models confuse the three anti-personnel types, whose signals "
      f"overlap ({R('fig:vh')}). For safety this matters less than it seems: confusing one "
      "anti-personnel type with another still raises an alarm.")
    FIG("fig10_confusion_matrices", "Row-normalised confusion matrices pooled over all test "
        "folds (%).", 6.4, "fig:cm")
    H2("6.3 Training behaviour")
    P(f"{R('fig:loss')} shows the training and validation loss of the six neural models. "
      "Validation loss flattens early and early stopping ends training well before the "
      "training loss stops falling, which is expected with so few readings.")
    FIG("fig11_loss_curves", "Training (blue) and validation (orange) cross-entropy per epoch "
        "for every split; thick lines are medians, the dashed line the median stopping epoch.",
        6.2, "fig:loss")
    H2("6.4 Robustness to sensor noise")
    P("Adding Gaussian noise to V and H at test time degrades every model "
      f"({R('fig:noise')}). Accuracy falls at similar rates for PI-FT and the SVM, but the SVM "
      "increasingly calls mines empty ground: at a noise level of 0.5 training standard "
      "deviations, PI-FT misses {{noise_pi_ft_half_miss}}% of mines and the SVM "
      "{{noise_svm_half_miss}}% (fewer misses in {{noiselosses_half_mine_missed}} of 25 folds; "
      "corrected p {{noisep_half_mine_missed}}, Holm-corrected over the 8 noise levels "
      "p {{noise_holm_half}}). The difference remains significant after this correction for "
      "every noise level from {{noise_holm_min_sigma}} upwards.")
    FIG("fig14_noise_robustness", "Accuracy (a) and mine-missed rate (b) under test-time "
        "Gaussian noise (mean over 25 folds, 5 noise draws each).", 6.4, "fig:noise")
    H2("6.5 Referral of uncertain readings")
    P("Ranking readings by confidence is where PI-FT differs most from the SVM "
      f"({R('fig:rc')}). When only the 50% most confident readings are decided automatically, "
      "PI-FT is correct on {{sel_pi_ft_mc_fifty}}% of them and the SVM on "
      "{{sel_svm_mp_fifty}}% ({{selwins_svm_acc_at_50}} wins and {{sellosses_svm_acc_at_50}} "
      "losses over 25 folds; Wilcoxon p {{selpw_svm_acc_at_50}}, corrected p "
      "{{selp_svm_acc_at_50}}). The conservative corrected test does not reach significance, "
      "so this is strong but not conclusive evidence.")
    P(f"{R('tab:unc')} reports the flag. With MC dropout, the 80th-percentile flag marks "
      "{{unc_pi_ft_mc_flagged_share}}% of readings; accuracy is "
      "{{unc_pi_ft_mc_accuracy_confident}}% on the rest and {{unc_pi_ft_mc_accuracy_flagged}}% "
      "on the flagged readings. A single deterministic pass ranks readings as well as 50 "
      "MC-dropout passes (area under the risk–coverage curve {{unc_pi_ft_sm_aurc}} against "
      "{{unc_pi_ft_mc_aurc}}), so the deployed model uses the one-pass entropy: it refers "
      "{{unc_pi_ft_sm_flagged_share}}% of readings, is right on "
      "{{unc_pi_ft_sm_accuracy_confident}}% of the rest, and only "
      "{{unc_pi_ft_sm_mine_missed_unflagged}}% of mines are missed without a flag.")
    FIG("fig13_risk_coverage", "Accuracy on the most confident readings as a function of "
        "coverage. The dashed line marks the deployed flag threshold.", 4.6, "fig:rc")
    D.table(doc, caps, ["Model", "ECE raw", "ECE temp. scaled", "ECE MC dropout",
                        "MC flag: acc. unflagged", "MC flag: acc. flagged",
                        "1-pass: acc. unflagged", "1-pass: mines missed unflagged"],
            K.report_table("uncertainty"),
            C("Calibration (ECE, lower is better) and the inspection flag (accuracies and "
              "missed mines in %). All flags refer about 20% of readings.", "report caption"),
            [1.45, 0.6, 0.7, 0.7, 0.75, 0.7, 0.75, 0.85], font_size=8.5, label="tab:unc")
    H2("6.6 Calibration")
    P(f"{R('fig:rel')} shows reliability diagrams. The raw PI-FT is reasonably calibrated "
      "(ECE {{ece_pi_ft}}; SVM {{ece_svm}}). Temperature scaling did not improve calibration "
      "for any neural model and made it slightly worse for most (PI-FT: {{ecets_pi_ft}}), "
      "because its temperature is fitted on few validation rows ({{val_first}} in the first "
      "split) that early stopping has already used. MC-dropout averaging improved ECE for "
      "the FT-Transformer models (PI-FT: {{ecemc_pi_ft}}).")
    FIG("fig12_reliability_diagrams", "Reliability diagrams pooled over all test folds; ECE is "
        "the mean over the five repetitions.", 6.4, "fig:rel")
    H2("6.7 Unseen soils")
    P("Leave-one-soil-out evaluation trains on five soils and tests on the sixth, with "
      f"hyperparameters tuned by an inner leave-one-soil-out loop ({R('tab:loso')}, "
      f"{R('fig:loso')}). No model generalises to a new soil: accuracy drops from the levels "
      "of the main experiment (column “Seen”) to {{loso_min}}–{{loso_max}}%. The best results "
      "come from an MLP that ignores the soil ({{losopct_mlp_none}}%) and from the SVM "
      "({{losopct_svm}}%); factorising soil into moisture and texture embeddings did not help. "
      "Dry humus is the hardest held-out soil ({{loso_dry_humus_min}}–{{loso_dry_humus_max}}% "
      "across models).")
    D.table(doc, caps, ["Model", "Accuracy", "Mines missed (%)", "Seen"],
            K.report_table("loso"),
            C("Leave-one-soil-out results (mean over held-out soils ± standard deviation over 5 "
              "refits). “Seen”: accuracy of the same model family in the main experiment, "
              "where every soil is seen in training.", "report caption"),
            [3.3, 1.3, 1.1, 0.8], font_size=9.5, label="tab:loso")
    FIG("fig09_leave_one_soil_out", "Accuracy on each held-out soil (mean of 5 seeds).", 6.2,
        "fig:loso")
    H2("6.8 Ablation study")
    P("Each component was removed in turn from PI-MLP and PI-FT, reusing the tuned "
      "hyperparameters of each split and retraining with the same seeds; removing an input "
      f"means replacing it with its training mean ({R('tab:ab')}, {R('fig:ab')}). The inputs "
      "dominate: without V accuracy collapses to about chance, and removing H or the soil "
      "changes the accuracy of PI-FT by {{ab_pi_ft_noh}} and {{ab_pi_ft_nosoil}} points. "
      "Removing the physics features ({{ab_pi_ft_nophysfeat}}), the physics loss "
      "({{ab_pi_ft_nophysloss}}) or both ({{ab_pi_ft_nophys}}) lowers accuracy slightly but "
      "not significantly. Dropout, noise augmentation and the soil embedding make no "
      "measurable difference. Removing batch normalisation improved PI-MLP by "
      "{{ab_pi_mlp_nobn}} points (Wilcoxon p {{abpw_pi_mlp_nobn}}, corrected "
      "p {{abp_pi_mlp_nobn}}), probably because batch statistics are noisy with so few "
      "training rows.")
    D.table(doc, caps, ["Removed component", "PI-MLP Δ", "PI-MLP p", "PI-FT Δ", "PI-FT p"],
            K.report_table("ablation"),
            C("Ablation: change in accuracy (percentage points) and corrected t-test p-value, "
              "paired over 25 folds.", "report caption"),
            [2.6, 0.9, 0.9, 0.9, 0.9], font_size=9.5, label="tab:ab")
    FIG("fig16_ablation", "Ablation: change in accuracy (a) and mine-missed rate (b) against "
        "the full model (mean over 25 folds ± standard error).", 6.2, "fig:ab")
    P(f"The safety weight trades missed mines against false alarms ({R('fig:safety')}): for "
      "PI-FT, λs = 0 gives {{sw_pi_ft_zero_miss}}% missed mines and {{sw_pi_ft_zero_fa}}% false "
      "alarms, λs = 2 gives {{sw_pi_ft_two_miss}}% and {{sw_pi_ft_two_fa}}%, and λs = 8 gives "
      "{{sw_pi_ft_eight_miss}}% and {{sw_pi_ft_eight_fa}}%, while accuracy changes little "
      "({{sw_pi_ft_zero_acc}} to {{sw_pi_ft_eight_acc}}). The weight is therefore an "
      "operating-point choice for the user, not a free improvement.")
    FIG("fig17_safety_tradeoff", "Missed mines against false alarms as the safety-loss weight "
        "λs varies.", 4.0, "fig:safety")
    H2("6.9 Shapley explanations")
    P("Exact Shapley values <cite:shapley1953,lundberg2017> (three inputs, so all 2³ = 8 "
      "combinations are evaluated) show that V carries {{shapv_pi_ft}}% of the total "
      "attribution for PI-FT, H {{shaph_pi_ft}}% and the soil {{shaps_pi_ft}}%; the SVM's "
      "attributions are similar ({{shapv_svm}}/{{shaph_svm}}/{{shaps_svm}}%). Relative to V, "
      "the soil carries much more weight for the three anti-personnel types than for "
      f"anti-tank mines, whose strong signals need little context ({R('fig:shapg')}). "
      f"Per-reading explanations ({R('fig:shapl')}) make individual failures visible: the "
      "missed mine shown is an anti-personnel reading whose low voltage pushes the model "
      "towards *no mine*. The web application computes the same exact Shapley values live "
      "for any reading (Section 7.3).")
    FIG("fig15_shap_global", "Global explanation: mean absolute Shapley value per input, "
        "stacked by class, and the effect of V on p(no mine).", 6.2, "fig:shapg")
    FIG("fig18_shap_local", "Three individual PI-FT predictions explained (dashed: average "
        "prediction; solid: this reading).", 6.2, "fig:shapl")
    H2("6.10 Contribution of the physics")
    P("Physics features plus the consistency loss raised accuracy by "
      "{{physgain_pi_mlp_vs_mlp}} points for the MLP (better in {{physbetter_pi_mlp_vs_mlp}} "
      "of 25 folds, worse in {{physworse_pi_mlp_vs_mlp}}) and by {{physgain_pi_ft_vs_ft}} "
      "points for the FT-Transformer ({{physbetter_pi_ft_vs_ft}} better, "
      "{{physworse_pi_ft_vs_ft}} worse). Neither gain is significant "
      "(p {{pt_pi_mlp_vs_mlp_accuracy}} and p {{pt_pi_ft_vs_ft_accuracy}}). The fitted offset "
      "d0 had a median of {{d0_median}} (range {{d0_min}}–{{d0_max}}) across splits: the "
      "effective distance is dominated by the offset, so over the measured heights the "
      "inverse-cube curve is close to a straight line and the physics features carry little "
      "information that a network cannot learn from H directly.")
    H2("6.11 Comparison with the original study")
    P(f"{R('tab:bench')} places our results next to those of Yilmaz et al. "
      "<cite:yilmaz2018>. The protocols differ: one split of 113 test readings, with test "
      "data used inside the meta-heuristic's fitness, against nested cross-validation over 25 "
      "test folds. Our single-fold accuracies span a wide range (for example "
      "{{accmin_pi_ft}}–{{accmax_pi_ft}}% for PI-FT), so a single small split can land far "
      "above or below the mean. We therefore do not claim to beat or to fall short of the "
      "published figures.")
    D.table(doc, caps, ["Model", "Protocol", "5-class accuracy [fold range]", "Detection"],
            K.report_table("benchmark"),
            C("Comparison with Yilmaz et al. (2018). Brackets: range over single test folds.",
              "report caption"),
            [2.3, 1.7, 1.6, 0.9], font_size=9.5, label="tab:bench")

    H1("7 Deployment")
    H2("7.1 The deployed model")
    P("The deployed PI-FT is the same tuning procedure applied to all {{rows}} readings "
      "(inner macro-F1 {{final_inner_f1}}; {{final_blocks}} Transformer blocks of width "
      "{{final_dtoken}}; {{edge_params}} parameters). Its inspection threshold is the entropy "
      "{{final_threshold}}, the 80th percentile on its validation rows.")
    H2("7.2 ONNX export and INT8 quantisation")
    P("The model, including the physics feature layer, is exported to ONNX <cite:onnx> and "
      "runs in ONNX Runtime <cite:onnxruntime>, so the application needs no PyTorch. The ONNX "
      "model matches PyTorch to {{parity_fp32}} in probability. Dynamic INT8 quantisation "
      "<cite:jacob2018> shrinks it to {{edge_kb_int8}} KB; it agrees with the full-precision "
      "model on {{parity_int8_agree}}% of 20,000 random in-range readings "
      f"({{{{parity_int8_flag}}}}% for the flag). {R('tab:edge')} gives sizes and speeds on "
      "one CPU thread of the development laptop; at this size quantisation saves memory but "
      "not time. These timings are not from an embedded board, so real-time use on handheld "
      "or drone hardware is plausible but remains to be measured.")
    D.table(doc, caps, ["Runtime", "Size (KB)", "One reading (µs)", "Readings per second"],
            K.report_table("edge"),
            C("Size and speed of the deployed model (one CPU thread, development laptop).",
              "report caption"),
            [2.2, 1.1, 1.4, 1.6], font_size=9.5, label="tab:edge")
    H2("7.3 The MineSense web application")
    P("The model is demonstrated in a Streamlit <cite:streamlit> web application, publicly "
      f"available at **{K.LIVE_URL}**. It has five pages:")
    B(["**Home**: a one-line description, four key results read from the results files, and "
       f"buttons to the other pages ({R('fig:app_home')}).",
       "**Single reading**: enter a voltage, height and soil (or click one of five examples) "
       "and see the predicted class, a *Confident* or *Uncertain – inspect manually* badge, "
       "the class probabilities and a “Why this prediction?” chart of exact Shapley values "
       f"({R('fig:app_single')}, {R('fig:app_why')}).",
       "**Minefield simulation**: a detector sweeps a simulated field with hidden mines and "
       f"mixed soils, and the map shows the model's live mine probability ({R('fig:app_mf')}). "
       "Its readings are synthetic, generated from the inverse-cube law fitted to the data "
       "(R² = {{sim_r2}} on unsaturated readings), so it is a demonstration, not an "
       "evaluation.",
       "**Results**: the key takeaways, the main table and theme-aware charts of noise "
       f"robustness, referral and unseen soils ({R('fig:app_res')}).",
       "**About**: dataset, method, the comparison with Yilmaz et al. and limitations."])
    P("The application loads the ONNX model once per server process and caches all tables. "
      "The Shapley explanation evaluates all 8 combinations of real and typical inputs in a "
      "single batch, so it adds only milliseconds. Automated tests check every page, every "
      "example verdict and that every number shown in the application matches the results "
      "files; the application was also tested on the Python version used by Streamlit Cloud.")
    FIG("home", "The Home page with the key results.", 6.2, "fig:app_home", folder=SCREENS)
    FIG("single_confident", "The Single reading page with the “Clear anti-tank” example "
        "loaded: verdict, Confident badge and class probabilities.", 5.6, "fig:app_single",
        folder=SCREENS)
    FIG("single_why", "“Why this prediction?”: exact Shapley values of voltage, height and "
        "soil for the predicted class.", 5.8, "fig:app_why", folder=SCREENS)
    FIG("minefield_after", "The Minefield simulation after a sweep, with the true mines "
        "revealed (red circles); “?” marks readings flagged for manual inspection.", 5.6,
        "fig:app_mf", folder=SCREENS)
    FIG("results_takeaways", "The Key takeaways box of the Results page; every number is read "
        "from the results files.", 6.0, "fig:app_res", folder=SCREENS)

    H1("8 Discussion and Limitations")
    H2("8.1 Deep learning against a tuned SVM")
    P("On {{rows}} readings with three inputs, a well-tuned kernel machine is as accurate as "
      "the best neural model. The neural model's advantages lie elsewhere: its confidence "
      "ranks readings better, it degrades more gracefully under noise with respect to missed "
      "mines, its objective encodes the unequal cost of errors, and it is a single "
      "differentiable pipeline that includes the physics and exports to a {{edge_kb_int8}} KB "
      "edge model. For a system in which a human checks uncertain readings, these are the "
      "properties that matter.")
    H2("8.2 Why the physics helped only a little")
    P("The inverse-cube model describes the data well (R² = {{eda_r2_cube}}), but the fitted "
      "offset is larger than the measured height range. Over 0–20 cm the curve is therefore "
      "close to a straight line, which a network can learn from H directly. A sensor sweep "
      "over a wider range of heights, or data in physical units, would test the idea more "
      "sharply.")
    H2("8.3 Limitations")
    B(["**Small dataset from one set-up.** {{rows}} readings, each (soil, height, class) "
       "combination observed once, so test readings are always new combinations and results "
       "vary between folds.",
       "**No transfer to unseen soils.** Accuracy falls to {{loso_min}}–{{loso_max}}% on a soil "
       "never seen in training; a new soil needs new calibration data.",
       "**Similar mines are confused.** The three anti-personnel types give overlapping "
       "signals.",
       "**More false alarms than the SVM.** This is the price of missing fewer mines.",
       "**Simulated demonstration.** The minefield readings are generated from the fitted "
       "law, not measured.",
       "**Laptop timings.** Speed was measured on a laptop CPU, not on an embedded detector."])

    H1("9 Conclusion and Future Work")
    H2("9.1 Conclusion")
    P("MineSense combines a physics-informed FT-Transformer, a safety-aware objective and an "
      "explicit uncertainty flag. Under nested cross-validation it is statistically tied with "
      "a tuned SVM in accuracy ({{acc_pi_ft}} against {{acc_svm}}), better than tree ensembles "
      "and k-NN, ranks its own confidence better ({{sel_pi_ft_mc_fifty}}% against "
      "{{sel_svm_mp_fifty}}% on the most confident half) and misses fewer mines under sensor "
      "noise. Its INT8 model is {{edge_kb_int8}} KB and runs in a public web application with "
      "live explanations. Physics-based features and loss help only slightly here, and "
      "transfer to new soils remains open. We hope the protocol, the honest negative results "
      "and the released pipeline make future comparisons on this dataset easier to trust.")
    H2("9.2 Future work")
    B(["Collect readings over a wider height range and in more soils, to test the physics "
       "features properly and to learn soil transfer.",
       "Measure latency and energy on real embedded hardware (a handheld detector or a "
       "drone).",
       "Combine the magnetic sensor with other sensors such as ground-penetrating radar.",
       "Learn the referral threshold from the cost of a manual check and the cost of a "
       "missed mine, instead of fixing it at the 80th percentile."])

    H1("References")
    for i, key in enumerate(K.CITED, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(28)
        p.paragraph_format.first_line_indent = Pt(-28)
        p.paragraph_format.space_after = Pt(4)
        D.add_runs(p, f"[{i}]\t{K.REFS[key]}", size=10.5)

    H1("Appendix A: Code and How to Run")
    P(f"**GitHub repository:** {K.REPO_URL}")
    P(f"**Live application:** {K.LIVE_URL}")
    P("The repository contains the full pipeline (src/minesense), the results tables and "
      "figures (results/), the IEEE-format report (report/), the Streamlit application "
      "(app/) and the tests (tests/). To run the application locally with Python 3.12:")
    for line in ("git clone https://github.com/aastha2214/minesense.git", "cd minesense",
                 "python3.12 -m venv .venv && source .venv/bin/activate",
                 "pip install -r app/requirements.txt",
                 "streamlit run app/streamlit_app.py"):
        D.para(doc, line, size=10, space_after=0).runs[0].font.name = "Courier New"
    D.para(doc, "")
    P("To reproduce every experiment (about an hour on a 10-core laptop), install the full "
      "requirements (pip install -r requirements.txt && pip install -e .) and run the "
      "pipeline modules in order: minesense.download, audit, eda, cv, loso, summary, "
      "evaluate, reliability, robustness, ablation, explain, final, export, then "
      "minesense.numbers and minesense.check_docs, which regenerate and verify every number "
      "in the documents. pytest runs the unit and application tests.")
    return doc, caps


def main():
    _, caps = build({})                       # first pass: learn figure/table numbers
    K.TEMPLATES.clear()
    doc, _ = build(caps.numbers)
    problems = K.check_templates()
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    raw = K.BUILD / "_report_draft.docx"
    doc.save(raw)
    out = K.OUT / "MineSense_Project_Report.docx"
    pdf = K.OUT / "MineSense_Project_Report.pdf"
    K.finalize_docx(raw, out, pdf)
    raw.unlink()
    print("wrote", out.name, "and", pdf.name)


if __name__ == "__main__":
    main()
