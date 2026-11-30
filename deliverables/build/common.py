"""Shared helpers for the submission documents in deliverables/.

Every number in the documents comes from results/ through the same machinery
as the README and the IEEE report:
  * text is written as templates with {{key}} placeholders, filled from
    `minesense.numbers.build("md")` (the values behind README.md and the report);
  * tables reuse the report's own table generators (`minesense.numbers.tex_*`);
  * `check_templates()` refuses any numeral typed by hand into a template unless
    it is a documented constant (the same idea as `minesense.check_docs`).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesense import numbers as NUM  # noqa: E402
from minesense.check_docs import ALLOWED, numerals  # noqa: E402

BUILD = Path(__file__).resolve().parent
OUT = ROOT / "deliverables"
ASSETS = BUILD / "assets"
SCREENS = ASSETS / "screens"
FIGS = ROOT / "results" / "figures"

N = NUM.build("md")
LIVE_URL = "https://minesense.streamlit.app"
REPO_URL = "https://github.com/aastha2214/minesense"

TEAM = [("Aastha Kumari", "8026340002"), ("Monika", "8026340020"),
        ("Anubhav Kumar", "8026340006"), ("Kartikay Kaushal", "8026340012")]
TITLE = ("MineSense: Physics-Informed Deep Learning with Uncertainty Estimation "
         "for Landmine Detection and Classification")
COURSE = "PAI-104 Deep Learning"
GROUP = "Group 10"
DEPT = "Department of Computer Science and Engineering"
INST = "Thapar Institute of Engineering and Technology, Patiala"
DATE = "November 2026"

# ----------------------------------------------------------------------------- templates
TEMPLATES: list[tuple[str, str]] = []

# Numerals allowed in templates in addition to minesense.check_docs.ALLOWED:
EXTRA_ALLOWED: set[str] = {
    "30", "45", "120",     # target speaking times per slide and for the demo, in seconds
}


def T(text: str, source: str = "text") -> str:
    """Fill {{key}} placeholders from the results; remember the template for the check."""
    TEMPLATES.append((source, text))

    def sub(m):
        key = m.group(1)
        if key not in N:
            raise KeyError(f"no result value for placeholder {{{{{key}}}}} in {source}")
        return N[key]

    return re.sub(r"\{\{([A-Za-z0-9_ \-]+)\}\}", sub, text)


def check_templates() -> list[str]:
    """Numerals typed by hand into any template that are not allowed constants."""
    allowed = ALLOWED | EXTRA_ALLOWED
    problems = []
    for source, text in TEMPLATES:
        text = re.sub(r"\{\{[A-Za-z0-9_ \-]+\}\}", "", text)
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"\b(fig\d+_\w+|M14|PAI-104|INT8|FP32|ONNX\w*|L\d|cp\d+|H'|r'|x')\b", "", text)
        text = re.sub(r"\[\d+(?:\]?, ?\[?\d+)*\]", "", text)   # citation numbers [3], [4]
        text = re.sub(r"\b(Sections?|Chapters?|Figures?|Tables?|Appendix) [\dA-Z]+(\.\d+)?", "", text)
        for x in numerals(text):
            if x not in allowed:
                problems.append(f"{source}: hand-typed numeral '{x}' in: {text[:90]}...")
    return problems


# ---------------------------------------------------------------------------- references
REFS = {
    "yilmaz2018": 'C. Yilmaz, H. T. Kahraman, and S. Söyler, "Passive mine detection and '
                  'classification method based on hybrid model," *IEEE Access*, vol. 6, '
                  'pp. 47870–47888, 2018, doi: 10.1109/ACCESS.2018.2866538.',
    "uci": 'C. Yilmaz, H. T. Kahraman, and S. Söyler, "Land Mines," UCI Machine Learning '
           'Repository, 2018, doi: 10.24432/C54C8Z.',
    "daniels2004": 'D. J. Daniels, *Ground Penetrating Radar*, 2nd ed. London, U.K.: IEE, 2004.',
    "jackson1999": 'J. D. Jackson, *Classical Electrodynamics*, 3rd ed. New York, NY, USA: '
                   'Wiley, 1999.',
    "gorishniy2021": 'Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep '
                     'learning models for tabular data," in *Advances in Neural Information '
                     'Processing Systems*, vol. 34, 2021.',
    "vaswani2017": 'A. Vaswani *et al.*, "Attention is all you need," in *Advances in Neural '
                   'Information Processing Systems*, vol. 30, 2017.',
    "chen2016": 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in '
                '*Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, '
                'pp. 785–794, doi: 10.1145/2939672.2939785.',
    "cortes1995": 'C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, '
                  'vol. 20, pp. 273–297, 1995, doi: 10.1007/BF00994018.',
    "breiman2001": 'L. Breiman, "Random forests," *Machine Learning*, vol. 45, pp. 5–32, 2001, '
                   'doi: 10.1023/A:1010933404324.',
    "raissi2019": 'M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural '
                  'networks: A deep learning framework for solving forward and inverse problems '
                  'involving nonlinear partial differential equations," *Journal of '
                  'Computational Physics*, vol. 378, pp. 686–707, 2019, '
                  'doi: 10.1016/j.jcp.2018.10.045.',
    "karniadakis2021": 'G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and '
                       'L. Yang, "Physics-informed machine learning," *Nature Reviews Physics*, '
                       'vol. 3, pp. 422–440, 2021, doi: 10.1038/s42254-021-00314-5.',
    "gal2016": 'Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing '
               'model uncertainty in deep learning," in *Proc. 33rd Int. Conf. Machine '
               'Learning (ICML)*, vol. 48, 2016, pp. 1050–1059.',
    "guo2017": 'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern '
               'neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, vol. 70, '
               '2017, pp. 1321–1330.',
    "naeini2015": 'M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated '
                  'probabilities using Bayesian binning," in *Proc. 29th AAAI Conf. Artificial '
                  'Intelligence*, 2015.',
    "geifman2017": 'Y. Geifman and R. El-Yaniv, "Selective classification for deep neural '
                   'networks," in *Advances in Neural Information Processing Systems*, vol. 30, '
                   '2017.',
    "varma2006": 'S. Varma and R. Simon, "Bias in error estimation when using cross-validation '
                 'for model selection," *BMC Bioinformatics*, vol. 7, p. 91, 2006, '
                 'doi: 10.1186/1471-2105-7-91.',
    "nadeau2003": 'C. Nadeau and Y. Bengio, "Inference for the generalization error," '
                  '*Machine Learning*, vol. 52, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.',
    "bouckaert2004": 'R. R. Bouckaert and E. Frank, "Evaluating the replicability of '
                     'significance tests for comparing learning algorithms," in *Advances in '
                     'Knowledge Discovery and Data Mining (PAKDD 2004)*, LNCS vol. 3056. Berlin, '
                     'Germany: Springer, 2004, pp. 3–12, doi: 10.1007/978-3-540-24775-3_3.',
    "wilcoxon1945": 'F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics '
                    'Bulletin*, vol. 1, pp. 80–83, 1945, doi: 10.2307/3001968.',
    "mcnemar1947": 'Q. McNemar, "Note on the sampling error of the difference between '
                   'correlated proportions or percentages," *Psychometrika*, vol. 12, '
                   'pp. 153–157, 1947, doi: 10.1007/BF02295996.',
    "holm1979": 'S. Holm, "A simple sequentially rejective multiple test procedure," '
                '*Scandinavian Journal of Statistics*, vol. 6, pp. 65–70, 1979.',
    "akiba2019": 'T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A '
                 'next-generation hyperparameter optimization framework," in *Proc. 25th ACM '
                 'SIGKDD Int. Conf. Knowledge Discovery & Data Mining*, 2019, pp. 2623–2631, '
                 'doi: 10.1145/3292500.3330701.',
    "bergstra2011": 'J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for '
                    'hyper-parameter optimization," in *Advances in Neural Information '
                    'Processing Systems*, vol. 24, 2011.',
    "ioffe2015": 'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network '
                 'training by reducing internal covariate shift," in *Proc. 32nd Int. Conf. '
                 'Machine Learning (ICML)*, vol. 37, 2015, pp. 448–456.',
    "srivastava2014": 'N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. '
                      'Salakhutdinov, "Dropout: A simple way to prevent neural networks from '
                      'overfitting," *Journal of Machine Learning Research*, vol. 15, '
                      'pp. 1929–1958, 2014.',
    "loshchilov2019": 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," '
                      'in *Proc. Int. Conf. Learning Representations (ICLR)*, 2019.',
    "platt1999": 'J. C. Platt, "Probabilistic outputs for support vector machines and '
                 'comparisons to regularized likelihood methods," in *Advances in Large Margin '
                 'Classifiers*. Cambridge, MA, USA: MIT Press, 1999, pp. 61–74.',
    "pedregosa2011": 'F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," '
                     '*Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.',
    "paszke2019": 'A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep '
                  'learning library," in *Advances in Neural Information Processing Systems*, '
                  'vol. 32, 2019.',
    "lundberg2017": 'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model '
                    'predictions," in *Advances in Neural Information Processing Systems*, '
                    'vol. 30, 2017.',
    "shapley1953": 'L. S. Shapley, "A value for n-person games," in *Contributions to the Theory '
                   'of Games*, vol. II, H. W. Kuhn and A. W. Tucker, Eds. Princeton, NJ, USA: '
                   'Princeton Univ. Press, 1953, pp. 307–317.',
    "jacob2018": 'B. Jacob *et al.*, "Quantization and training of neural networks for '
                 'efficient integer-arithmetic-only inference," in *Proc. IEEE/CVF Conf. '
                 'Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 2704–2713.',
    "onnx": 'ONNX: Open Neural Network Exchange. [Online]. Available: https://onnx.ai',
    "onnxruntime": 'ONNX Runtime. [Online]. Available: https://onnxruntime.ai',
    "streamlit": 'Streamlit. [Online]. Available: https://streamlit.io',
}
CITED: list[str] = []


def cite(*keys: str) -> str:
    """IEEE citation numbers in order of first use: cite('a', 'b') -> '[3], [4]'."""
    out = []
    for k in keys:
        if k not in REFS:
            raise KeyError(f"unknown reference {k}")
        if k not in CITED:
            CITED.append(k)
        out.append(f"[{CITED.index(k) + 1}]")
    return ", ".join(out)


def C(text: str, source: str = "text") -> str:
    """T() plus citations written as <cite:key1,key2>."""
    text = re.sub(r"<cite:([a-z0-9_,]+)>", lambda m: cite(*m.group(1).split(",")), text)
    return T(text, source)


# --------------------------------------------------------------------------------- tables
def _clean_tex(cell: str) -> str:
    cell = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    cell = re.sub(r"\\cite\{([^}]*)\}", lambda m: cite(*m.group(1).split(",")), cell)
    cell = (cell.replace("$-$", "−").replace("$\\pm$", "±").replace("\\,\\%", "%")
            .replace("$k$", "k").replace("$V$", "V").replace("$H$", "H").replace("--", "–"))
    return cell.strip()


def report_table(name: str) -> list[list[str]]:
    """Rows of one of the IEEE report's generated tables, as plain text cells."""
    fn = getattr(NUM, f"tex_{name}")
    rows = []
    for line in fn(NUM.Fmt("md")).splitlines():
        line = line.strip()
        if not line or line.startswith("\\midrule"):
            continue
        rows.append([_clean_tex(c) or "–" for c in line.rstrip("\\").split("&")])
    return rows


# ----------------------------------------------------------------- LibreOffice conversion
SOFFICE = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
_MACRO = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE script:module PUBLIC "-//OpenOffice.org//DTD OfficeDocument 1.0//EN" "module.dtd">
<script:module xmlns:script="http://openoffice.org/2000/script" script:name="Module1" script:language="StarBasic">
Sub UpdateAndExport(src As String, outDocx As String, outPdf As String)
  Dim args(0) As New com.sun.star.beans.PropertyValue
  args(0).Name = &quot;Hidden&quot;
  args(0).Value = True
  doc = StarDesktop.loadComponentFromURL(ConvertToURL(src), &quot;_blank&quot;, 0, args())
  For pass = 1 To 3
    doc.getTextFields().refresh()
    idx = doc.getDocumentIndexes()
    For i = 0 To idx.getCount() - 1
      idx.getByIndex(i).update()
    Next i
    doc.refresh()
  Next pass
  Dim f(0) As New com.sun.star.beans.PropertyValue
  f(0).Name = &quot;FilterName&quot;
  f(0).Value = &quot;MS Word 2007 XML&quot;
  doc.storeToURL(ConvertToURL(outDocx), f())
  f(0).Value = &quot;writer_pdf_Export&quot;
  doc.storeToURL(ConvertToURL(outPdf), f())
  doc.close(True)
End Sub
</script:module>
"""


def finalize_docx(raw: Path, out_docx: Path, out_pdf: Path) -> None:
    """Open the draft in LibreOffice, update the table of contents, the lists of
    figures and tables and every field (page and caption numbers), then save the
    final .docx and export the PDF from that same document, so both match."""
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as prof:
        env = {"SAL_USE_VCLPLUGIN": "svp", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        prof_url = Path(prof).as_uri()
        # first start creates the profile (and its Standard Basic library)
        subprocess.run([SOFFICE, f"-env:UserInstallation={prof_url}", "--headless", "--terminate_after_init"],
                       env=env, capture_output=True, timeout=180)
        (Path(prof) / "user" / "basic" / "Standard" / "Module1.xba").write_text(_MACRO)
        macro = (f'macro:///Standard.Module1.UpdateAndExport("{raw.resolve()}",'
                 f'"{out_docx.resolve()}","{out_pdf.resolve()}")')
        subprocess.run([SOFFICE, f"-env:UserInstallation={prof_url}", "--headless", macro],
                       env=env, capture_output=True, timeout=600)
    if not out_pdf.exists() or not out_docx.exists():
        raise RuntimeError("LibreOffice did not produce the outputs")


def pptx_to_pdf(pptx: Path, outdir: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as prof:
        env = {"SAL_USE_VCLPLUGIN": "svp", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        subprocess.run([SOFFICE, f"-env:UserInstallation={Path(prof).as_uri()}", "--headless",
                        "--convert-to", "pdf", "--outdir", str(outdir), str(pptx)],
                       env=env, capture_output=True, timeout=600)
    return outdir / (pptx.stem + ".pdf")
