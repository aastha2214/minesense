"""Rebuild every submission document in deliverables/ from results/.

    pip install python-docx python-pptx "qrcode[pil]" pymupdf   # plus LibreOffice installed
    python deliverables/build/build_all.py

Screenshots are taken separately (they need the app running and Playwright):
see screenshots.py. Each builder refuses to write its file if a template
contains a number that is not filled from results/ or a documented constant.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_guide  # noqa: E402
import build_report  # noqa: E402
import build_slides  # noqa: E402
import build_viva  # noqa: E402
import common as K  # noqa: E402

for step in (build_report.main, build_slides.main, build_viva.main, build_guide.main):
    K.TEMPLATES.clear()
    step()
