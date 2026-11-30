"""MineSense demo app.

    streamlit run app/streamlit_app.py

Pages: a home page with the key results, a single-reading classifier with an
uncertainty flag and an explanation, a minefield sweep simulation, the
cross-validated results, and an About page.
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = str(Path(__file__).resolve().parent)   # works from any working directory
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
st.set_page_config(page_title="MineSense", page_icon="🧭", layout="wide")
import minesense_pages as pages  # noqa: E402

pages.PAGES.update(
    home=st.Page(pages.home, title="Home", icon="🏠", default=True),
    single=st.Page(pages.single_reading, title="Single reading", icon="📟"),
    minefield=st.Page(pages.minefield, title="Minefield simulation", icon="🗺️"),
    results=st.Page(pages.results, title="Results", icon="📊"),
    about=st.Page(pages.about, title="About", icon="ℹ️"))
nav = st.navigation(list(pages.PAGES.values()))
with st.spinner("Warming up the model…"):   # slow only on the first visit after a restart
    pages.warm_up()
nav.run()
