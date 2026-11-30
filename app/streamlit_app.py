"""MineSense demo app.

    streamlit run app/streamlit_app.py

Pages: a home page with the key results, a single-reading classifier with an
uncertainty flag and an explanation, a minefield sweep simulation, the
cross-validated results, and an About page.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
st.set_page_config(page_title="MineSense", page_icon="🧭", layout="wide")
import views  # noqa: E402

views.PAGES.update(
    home=st.Page(views.home, title="Home", icon="🏠", default=True),
    single=st.Page(views.single_reading, title="Single reading", icon="📟"),
    minefield=st.Page(views.minefield, title="Minefield simulation", icon="🗺️"),
    results=st.Page(views.results, title="Results", icon="📊"),
    about=st.Page(views.about, title="About", icon="ℹ️"))
nav = st.navigation(list(views.PAGES.values()))
with st.spinner("Warming up the model…"):   # slow only on the first visit after a restart
    views.warm_up()
nav.run()
