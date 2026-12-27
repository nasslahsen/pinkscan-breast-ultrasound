"""PinkScan Streamlit entry point. Run with: uv run streamlit run app.py"""

import streamlit as st

from pinkscan.app.components import page_top, render
from pinkscan.app.state import dark_mode, t, toolbar
from pinkscan.app.theme import LOGO_PATH, apply_theme

st.set_page_config(
    page_title="PinkScan (research prototype)",
    page_icon=str(LOGO_PATH),
    layout="wide",
)
apply_theme(dark_mode())

page = st.navigation(
    [
        st.Page("pinkscan/app/pages/home.py", title=t("nav_home"), default=True),
        st.Page("pinkscan/app/pages/analyze.py", title=t("nav_analyze")),
        st.Page("pinkscan/app/pages/performance.py", title=t("nav_performance")),
        st.Page("pinkscan/app/pages/about.py", title=t("nav_about")),
    ],
    position="top",
)

toolbar()
render(page_top())
page.run()
