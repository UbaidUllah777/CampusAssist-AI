"""Streamlit entry point for CampusAssist AI."""

import streamlit as st

from src.ui import render_app

st.set_page_config(page_title="CampusAssist AI", layout="wide", initial_sidebar_state="collapsed")
render_app()
