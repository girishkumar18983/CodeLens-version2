import os
import sys
import json
import hashlib
import datetime
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
import streamlit as st

load_dotenv(override=True)

# ── Constants ─────────────────────────────────────────────────────────────────
from auth import collection_prefix, local_user, load_history as load_user_history, save_history as save_user_history, save_profile, upsert_user
from subscription.service import measure_repository_source_bytes, sync_repository_usage, usage_summary
from refactoring.service import analyze_python, apply_approved_change, make_prompt, replace_selection, scoped_file, unified_preview, RefactoringError
from quality_dashboard.service import scan_repository

# ── Cached Resources (loaded ONCE per process) ────────────────────────────────
@st.cache_resource(show_spinner="Connecting to vector store...")
def get_qdrant_client():
    from vector_store.qdrant_store import get_shared_local_client
    return get_shared_local_client("data/qdrant_db")

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    from embeddings.embedder import CodeEmbedder
    return CodeEmbedder()

from ingestion.indexer import RepositoryIndexer, sanitize_collection_name
from retrieval.rag_pipeline import RAGPipeline
from vector_store.qdrant_store import QdrantStore

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CodeLens AI - Codebase Intelligence",
    page_icon="CL",
    layout="wide",
    initial_sidebar_state="expanded"
)

_client = get_qdrant_client()
_embedder = get_embedder()

# ══════════════════════════════════════════════════════════════════════════════
# CRISP MONOCHROME WHITE & NICHE BENTO GRID DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

:root {
  --bg-base: #f8fafc;
  --bg-surface: #ffffff;
  --border-subtle: #e2e8f0;
  --border-medium: #cbd5e1;
  --border-dark: #0f172a;
  --text-main: #0f172a;
  --text-secondary: #475569;
  --text-muted: #64748b;
  --accent-cyan: #0284c7;
  --accent-emerald: #16a34a;
  --accent-amber: #d97706;
  --accent-rose: #dc2626;
}

/* Global resets & typography */
*, html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
  box-sizing: border-box;
}

code, pre, .mono {
  font-family: 'JetBrains Mono', monospace !important;
}

/* Main background with subtle dot grid on crisp off-white canvas */
.stApp {
  background-color: var(--bg-base) !important;
  background-image: radial-gradient(#cbd5e1 0.85px, transparent 0.85px);
  background-size: 20px 20px;
  background-position: 10px 10px;
  color: var(--text-main) !important;
}

#MainMenu, footer, header {
  visibility: hidden;
}

.block-container {
  padding: 1.6rem 2.8rem 4rem !important;
  max-width: 1560px !important;
}

/* ── Clean White Sidebar ──────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background-color: #ffffff !important;
  border-right: 1px solid #e2e8f0 !important;
  box-shadow: 1px 0 10px rgba(0, 0, 0, 0.02) !important;
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 0.6rem;
}

[data-testid="stSidebar"] .block-container {
  padding: 0 0.8rem 2rem !important;
}

/* Sidebar navigation buttons */
[data-testid="stSidebar"] .stButton > button {
  background: transparent !important;
  color: #475569 !important;
  border: 1px solid transparent !important;
  border-radius: 8px !important;
  padding: 0.55rem 0.85rem !important;
  font-weight: 600 !important;
  font-size: 0.86rem !important;
  text-align: left !important;
  display: flex !important;
  align-items: center !important;
  gap: 0.5rem !important;
  transition: all 0.16s ease !important;
  margin-bottom: 0.25rem !important;
  box-shadow: none !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border-color: #e2e8f0 !important;
  transform: translateX(2px) !important;
}

/* Active navigation button highlight */
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button:focus:not(:hover) {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border-left: 3px solid #0f172a !important;
  border-color: #e2e8f0 !important;
  font-weight: 700 !important;
}
/* Override global white-text rule for sidebar active nav buttons */
[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[kind="primary"] span {
  color: #0f172a !important;
}

/* ── Primary Action Buttons & Form Submit Buttons ───────────────────────────── */
.stButton > button,
[data-testid="stFormSubmitButton"] > button,
button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primaryFormSubmit"],
button[data-testid="baseButton-primary"],
button[kind="primary"] {
  background: #0f172a !important;
  color: #ffffff !important;
  border: 1px solid #0f172a !important;
  border-radius: 8px !important;
  padding: 0.6rem 1.25rem !important;
  font-weight: 700 !important;
  font-size: 0.88rem !important;
  letter-spacing: -0.01em !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}

/* Force ALL text inside primary/submit buttons to be PURE WHITE */
.stButton > button *,
[data-testid="stFormSubmitButton"] > button *,
button[kind="primaryFormSubmit"] *,
button[data-testid="stBaseButton-primaryFormSubmit"] *,
button[data-testid="baseButton-primary"] *,
button[kind="primary"] * {
  color: #ffffff !important;
  font-weight: 700 !important;
}

/* Hover: lift + shadow animation only — colours stay the same */
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover,
button[kind="primaryFormSubmit"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[data-testid="baseButton-primary"]:hover,
button[kind="primary"]:hover {
  background: #0f172a !important;
  color: #ffffff !important;
  border-color: #0f172a !important;
  box-shadow: 0 8px 22px rgba(15, 23, 42, 0.26) !important;
  transform: translateY(-2px) scale(1.015) !important;
}
.stButton > button:hover *,
[data-testid="stFormSubmitButton"] > button:hover *,
button[kind="primaryFormSubmit"]:hover *,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover *,
button[data-testid="baseButton-primary"]:hover *,
button[kind="primary"]:hover * {
  color: #ffffff !important;
}

.stButton > button:active,
[data-testid="stFormSubmitButton"] > button:active {
  transform: translateY(0px) scale(1) !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1) !important;
}

/* Secondary button variation */
button[kind="secondary"],
button[data-testid="baseButton-secondary"],
button[data-testid="stBaseButton-secondary"] {
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  color: #0f172a !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}
button[kind="secondary"] *,
button[data-testid="baseButton-secondary"] *,
button[data-testid="stBaseButton-secondary"] * {
  color: #0f172a !important;
}
/* Hover: lift animation only — white bg & dark text stay */
button[kind="secondary"]:hover,
button[data-testid="baseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
  background: #ffffff !important;
  border-color: #94a3b8 !important;
  color: #0f172a !important;
  box-shadow: 0 7px 18px rgba(0, 0, 0, 0.11) !important;
  transform: translateY(-2px) scale(1.015) !important;
}
button[kind="secondary"]:hover *,
button[data-testid="baseButton-secondary"]:hover *,
button[data-testid="stBaseButton-secondary"]:hover * {
  color: #0f172a !important;
}

/* ── Modern Form Controls & Crisp White Inputs ────────────────────────────── */
.stTextInput input, .stTextArea textarea, .stNumberInput input {
  background: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 8px !important;
  padding: 0.62rem 0.95rem !important;
  font-size: 0.9rem !important;
  transition: all 0.15s ease !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) inset !important;
}

.stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
  border-color: #0f172a !important;
  box-shadow: 0 0 0 3px rgba(15, 23, 42, 0.08) !important;
  background: #ffffff !important;
}

.stTextInput input::placeholder, .stTextArea textarea::placeholder {
  color: #94a3b8 !important;
}

/* ── Selectbox & Model Chooser - Full White Theme with High Contrast ──────── */
div[data-testid="stSelectbox"],
div[data-testid="stSelectbox"] > div,
div[data-testid="stSelectbox"] > div > div,
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div {
  background-color: #ffffff !important;
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}

div[data-baseweb="select"] > div {
  border: 1px solid #cbd5e1 !important;
  border-radius: 8px !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}

div[data-baseweb="select"] * {
  color: #0f172a !important;
  fill: #0f172a !important;
}

/* The selected value label inside selectbox */
div[data-baseweb="select"] div[aria-selected],
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
  color: #0f172a !important;
  background: transparent !important;
  font-weight: 600 !important;
}

/* Dropdown menu list & popover */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[role="listbox"] {
  background-color: #ffffff !important;
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 8px !important;
  box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1) !important;
}

ul[role="listbox"] li,
li[role="option"] {
  background-color: #ffffff !important;
  color: #0f172a !important;
}

ul[role="listbox"] li:hover,
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
  background-color: #f1f5f9 !important;
  color: #0f172a !important;
}

label, [data-testid="stWidgetLabel"] p {
  color: #334155 !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em !important;
  margin-bottom: 0.35rem !important;
}

/* ── Bento Grid Core Architecture (White Theme) ───────────────────────────── */
.bento-card {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 1.25rem 1.45rem;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04), 0 1px 2px rgba(0, 0, 0, 0.02);
  transition: all 0.2s ease;
  position: relative;
  overflow: hidden;
}

.bento-card:hover {
  border-color: #cbd5e1;
  box-shadow: 0 6px 20px -2px rgba(0, 0, 0, 0.06), 0 2px 6px -1px rgba(0, 0, 0, 0.03);
  transform: translateY(-1.5px);
}

.bento-hero {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  padding: 2.2rem 2.6rem;
  position: relative;
  overflow: hidden;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
  margin-bottom: 1.6rem;
}

.bento-hero-title {
  font-size: clamp(2rem, 3.8vw, 2.8rem);
  font-weight: 800;
  color: #0f172a !important;
  letter-spacing: -0.04em;
  line-height: 1.15;
  margin: 0 0 0.6rem;
}

.bento-hero-title span {
  color: #64748b;
}

.bento-hero-sub {
  color: #64748b !important;
  font-size: 0.98rem;
  max-width: 650px;
  line-height: 1.6;
  margin: 0;
}

/* Niche Bento Metric Tiles */
.stat-tile {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 1.2rem 1.35rem;
  position: relative;
  overflow: hidden;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
  transition: all 0.2s ease;
  min-height: 120px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.stat-tile:hover {
  border-color: #cbd5e1;
  transform: translateY(-1.5px);
}

.stat-tile.hero-metric {
  border: 1px solid #cbd5e1;
  background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
}

.stat-tile-num {
  font-size: 2.25rem;
  font-weight: 800;
  color: #0f172a !important;
  letter-spacing: -0.05em;
  line-height: 1;
  font-family: 'Plus Jakarta Sans', sans-serif;
}

.stat-tile-num.cyan {
  color: #0284c7 !important;
}

.stat-tile-lbl {
  font-size: 0.72rem;
  font-weight: 700;
  color: #64748b !important;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  margin-top: 0.35rem;
}

.stat-tag {
  display: inline-flex;
  align-items: center;
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.18rem 0.55rem;
  border-radius: 6px;
  letter-spacing: 0.04em;
  font-family: 'JetBrains Mono', monospace;
  margin-top: 0.4rem;
}

.tag-cyan { background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; }
.tag-indigo { background: #f1f5f9; color: #0f172a; border: 1px solid #cbd5e1; }
.tag-emerald { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }
.tag-amber { background: #fef3c7; color: #b45309; border: 1px solid #fde68a; }

/* ── Section Titles & Badges ──────────────────────────────────────────────── */
.sec-title {
  font-size: 0.76rem;
  font-weight: 700;
  color: #475569 !important;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.9rem;
}

.sec-title::after {
  content: "";
  flex: 1;
  height: 1px;
  background: #e2e8f0;
}

.chip-pill {
  display: inline-flex;
  align-items: center;
  background: #f1f5f9;
  color: #334155 !important;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 0.2rem 0.55rem;
  font-size: 0.72rem;
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
}

/* ── Conversation & Reasoning Studio Styles ────────────────────────────────── */
.chat-q-box {
  background: #0f172a;
  color: #ffffff !important;
  border: 1px solid #1e293b;
  border-radius: 12px 12px 2px 12px;
  padding: 1.1rem 1.35rem;
  margin: 0.8rem 0 0.8rem 8%;
  font-size: 0.93rem;
  line-height: 1.6;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

.chat-a-box {
  background: #ffffff;
  color: #0f172a !important;
  border: 1px solid #e2e8f0;
  border-left: 3px solid #0f172a;
  border-radius: 2px 12px 12px 12px;
  padding: 1.25rem 1.45rem;
  margin: 0.6rem 8% 1.2rem 0;
  font-size: 0.92rem;
  line-height: 1.75;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
}

.chat-role-badge {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #94a3b8;
  margin-bottom: 0.5rem;
}

.source-item {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 0.75rem 1rem;
  margin: 0.45rem 0;
  transition: border-color 0.15s ease;
}

.source-item:hover {
  border-color: #cbd5e1;
}

.score-badge {
  display: inline-flex;
  align-items: center;
  background: #e0f2fe;
  color: #0369a1 !important;
  border: 1px solid #bae6fd;
  border-radius: 5px;
  padding: 0.15rem 0.45rem;
  font-size: 0.68rem;
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
}

/* ── Minimalist Status Dots (Pure CSS) ────────────────────────────────────── */
.dot-indicator {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  margin-right: 7px;
  vertical-align: middle;
}
.dot-indicator.green { background: #16a34a; }
.dot-indicator.indigo { background: #0f172a; }
.dot-indicator.red { background: #dc2626; }
.dot-indicator.amber { background: #d97706; }

/* ── Code Blocks & Expanders (White Theme) ────────────────────────────────── */
.stCodeBlock {
  border: 1px solid #e2e8f0 !important;
  border-radius: 8px !important;
  background: #f8fafc !important;
}

.stCodeBlock code {
  color: #0f172a !important;
}

[data-testid="stExpander"] {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 8px !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
}

[data-testid="stExpander"]:hover {
  border-color: #cbd5e1 !important;
}

[data-testid="stExpander"] summary span {
  color: #0f172a !important;
  font-weight: 600 !important;
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  background: #f1f5f9 !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 8px !important;
  padding: 0.25rem !important;
  gap: 0.35rem !important;
}

[data-testid="stTabs"] [data-baseweb="tab"] {
  border-radius: 6px !important;
  color: #64748b !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
  padding: 0.5rem 1rem !important;
}

[data-testid="stTabs"] [aria-selected="true"] {
  background: #ffffff !important;
  color: #0f172a !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
}

[data-testid="stAlert"] {
  border-radius: 8px !important;
  border: 1px solid #e2e8f0 !important;
  background: #f8fafc !important;
}

[data-testid="stProgressBar"] > div > div {
  background: #0f172a !important;
  border-radius: 999px !important;
}

body, .stApp, .block-container {
  color: #0f172a;
}

h1, h2, h3, h4 {
  color: #0f172a !important;
}

.stMarkdown p, .stMarkdown li {
  color: #0f172a;
}

/* Repo Name Badge in Knowledge Bank Vault - Black Box with Crisp White Text */
.repo-name-badge {
  display: inline-flex;
  align-items: center;
  background: #0f172a !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  font-size: 0.88rem !important;
  padding: 0.25rem 0.68rem !important;
  border-radius: 6px !important;
  letter-spacing: -0.01em !important;
}

.repo-name-badge * {
  color: #ffffff !important;
}

code {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border: 1px solid #e2e8f0 !important;
  padding: 0.12rem 0.4rem !important;
  border-radius: 5px !important;
  font-family: 'JetBrains Mono', monospace !important;
}

/* ── Responsive adjustments ──────────────────────────────────────────────── */
@media (max-width: 900px) {
  .block-container { padding: 1rem 1rem 3rem !important; }
  .bento-hero { padding: 1.6rem 1.4rem; }
  .chat-q-box { margin-left: 2%; }
  .chat-a-box { margin-right: 2%; }
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════
DEFAULT_DEMO_USER = {
    "email": "demo@codelens.ai",
    "name": "Demo Engineer",
    "role": "Lead Architect",
    "user_type": "demo",
    "is_guest": False,
}

def google_login_configured():
    try:
        return bool(st.secrets.get("auth", {}).get("client_id"))
    except Exception:
        return False

def get_user_initials(name_or_email):
    if not name_or_email:
        return "CL"
    parts = str(name_or_email).strip().split()
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    name = parts[0].split("@")[0]
    return name[:2].upper() if len(name) >= 2 else (name + "X")[:2].upper()


# Streamlit OIDC validates Google's response and maintains the login cookie.
if getattr(st.user, "is_logged_in", False):
    subject = st.user.get("sub")
    if subject:
        oidc_profile = upsert_user("google", subject, st.user.get("email", ""),
                                   st.user.get("name", "Google user"))
        previous = st.session_state.get("user") or {}
        if previous.get("id") != oidc_profile["id"]:
            st.session_state.clear()
        st.session_state.authenticated = True
        st.session_state.user = oidc_profile
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.user = None


# ══════════════════════════════════════════════════════════════════════════════
# DEMO LOGIN + GUEST ACCESS PORTAL (SHOWN WHEN NOT AUTHENTICATED)
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.get("authenticated", False):
    st.markdown("""
    <div style='margin-bottom: 1.8rem; text-align: left;'>
        <div style='display:inline-flex; align-items:center; gap:0.6rem; margin-bottom: 0.6rem;'>
            <div style='width: 36px; height: 36px; border-radius: 8px; background: #0f172a; color: #ffffff; display: flex; align-items: center; justify-content: center; font-size: 0.85rem; font-weight: 800; font-family: "JetBrains Mono", monospace;'>
                CL
            </div>
            <span style='font-size: 0.72rem; color: #64748b; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;'>CODELENS AI WORKBENCH</span>
        </div>
        <h1 style='font-size: 2.2rem; font-weight: 800; color: #0f172a; letter-spacing: -0.04em; margin: 0 0 0.4rem;'>
            Access Codebase Intelligence
        </h1>
        <p style='color: #64748b; font-size: 0.95rem; margin: 0;'>
            Sign in with Google, launch instant Demo access, or explore as Guest.
        </p>
    </div>
    """, unsafe_allow_html=True)

    auth_l, auth_r = st.columns([1.1, 1.3])

    with auth_l:
        st.markdown("<div class='sec-title'>Fast Instant Access</div>", unsafe_allow_html=True)

        # Demo Account Card
        st.markdown("""
        <div class='bento-card' style='margin-bottom: 1rem; border-left: 3px solid #0f172a;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <div style='font-weight: 800; font-size: 0.95rem; color: #0f172a;'>Demo Account</div>
                <span class='chip-pill' style='font-size:0.65rem;'>PRE-CONFIGURED</span>
            </div>
            <div style='font-size: 0.82rem; color: #475569; margin: 0.5rem 0 0.8rem; line-height: 1.6;'>
                Email: <code style='color:#0f172a;'>demo@codelens.ai</code><br>
                Role: <b>Lead Architect</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Instant Demo Sign In", key="btn_instant_demo", use_container_width=True):
            st.session_state.authenticated = True
            st.session_state.user = local_user("demo", DEFAULT_DEMO_USER["email"], DEFAULT_DEMO_USER["name"], DEFAULT_DEMO_USER["role"], "demo")
            st.rerun()

        st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

        # Guest Access Card
        st.markdown("""
        <div class='bento-card' style='margin-bottom: 1rem; border-left: 3px solid #64748b;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <div style='font-weight: 800; font-size: 0.95rem; color: #0f172a;'>Guest Access</div>
                <span class='chip-pill' style='font-size:0.65rem;'>SANDBOX</span>
            </div>
            <div style='font-size: 0.82rem; color: #475569; margin: 0.5rem 0 0.8rem; line-height: 1.6;'>
                Explore full codebase intelligence and RAG reasoning without persistent credentials.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Continue as Guest", key="btn_guest_access", use_container_width=True, type="secondary"):
            guest_id = st.session_state.setdefault("guest_id", uuid.uuid4().hex)
            guest_user = local_user(guest_id, "guest@codelens.ai", "Guest Explorer", "Guest Sandbox", "guest")
            st.session_state.authenticated = True
            st.session_state.user = guest_user
            st.rerun()

    with auth_r:
        st.markdown("<div class='sec-title'>Sign in securely with Google</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card'>", unsafe_allow_html=True)
        if google_login_configured():
            st.button("Continue with Google", use_container_width=True, on_click=st.login)
        else:
            st.info("Google sign-in needs the OAuth settings in .streamlit/secrets.toml. Guest and demo access remain available.")

        st.markdown("</div>", unsafe_allow_html=True)

    # Stop rendering the rest of the application until authenticated
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# HISTORY HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def save_history(h):
    save_user_history(st.session_state.user["id"], h)

def add_project(h, repo, coll, files, chunks, repository_path=None, source_fingerprint=None, source_stat_token=None, storage_bytes=0):
    entry = {
        "id": datetime.datetime.now().isoformat(),
        "repo": repo,
        "collection": coll,
        "files": files,
        "chunks": chunks,
        "repository_path": repository_path,
        "source_fingerprint": source_fingerprint,
        "source_stat_token": source_stat_token,
        "storage_bytes": storage_bytes,
        "date": datetime.datetime.now().strftime("%b %d, %Y %H:%M"),
        "ts": datetime.datetime.now().timestamp()
    }
    h["projects"] = [p for p in h["projects"] if p["collection"] != coll]
    h["projects"].insert(0, entry)
    h["projects"] = h["projects"][:30]
    save_history(h)

def add_qa(h, coll, question, answer):
    h["qa"].insert(0, {
        "id": datetime.datetime.now().isoformat(),
        "collection": coll,
        "question": question,
        "answer": answer,
        "date": datetime.datetime.now().strftime("%b %d %H:%M"),
        "ts": datetime.datetime.now().timestamp()
    })
    h["qa"] = h["qa"][:200]
    save_history(h)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE (AUTHENTICATED SESSION)
# ══════════════════════════════════════════════════════════════════════════════
PAGES = ["Dashboard", "Index", "Ask", "Search", "API Explorer", "Compare", "Onboard", "Debug", "Quality", "Health", "Refactor", "Reports", "Usage & Plans", "History", "Settings", "About"]

defaults = {
    "page": "Dashboard",
    "history": load_user_history(st.session_state.user["id"]),
    "chat": [],
    "collection": None,
    "dark_code": False,
    "top_k": 5,
    "nav_history": [],
    "_last_page": "Dashboard",
    "q_preset": ""
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

H = st.session_state.history
SS = st.session_state

if SS.page != SS._last_page:
    SS.nav_history.append(SS._last_page)
    SS.nav_history = SS.nav_history[-30:]
    SS._last_page = SS.page

def navigate_back():
    if SS.nav_history:
        previous_page = SS.nav_history.pop()
        SS.page = previous_page
        SS._last_page = previous_page


# ══════════════════════════════════════════════════════════════════════════════
# ENV / CONFIG
# ══════════════════════════════════════════════════════════════════════════════
GEMINI_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GROQ_KEY = os.getenv("GROQ_API_KEY") or ""
QDRANT_URL = os.getenv("QDRANT_URL", "local").strip()

has_gemini = bool(GEMINI_KEY)
has_groq = bool(GROQ_KEY)
is_local_q = QDRANT_URL.lower() in ("local", ":memory:", "") or "your-cluster-url" in QDRANT_URL

provider_opts = ["Gemini", "Groq"]

GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-2.5-pro"]
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"]

try:
    _store = QdrantStore(client=_client)
    _owner_prefix = collection_prefix(st.session_state.user["id"])
    COLLECTIONS = [name for name in _store.list_collections() if name.startswith(_owner_prefix)]
except Exception:
    COLLECTIONS = []


# ══════════════════════════════════════════════════════════════════════════════
# MINIMALIST MONOCHROME SIDEBAR WITH USER PROFILE BADGE
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # Clean Brand Block
    st.markdown("""
    <div style="padding: 1.1rem 0.6rem 0.75rem; border-bottom: 1px solid #e2e8f0;">
        <div style="display:flex; align-items:center; gap: 0.75rem;">
            <div style="width: 34px; height: 34px; border-radius: 8px; background: #0f172a; color: #ffffff; display: flex; align-items: center; justify-content: center; font-size: 0.82rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; letter-spacing: -0.05em;">
                CL
            </div>
            <div>
                <div style="font-size: 1.02rem; font-weight: 800; color: #0f172a; letter-spacing: -0.03em;">CodeLens AI</div>
                <div style="font-size: 0.65rem; color: #64748b; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;">AST &bull; RAG REASONING</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # User Profile Block
    curr_user = st.session_state.get("user") or {}
    u_name = curr_user.get("name", "Active User")
    u_email = curr_user.get("email", "user@codelens.ai")
    u_is_guest = curr_user.get("is_guest", False)
    u_is_demo = (curr_user.get("user_type") == "demo")
    u_badge = "DEMO USER" if u_is_demo else ("GUEST ACCESS" if u_is_guest else "SAVED PROFILE")
    u_initials = get_user_initials(u_name or u_email)

    st.markdown(f"""
    <div style="margin: 0.7rem 0.4rem 0.5rem; padding: 0.75rem 0.85rem; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 9px; display: flex; align-items: center; gap: 0.65rem;">
        <div style="width: 32px; height: 32px; border-radius: 8px; background: #0f172a; color: #ffffff; display: flex; align-items: center; justify-content: center; font-size: 0.75rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; flex-shrink: 0;">
            {u_initials}
        </div>
        <div style="overflow: hidden; flex: 1;">
            <div style="font-size: 0.82rem; font-weight: 700; color: #0f172a; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{u_name}</div>
            <div style="font-size: 0.68rem; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{u_email}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    prof_col1, prof_col2 = st.columns([1.2, 1])
    with prof_col1:
        st.markdown(f"<div style='padding-top:0.3rem;'><span class='chip-pill' style='font-size:0.62rem; padding:0.18rem 0.45rem;'>{u_badge}</span></div>", unsafe_allow_html=True)
    with prof_col2:
        if st.button("Sign Out", key="sb_btn_signout", use_container_width=True):
            if st.session_state.user.get("provider") == "google":
                st.logout()
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.clear()
            st.rerun()

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Navigation menu
    st.markdown("<div style='padding: 0.2rem 0.6rem 0.4rem; font-size: 0.68rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em;'>WORKBENCH</div>", unsafe_allow_html=True)
    for p in PAGES:
        is_active = (SS.page == p)
        btn_type = "primary" if is_active else "secondary"
        if st.button(p, key=f"nav_btn_{p}", use_container_width=True, type=btn_type):
            SS.page = p
            st.rerun()

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Active Collection HUD Card
    st.markdown("<div style='padding: 0.2rem 0.6rem 0.4rem; font-size: 0.68rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em; border-top: 1px solid #e2e8f0; padding-top: 0.8rem;'>ACTIVE KNOWLEDGE BASE</div>", unsafe_allow_html=True)
    if SS.collection:
        st.markdown(f"""
        <div style='margin: 0.2rem 0.4rem 0.5rem; padding: 0.8rem 0.95rem; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 9px;'>
            <div style='display:flex; align-items:center; justify-content:space-between; margin-bottom: 0.25rem;'>
                <span style='font-size: 0.65rem; color: #475569; font-weight: 700; letter-spacing: 0.08em;'>MOUNTED REPO</span>
                <span class='dot-indicator green'></span>
            </div>
            <div style='font-size: 0.85rem; color: #0f172a; font-family: "JetBrains Mono", monospace; font-weight: 700; word-break: break-all;'>
                {SS.collection}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='margin: 0.2rem 0.4rem 0.5rem; padding: 0.75rem 0.9rem; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; color: #64748b; font-size: 0.78rem;'>
            No repository mounted.<br><span style='color:#0f172a; font-weight:600;'>Index or switch below.</span>
        </div>
        """, unsafe_allow_html=True)

    # Collection switcher dropdown
    if COLLECTIONS:
        opts = ["-- Select / Switch Repository --"] + COLLECTIONS
        selected_idx = (opts.index(SS.collection) if SS.collection in opts else 0)
        picked = st.selectbox("Mount Collection", opts, index=selected_idx, label_visibility="collapsed", key="sb_coll_pick")
        if picked != "-- Select / Switch Repository --" and picked != SS.collection:
            SS.collection = picked
            SS.chat = []
            st.rerun()

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Live Engine Telemetry
    st.markdown("<div style='padding: 0.2rem 0.6rem 0.4rem; font-size: 0.68rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em; border-top: 1px solid #e2e8f0; padding-top: 0.8rem;'>ENGINE TELEMETRY</div>", unsafe_allow_html=True)
    def dot_html(status):
        return "<span class='dot-indicator green'></span>" if status else "<span class='dot-indicator red'></span>"

    st.markdown(f"""
    <div style='padding: 0.3rem 0.6rem; font-size: 0.78rem; color: #475569; line-height: 2;'>
        <div>{dot_html(has_gemini)} Gemini API <span style='float:right; color:#64748b; font-weight:600;'>{"READY" if has_gemini else "NO KEY"}</span></div>
        <div>{dot_html(has_groq)} Groq API <span style='float:right; color:#64748b; font-weight:600;'>{"READY" if has_groq else "OFFLINE"}</span></div>
        <div><span class='dot-indicator indigo'></span> Vector Store <span style='float:right; color:#0f172a; font-weight:600;'>{("Embedded" if is_local_q else "Cloud")}</span></div>
        <div><span class='dot-indicator green'></span> Repositories <span style='float:right; color:#0284c7; font-weight:600;'>{len(COLLECTIONS)} active</span></div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TOP COMMAND BAR & NICHE ASYMMETRIC HEADER
# ══════════════════════════════════════════════════════════════════════════════
page = SS.page

from subscription.service import FeatureUnavailable, require_feature
_premium_pages = {"Onboard": "onboarding", "Compare": "comparison", "Debug": "debug", "Refactor": "refactor"}
if page in _premium_pages:
    try:
        require_feature(SS.user["id"], _premium_pages[page])
    except FeatureUnavailable as exc:
        st.warning(str(exc))
        st.caption("Your repository data and current plan limits are available under Usage & Plans.")
        if st.button("View plans and usage", key="premium_page_upgrade"):
            SS.page = "Usage & Plans"
            st.rerun()
        st.stop()

top_c1, top_c2, top_c3 = st.columns([1.2, 5.8, 3])
with top_c1:
    if SS.nav_history and page != "Dashboard":
        if st.button("<- Back", key="top_nav_back", use_container_width=True):
            navigate_back()
            st.rerun()
with top_c2:
    st.markdown(f"""
    <div style='padding: 0.45rem 0; display:flex; align-items:center; gap: 0.6rem;'>
        <span style='color: #64748b; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;'>CODELENS</span>
        <span style='color: #cbd5e1;'>/</span>
        <span style='color: #0f172a; font-size: 0.75rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;'>{page}</span>
    </div>
    """, unsafe_allow_html=True)
with top_c3:
    if SS.collection:
        st.markdown(f"""
        <div style='text-align: right; padding: 0.35rem 0;'>
            <span class='chip-pill'>
                <span class='dot-indicator green' style='margin-right:4px;'></span>
                MOUNTED: {SS.collection}
            </span>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD (BENTO GRID ARCHITECTURE · WHITE THEME)
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    # ── Bento Hero Section: Asymmetric 5:3 Split ──────────────────────────────
    hero_l, hero_r = st.columns([5, 3])
    with hero_l:
        st.markdown("""
        <div class='bento-hero' style='margin-bottom:0; min-height: 220px; display:flex; flex-direction:column; justify-content:center;'>
            <div style='display:inline-flex; align-items:center; gap:0.4rem; background:#f1f5f9; border:1px solid #e2e8f0; border-radius:999px; padding:0.2rem 0.65rem; font-size:0.72rem; color:#475569; font-weight:700; margin-bottom:0.8rem; width:fit-content;'>
                <span class='dot-indicator green' style='margin:0;'></span> AST-AWARE CODE INTELLIGENCE
            </div>
            <div class='bento-hero-title'>
                Query Any Codebase.<br><span>Zero Hallucinations.</span>
            </div>
            <p class='bento-hero-sub'>
                Tree-sitter chunking, dense vector similarity, and LLM reasoning pipeline engineered for deep codebase exploration.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with hero_r:
        active_repo_label = SS.collection if SS.collection else "None Mounted"
        st.markdown(f"""
        <div class='bento-card' style='height: 100%; min-height: 220px; display: flex; flex-direction: column; justify-content: space-between;'>
            <div>
                <div class='sec-title'>Live Mission HUD</div>
                <div style='font-size: 0.85rem; color: #475569; line-height: 1.8;'>
                    <div style='display:flex; justify-content:space-between; border-bottom:1px solid #f1f5f9; padding-bottom:0.35rem;'>
                        <span>Active Collection:</span>
                        <span style='color:#0f172a; font-family:"JetBrains Mono",monospace; font-weight:700;'>{active_repo_label}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; padding:0.35rem 0; border-bottom:1px solid #f1f5f9;'>
                        <span>Vector Index Mode:</span>
                        <span style='color:#0284c7; font-weight:600;'>{("Local Embedded Qdrant" if is_local_q else "Qdrant Cloud Cluster")}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; padding-top:0.35rem;'>
                        <span>Embedding Model:</span>
                        <span style='color:#16a34a; font-weight:600;'>all-MiniLM-L6-v2</span>
                    </div>
                </div>
            </div>
            <div style='margin-top:0.8rem;'>
                <span class='chip-pill' style='width:100%; justify-content:center; padding: 0.35rem;'>
                    READY FOR REASONING TASKS
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)

    # ── Niche Bento Grid: Fibonacci Metric Tiles (2.4 : 1.3 : 1.3 : 1) ───────
    total_chunks = sum(p.get("chunks", 0) for p in H.get("projects", []))
    total_files = sum(p.get("files", 0) for p in H.get("projects", []))
    m1, m2, m3, m4 = st.columns([2.4, 1.3, 1.3, 1.0])

    with m1:
        st.markdown(f"""
        <div class='stat-tile hero-metric'>
            <div>
                <div class='stat-tile-num cyan'>{total_chunks:,}</div>
                <div class='stat-tile-lbl'>Indexed Code Chunks</div>
            </div>
            <div>
                <span class='stat-tag tag-cyan'>Dense Vectors ({total_files} files)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class='stat-tile'>
            <div>
                <div class='stat-tile-num'>{len(H.get("projects", []))}</div>
                <div class='stat-tile-lbl'>Repositories In Vault</div>
            </div>
            <div>
                <span class='stat-tag tag-indigo'>AST Parsed</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class='stat-tile'>
            <div>
                <div class='stat-tile-num'>{len(H.get("qa", []))}</div>
                <div class='stat-tile-lbl'>Inquiries Resolved</div>
            </div>
            <div>
                <span class='stat-tag tag-emerald'>RAG Verified</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class='stat-tile'>
            <div>
                <div class='stat-tile-num'>{len(COLLECTIONS)}</div>
                <div class='stat-tile-lbl'>Collections</div>
            </div>
            <div>
                <span class='stat-tag tag-amber'>Qdrant DB</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)

    # ── Quick Action Command Bar ──────────────────────────────────────────────
    st.markdown("<div class='sec-title'>Quick Command Launchpad</div>", unsafe_allow_html=True)
    act1, act2, act3, act4 = st.columns([1.5, 1.5, 1.5, 1.5])
    with act1:
        if st.button("Index New Repository", use_container_width=True):
            SS.page = "Index"
            st.rerun()
    with act2:
        if st.button("Launch Query Studio", use_container_width=True):
            SS.page = "Ask"
            st.rerun()
    with act3:
        if st.button("Inspect Audit History", use_container_width=True):
            SS.page = "History"
            st.rerun()
    with act4:
        if st.button("Configure Engine", use_container_width=True):
            SS.page = "Settings"
            st.rerun()

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Asymmetric Split Workbench: Repositories (5) & Telemetry Stream (3) ────
    wb_left, wb_right = st.columns([5, 3])

    with wb_left:
        st.markdown("<div class='sec-title'>Codebase Knowledge Vault</div>", unsafe_allow_html=True)
        if not H.get("projects"):
            st.markdown("""
            <div class='bento-card' style='text-align:center; padding: 2.8rem 1rem;'>
                <div style='color:#0f172a; font-weight:700;'>Knowledge Vault is currently empty</div>
                <div style='color:#64748b; font-size:0.82rem; margin-top:0.3rem;'>Index a GitHub repository or local codebase to populate semantic vectors.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for proj in H["projects"][:5]:
                repo_name = proj["repo"].rstrip("/").split("/")[-1] if "/" in proj["repo"] else Path(proj["repo"]).name
                is_active = (SS.collection == proj["collection"])
                card_border = "border: 1px solid #0f172a; background: #ffffff;" if is_active else ""

                c_info, c_btn = st.columns([4.2, 1.2])
                with c_info:
                    st.markdown(f"""
                    <div class='bento-card' style='padding: 0.95rem 1.2rem; margin-bottom: 0.6rem; {card_border}'>
                        <div style='display:flex; align-items:center; justify-content:space-between;'>
                            <div class='repo-name-badge'>
                                {repo_name}
                            </div>
                            <span class='chip-pill'>{proj["collection"]}</span>
                        </div>
                        <div style='font-size: 0.76rem; color: #64748b; margin-top: 0.45rem; display:flex; gap:0.9rem;'>
                            <span>{proj["files"]} files</span>
                            <span>{proj["chunks"]} chunks</span>
                            <span>{proj["date"]}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c_btn:
                    st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)
                    btn_label = "Mounted" if is_active else "Mount & Ask"
                    if st.button(btn_label, key=f"dash_load_{proj['id']}", use_container_width=True, disabled=is_active):
                        SS.collection = proj["collection"]
                        SS.chat = []
                        SS.page = "Ask"
                        st.rerun()

    with wb_right:
        st.markdown("<div class='sec-title'>Live Intelligence Stream</div>", unsafe_allow_html=True)
        if not H.get("qa"):
            st.markdown("""
            <div class='bento-card' style='text-align:center; padding: 2.8rem 1rem;'>
                <div style='color:#0f172a; font-weight:700;'>No recent inquiries</div>
                <div style='color:#64748b; font-size:0.82rem; margin-top:0.3rem;'>Launch Query Studio to ask architectural questions.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for qa in H["qa"][:5]:
                q_text = qa["question"][:65] + ("..." if len(qa["question"]) > 65 else "")
                st.markdown(f"""
                <div class='bento-card' style='padding: 0.8rem 1rem; margin-bottom: 0.55rem;'>
                    <div style='font-size: 0.82rem; color: #0f172a; font-weight: 600; line-height: 1.4;'>
                        "{q_text}"
                    </div>
                    <div style='font-size: 0.7rem; color: #64748b; margin-top: 0.35rem; display:flex; justify-content:space-between;'>
                        <span style='color: #0f172a; font-family:"JetBrains Mono",monospace; font-weight:600;'>{qa.get("collection","")}</span>
                        <span>{qa.get("date","")}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# INDEX (INGESTION REACTOR · ASYMMETRIC WORKBENCH)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Index":
    st.markdown("""
    <div style='margin-bottom: 1.4rem;'>
        <h2 style='color:#0f172a; font-size:1.8rem; font-weight:800; letter-spacing:-0.03em; margin:0;'>
            Repository Ingestion Reactor
        </h2>
        <div style='color:#64748b; font-size:0.88rem; margin-top:0.25rem;'>
            Clone, filter, AST-chunk, embed, and upload source code into dense Qdrant vector spaces.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Asymmetric Ingestion Layout: Left Ingestion Deck (5.5) / Right Vault (4.5)
    idx_col1, idx_col2 = st.columns([5.5, 4.5])

    with idx_col1:
        st.markdown("<div class='sec-title'>Reactor Controls</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card'>", unsafe_allow_html=True)

        repo_input = st.text_input(
            "Source Repository URL or Local Directory Path",
            placeholder="https://github.com/fastapi/fastapi  or  /path/to/project",
            help="Supports GitHub URLs (cloned via GitPython) and local folders."
        )

        auto_name = ""
        if repo_input.strip():
            stem = Path(repo_input.rstrip("/\\")).stem
            auto_name = sanitize_collection_name(f"{stem}_codebase")

        col_name = st.text_input(
            "Target Vector Collection Name",
            value=auto_name,
            placeholder="auto-generated identifier",
            help="Alphanumeric, underscores, and hyphens only."
        )

        opt_c1, opt_c2 = st.columns([3, 2])
        with opt_c1:
            recreate = st.checkbox("Overwrite if collection exists", value=False)
        with opt_c2:
            st.markdown("<div style='height:0.1rem'></div>", unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        go_btn = st.button("Initialize and Index Repository", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if go_btn:
            if not repo_input.strip():
                st.warning("Please specify a valid repository URL or local directory path.")
            else:
                target = _owner_prefix + sanitize_collection_name(col_name.strip() or auto_name or "codebase")
                bar = st.progress(0, text="Initializing clone and AST engine...")
                try:
                    bar.progress(15, text="Cloning and scanning filesystem...")
                    for existing_project in H.get("projects", []):
                        existing_path = Path(existing_project.get("repository_path") or "")
                        existing_bytes = existing_project.get("storage_bytes", 0)
                        if not existing_bytes:
                            existing_bytes = measure_repository_source_bytes(existing_path)
                        sync_repository_usage(SS.user["id"], existing_project["collection"], existing_bytes)
                    indexer = RepositoryIndexer(collection_name=target, client=_client, user_id=SS.user["id"])
                    bar.progress(35, text="Parsing AST grammar and segmenting code chunks...")
                    result = indexer.index_repository(repo_input.strip(), recreate_collection=recreate)
                    bar.progress(80, text="Generating embeddings and pushing to Qdrant...")
                    SS.collection = target
                    SS.chat = []
                    add_project(H, repo_input.strip(), target, result["files"], result["chunks"],
                                result["repository_path"], result.get("source_fingerprint"), result.get("source_stat_token"),
                                result.get("storage_bytes", 0))
                    bar.progress(100, text="Knowledge Ingestion Complete!")

                    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
                    st.success(f"Indexed {target}: {result.get('updated_chunks', result['chunks'])} new or changed chunks, {result.get('removed_chunks', 0)} stale chunks removed.")

                    # Ingestion Telemetry Bento
                    st.markdown(f"""
                    <div style='display:grid; grid-template-columns: 1fr 1fr 1.5fr; gap: 10px; margin: 0.8rem 0;'>
                        <div class='stat-tile' style='padding:0.9rem;'>
                            <div class='stat-tile-num' style='font-size:1.6rem;'>{result["files"]}</div>
                            <div class='stat-tile-lbl'>Files Scanned</div>
                        </div>
                        <div class='stat-tile' style='padding:0.9rem;'>
                            <div class='stat-tile-num cyan' style='font-size:1.6rem;'>{result.get("updated_chunks", result["chunks"])}</div>
                            <div class='stat-tile-lbl'>Chunks Embedded</div>
                        </div>
                        <div class='stat-tile' style='padding:0.9rem;'>
                            <div style='font-family:"JetBrains Mono",monospace; font-weight:700; color:#0f172a; font-size:0.95rem; word-break:break-all;'>{target}</div>
                            <div class='stat-tile-lbl'>Active Target</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if result["chunks"] == 0:
                        st.warning("0 chunks indexed: Verify repo contains supported source files (.py, .js, .ts, .md, .go, etc.).")

                    if st.button("Open in Query Studio ->", key="jump_to_ask"):
                        SS.page = "Ask"
                        st.rerun()

                except Exception as e:
                    bar.empty()
                    import traceback
                    st.error(f"Ingestion failed: {e}")
                    with st.expander("Diagnostic Traceback"):
                        st.code(traceback.format_exc())

    with idx_col2:
        st.markdown("<div class='sec-title'>Knowledge Bank Vault</div>", unsafe_allow_html=True)
        if not H.get("projects"):
            st.markdown("""
            <div class='bento-card' style='text-align:center; padding: 3rem 1rem;'>
                <div style='color:#64748b; font-size:0.88rem;'>No previously indexed repositories found.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for proj in H["projects"][:8]:
                repo_short = proj["repo"].rstrip("/").split("/")[-1] if "/" in proj["repo"] else Path(proj["repo"]).name
                is_active = (SS.collection == proj["collection"])
                border_style = "border-color: #0f172a; background: #ffffff;" if is_active else ""

                st.markdown(f"""
                <div class='bento-card' style='padding: 0.9rem 1.1rem; margin-bottom: 0.6rem; {border_style}'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div class='repo-name-badge'>
                            {repo_short}
                        </div>
                        <span class='chip-pill'>{proj["collection"]}</span>
                    </div>
                    <div style='font-size:0.75rem; color:#64748b; margin-top:0.45rem;'>
                        {proj["files"]} files &bull; {proj["chunks"]} chunks &bull; {proj["date"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if not is_active:
                    if st.button("Mount & Query", key=f"idx_load_{proj['id']}", use_container_width=True):
                        SS.collection = proj["collection"]
                        SS.chat = []
                        SS.page = "Ask"
                        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ASK (QUERY & REASONING STUDIO · ASYMMETRIC IDE HUD)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Ask":
    # ── Top Control HUD Strip: Asymmetric 4-Part Toolbar ──────────────────────
    ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([2.5, 2.2, 1.3, 1.2])

    with ctrl_c1:
        provider = st.selectbox("AI Model", ["Gemini", "Groq"], index=0, key="ask_provider", label_visibility="collapsed")
    with ctrl_c2:
        models = GEMINI_MODELS if provider == "Gemini" else GROQ_MODELS
        default_m = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite") if provider == "Gemini" else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        idx = models.index(default_m) if default_m in models else 0
        model = st.selectbox("Model", models, index=idx, key="ask_model", label_visibility="collapsed")
    with ctrl_c3:
        top_k = st.number_input("Top-K Snippets", min_value=1, max_value=20, value=SS.top_k, key="ask_top_k", label_visibility="collapsed")
    with ctrl_c4:
        if st.button("Clear Session", use_container_width=True):
            SS.chat = []
            st.rerun()

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # ── Asymmetric IDE Layout: Left Context Inspector (1) : Right Canvas (2.8) ─
    ask_left, ask_right = st.columns([1.0, 2.8])

    with ask_left:
        st.markdown("<div class='sec-title'>Context Inspector</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='bento-card' style='padding: 1rem 1.15rem; margin-bottom: 0.9rem;'>
            <div style='font-size: 0.68rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;'>Active Knowledge Base</div>
            <div style='font-size: 0.92rem; color: #0f172a; font-family:"JetBrains Mono",monospace; font-weight: 700; margin-top: 0.25rem; word-break:break-all;'>
                {SS.collection if SS.collection else "None Mounted"}
            </div>
            <div style='margin-top: 0.8rem; font-size: 0.76rem; color: #475569; line-height: 1.8;'>
                <div>Engine: <span style='color:#0f172a; font-weight:700;'>{provider} ({model})</span></div>
                <div>Retriever: <span style='color:#0284c7; font-weight:700;'>K={top_k} vectors</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick Prompt Inspiration Chips
        st.markdown("<div class='sec-title'>Prompt Inspiration</div>", unsafe_allow_html=True)
        preset_prompts = [
            ("System Architecture", "Explain the high-level architecture and component flow."),
            ("Authentication and Security", "How does authentication, auth middleware, and token validation work?"),
            ("Performance Hotspots", "Identify computational bottlenecks or optimization points."),
            ("Test Coverage and Mocks", "How are unit tests structured and how are external dependencies mocked?"),
            ("Data Flow and Pipeline", "Trace the end-to-end data ingestion and vector indexing pipeline.")
        ]
        for label, p_text in preset_prompts:
            if st.button(label, key=f"pchip_{label}", use_container_width=True):
                SS.q_preset = p_text
                st.rerun()

    with ask_right:
        if not SS.collection:
            st.markdown("""
            <div class='bento-card' style='text-align:center; padding: 4rem 1.5rem;'>
                <div style='font-size: 1.15rem; font-weight: 800; color: #0f172a;'>No Repository Mounted</div>
                <div style='color: #64748b; font-size: 0.88rem; max-width: 440px; margin: 0.5rem auto 1.4rem;'>
                    Mount an existing collection from the sidebar, or navigate to Index to ingest a new codebase.
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Go to Ingestion Reactor", use_container_width=True):
                SS.page = "Index"
                st.rerun()
        else:
            # Welcome banner if empty chat
            if not SS.chat:
                st.markdown(f"""
                <div class='bento-card' style='padding: 1.8rem 2rem; margin-bottom: 1.2rem; border-left: 3px solid #0f172a;'>
                    <div style='font-size: 1.1rem; font-weight: 800; color: #0f172a;'>Querying {SS.collection}</div>
                    <div style='color: #64748b; font-size: 0.88rem; margin-top: 0.4rem;'>
                        Ask targeted questions about architecture, functions, logic, dependencies, or edge cases.
                        Every answer retrieves verified code snippets with exact line citations.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Chat Message Stream
            for msg in SS.chat:
                if msg["role"] == "user":
                    st.markdown(f"""
                    <div class='chat-q-box'>
                        <div class='chat-role-badge'>DEVELOPER INQUIRY</div>
                        {msg['content']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='chat-a-box'>
                        <div class='chat-role-badge'>CODELENS REASONING ENGINE</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown(msg['content'])

                    if msg.get("sources"):
                        with st.expander(f"Verified Source Citations ({len(msg['sources'])} snippets)"):
                            for s in msg["sources"]:
                                score = f"{s.get('score', 0):.3f}" if isinstance(s.get("score"), (int, float)) else "--"
                                fpath = s.get('file_path', 'unknown')
                                st.markdown(f"""
                                <div class='source-item'>
                                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                                        <div>
                                            <span class='chip-pill'>{fpath}</span>
                                            <span style='color: #64748b; font-size: 0.75rem; margin-left: 0.4rem;'>
                                                {s.get('type','snippet')} &bull; {s.get('name','')} &bull; L{s.get('start_line','?')}--{s.get('end_line','?')}
                                            </span>
                                        </div>
                                        <span class='score-badge'>Score: {score}</span>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                if s.get("content"):
                                    ext = Path(fpath).suffix.lstrip(".")
                                    st.code(s["content"], language=ext or "python")

            # Input Console Form
            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            with st.form("ask_form", clear_on_submit=False):
                preset_val = SS.q_preset
                q_text = st.text_input(
                    "Query Input",
                    value=preset_val,
                    placeholder="E.g., How does the token refresher work? / Explain the index_repository pipeline.",
                    label_visibility="collapsed"
                )

                f_c1, f_c2 = st.columns([5, 1])
                with f_c1:
                    st.caption("Press Enter or click Submit to run hybrid semantic and keyword retrieval, then generate a cited answer.")
                with f_c2:
                    submitted = st.form_submit_button("Ask ->", use_container_width=True)

            if submitted and q_text.strip():
                SS.q_preset = ""  # reset preset
                key_needed = "GEMINI_API_KEY" if provider == "Gemini" else "GROQ_API_KEY"
                has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) if provider == "Gemini" else bool(os.getenv("GROQ_API_KEY"))
                if not has_key:
                    st.error(f"Missing {provider} API key: Please add `{key_needed}` in your `.env` file.")
                else:
                    with st.spinner(f"Retrieving context and generating answer with {provider}..."):
                        try:
                            rag = RAGPipeline(
                                collection_name=SS.collection,
                                model=model,
                                provider=provider.lower(),
                                client=_client,
                                user_id=SS.user["id"],
                            )
                            res = rag.answer(question=q_text, top_k=int(top_k))
                            SS.top_k = int(top_k)
                            SS.chat.append({"role": "user", "content": q_text})
                            SS.chat.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})
                            add_qa(H, SS.collection, q_text, res["answer"])
                            st.rerun()
                        except Exception as e:
                            st.error(f"{provider} API request failed: {e}")
                            with st.expander("Details"):
                                import traceback
                                st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
# STATIC API EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "API Explorer":
    from api_explorer.service import scan_api_repository

    st.markdown("## API Explorer")
    st.caption("Static route and schema discovery. FastAPI, Flask, and Express patterns are recognized; dynamic route construction and runtime behavior may not be visible statically.")
    projects = []
    for project_item in H.get("projects", []):
        candidate = Path(project_item.get("repository_path") or project_item.get("repo", ""))
        if not candidate.is_dir():
            repo_name = Path(project_item.get("repo", "").rstrip("/")).name.removesuffix(".git")
            fallback = PROJECT_ROOT / "data" / "repositories" / repo_name
            candidate = fallback if fallback.is_dir() else candidate
        if candidate.is_dir():
            projects.append((project_item, candidate.resolve()))
    if not projects:
        st.info("Index a repository first to browse its local API source.")
    else:
        project_labels = {f"{item['repo']} · {item['collection']}": (item, root) for item, root in projects}
        selected_project = st.selectbox("Repository", list(project_labels), key="api_explorer_project")
        project, repo_root = project_labels[selected_project]
        if st.button("Scan API routes and schemas", type="primary", key="api_explorer_scan"):
            with st.spinner("Parsing source files for route declarations, schemas, and dependencies..."):
                try:
                    st.session_state["api_explorer_report"] = {
                        "collection": project["collection"],
                        "report": scan_api_repository(repo_root),
                    }
                except Exception as exc:
                    st.error(f"API scan failed: {exc}")

        saved_api = st.session_state.get("api_explorer_report")
        report = saved_api["report"] if saved_api and saved_api["collection"] == project["collection"] else None
        if report:
            frameworks = ", ".join(report["frameworks"]) or "No supported framework detected"
            st.caption(f"Detected frameworks: {frameworks} · Static analysis · {report['files_scanned']} source files scanned")
            if report["skipped_files"]:
                st.warning(f"Skipped {len(report['skipped_files'])} files because of size or scan limits.")
            if report["parse_errors"]:
                with st.expander(f"Files that could not be parsed ({len(report['parse_errors'])})"):
                    st.dataframe(report["parse_errors"], use_container_width=True, hide_index=True)

            method_options = sorted({route["method"] for route in report["routes"]})
            control_cols = st.columns([2, 1, 1])
            with control_cols[0]:
                api_search = st.text_input("Search path, operation, parameter, schema, or dependency", key="api_explorer_search")
            with control_cols[1]:
                selected_methods = st.multiselect("HTTP methods", method_options, default=method_options, key="api_explorer_methods")
            with control_cols[2]:
                auth_filter = st.selectbox("Authentication", ["All", "Required", "Not detected"], key="api_explorer_auth")

            lowered_search = api_search.strip().lower()
            routes = []
            for route in report["routes"]:
                if selected_methods and route["method"] not in selected_methods:
                    continue
                if auth_filter == "Required" and not route["authentication_required"]:
                    continue
                if auth_filter == "Not detected" and route["authentication_required"]:
                    continue
                haystack = " ".join([
                    route["framework"], route["method"], route["path"], route["name"], route["file_path"],
                    " ".join(f"{item['name']} {item['type']} {item['location']}" for item in route["parameters"]),
                    " ".join(item["name"] for item in route["request_models"] + route["response_models"]),
                    " ".join(route["dependencies"]), " ".join(route["dependency_modules"]),
                    route.get("response_model") or "", str(route.get("status_code") or ""),
                ]).lower()
                if lowered_search and lowered_search not in haystack:
                    continue
                routes.append(route)

            st.markdown(f"### Endpoints ({len(routes)} of {report['route_count']})")
            if not routes:
                st.info("No endpoints match these filters. Try another search or rescan the repository.")
            for route in routes:
                security = "Auth detected" if route["authentication_required"] else "No auth dependency detected"
                with st.expander(f"{route['method']} {route['path']} · {route['file_path']}:{route['line']} · {security}"):
                    st.markdown(f"**Operation:** `{route['name'] or 'anonymous handler'}` · **Framework:** {route['framework']} · **Status:** {route.get('status_code') or 'not statically known'}")
                    st.markdown(f"**Authentication:** {'Required dependency detected' if route['authentication_required'] else 'No recognized authentication dependency detected'}")
                    if route["parameters"]:
                        st.markdown("**Parameters**")
                        st.dataframe(route["parameters"], use_container_width=True, hide_index=True)
                    else:
                        st.caption("No parameters detected statically.")
                    for schema_group, label in ((route["request_models"], "Request schemas"),
                                                (route["response_models"], "Response schemas")):
                        if schema_group:
                            st.markdown(f"**{label}**")
                            for schema in schema_group:
                                st.markdown(f"`{schema['name']}` — {schema['file_path']}:{schema['line']}")
                                if schema["fields"]:
                                    st.dataframe(schema["fields"], use_container_width=True, hide_index=True)
                    if route.get("response_model"):
                        st.markdown(f"**Declared response:** `{route['response_model']}`")
                    if route["dependencies"]:
                        st.markdown("**Route dependencies**")
                        st.write(", ".join(route["dependencies"]))
                    if route["dependency_modules"]:
                        st.caption("Imported dependency modules: " + ", ".join(route["dependency_modules"]))
                    if route["dependency_links"]:
                        st.markdown("**Dependency links**")
                        st.dataframe(route["dependency_links"], use_container_width=True, hide_index=True)

            with st.expander(f"Schemas and request models ({len(report['models'])})"):
                for schema in report["models"]:
                    st.markdown(f"**{schema['name']}** · {schema['file_path']}:{schema['line']}")
                    if schema["fields"]:
                        st.dataframe(schema["fields"], use_container_width=True, hide_index=True)
            if not report["routes"]:
                st.info("No supported static route declarations were detected in this repository.")


# ══════════════════════════════════════════════════════════════════════════════
# AI REPOSITORY ONBOARDING ASSISTANT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Onboard":
    from ingestion.fingerprint import repository_snapshot, repository_stat_token
    from onboarding.service import build_onboarding_guide

    st.markdown("## AI Repository Onboarding Assistant")
    st.caption("Get a cited project overview, folder guide, entry points, execution flow, and setup steps. Guides are cached against repository source changes.")
    projects = []
    for project_item in H.get("projects", []):
        candidate = Path(project_item.get("repository_path") or project_item.get("repo", ""))
        if not candidate.is_dir():
            repo_name = Path(project_item.get("repo", "").rstrip("/")).name.removesuffix(".git")
            fallback = PROJECT_ROOT / "data" / "repositories" / repo_name
            candidate = fallback if fallback.is_dir() else candidate
        if candidate.is_dir():
            projects.append((project_item, candidate.resolve()))

    if not projects:
        st.info("Index a repository first to create an onboarding guide.")
    else:
        project_labels = {f"{item['repo']} · {item['collection']}": (item, root) for item, root in projects}
        selected_project = st.selectbox("Repository", list(project_labels), key="onboard_project")
        project, repo_root = project_labels[selected_project]
        H.setdefault("onboarding_cache", {})
        cached = H["onboarding_cache"].get(project["collection"])
        try:
            stat_token, source_file_count = repository_stat_token(repo_root)
            if cached and cached.get("stat_token") == stat_token and cached.get("fingerprint"):
                snapshot = {"fingerprint": cached["fingerprint"], "stat_token": stat_token, "complete": True}
            else:
                snapshot = repository_snapshot(repo_root)
        except Exception as exc:
            snapshot = {"fingerprint": None, "stat_token": None, "complete": False}
            st.error(f"Could not inspect repository files: {exc}")

        indexed_fingerprint = project.get("source_fingerprint")
        stale_index = bool(indexed_fingerprint and snapshot["fingerprint"] and indexed_fingerprint != snapshot["fingerprint"])
        if stale_index:
            st.warning("Relevant source or setup files changed since this repository was indexed. Reindex it before generating a guide so its citations match the current files.")
            if st.button("Go to repository indexing", key="onboard_reindex"):
                SS.page = "Index"
                st.rerun()
        elif not snapshot["complete"]:
            st.warning("The repository is too large or some files could not be read, so CodeLens cannot verify the guide cache safely.")
        elif not indexed_fingerprint:
            st.info("This index predates source fingerprints. Reindex once to verify that its stored code matches the current checkout.")

        guide = None
        if (not stale_index and snapshot["complete"] and cached
                and cached.get("fingerprint") == snapshot["fingerprint"]):
            guide = cached.get("guide")
            if cached.get("stat_token") != snapshot["stat_token"]:
                cached["stat_token"] = snapshot["stat_token"]
                H["onboarding_cache"][project["collection"]] = cached
                save_history(H)
            st.caption(f"Using cached guide · generated {cached.get('generated_at', 'previously')}")

        if not guide and not stale_index and snapshot["complete"]:
            provider = st.selectbox("Guide generation model", ["Gemini", "Groq"], key="onboard_provider")
            models = GEMINI_MODELS if provider == "Gemini" else GROQ_MODELS
            default_model = os.getenv("GEMINI_MODEL", GEMINI_MODELS[0]) if provider == "Gemini" else os.getenv("GROQ_MODEL", GROQ_MODELS[0])
            model = st.selectbox("Model", models, index=models.index(default_model) if default_model in models else 0, key="onboard_model")
            if st.button("Generate onboarding guide", type="primary", key="onboard_generate"):
                key_available = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) if provider == "Gemini" else bool(os.getenv("GROQ_API_KEY"))
                if not key_available:
                    st.error(f"Configure the {provider} API key in `.env` before generating the guide.")
                else:
                    with st.spinner("Gathering indexed code evidence and preparing the project guide..."):
                        try:
                            pipeline = RAGPipeline(collection_name=project["collection"], model=model,
                                                   provider=provider.lower(), client=_client,
                                                   user_id=SS.user["id"])
                            guide = build_onboarding_guide(pipeline, repo_root)
                            if guide:
                                cache_entry = {
                                    "fingerprint": snapshot["fingerprint"],
                                    "stat_token": snapshot["stat_token"],
                                    "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "model": f"{provider} · {model}",
                                    "guide": guide,
                                }
                                H["onboarding_cache"][project["collection"]] = cache_entry
                                save_history(H)
                        except Exception as exc:
                            st.error(f"Could not generate the onboarding guide: {exc}")

        if guide:
            st.markdown("### Project overview")
            st.write(guide.get("project_overview", {}).get("text", ""))
            st.caption("Evidence: " + ", ".join(guide.get("project_overview", {}).get("evidence", [])))
            guide_tabs = st.tabs(["Folder structure", "Entry points", "Execution flow", "Setup"])
            with guide_tabs[0]:
                st.code("\n".join(guide.get("folder_tree", [])), language="text")
                for item in guide.get("folders", []):
                    st.markdown(f"**{item.get('path', '')}** — {item.get('purpose', '')} "
                                f"(evidence: {', '.join(item.get('evidence', []))})")
            with guide_tabs[1]:
                if not guide.get("entry_points"):
                    st.info("No entry point could be verified from the retrieved evidence.")
                for item in guide.get("entry_points", []):
                    st.markdown(f"**{item.get('path', '')}** — {item.get('role', '')} "
                                f"(evidence: {', '.join(item.get('evidence', []))})")
            with guide_tabs[2]:
                for index, item in enumerate(guide.get("execution_flow", []), start=1):
                    st.markdown(f"{index}. {item.get('step', '')} "
                                f"(evidence: {', '.join(item.get('evidence', []))})")
            with guide_tabs[3]:
                for item in guide.get("setup_instructions", []):
                    st.markdown(f"- {item.get('step', '')} (evidence: {', '.join(item.get('evidence', []))})")

            with st.expander(f"Cited source snippets ({len(guide.get('sources', []))})"):
                for source in guide.get("sources", []):
                    st.markdown(f"**[{source['id']}] {source['file_path']}:{source['start_line']}-{source['end_line']}** · {source.get('type', '')}")
                    st.code(source.get("content", ""), language=Path(source["file_path"]).suffix.lstrip(".") or "text")

            st.markdown("### Ask about an unfamiliar module")
            with st.form("onboard_question_form"):
                onboarding_question = st.text_input("Question", placeholder="How does the ingestion pipeline decide which files to index?")
                qa_provider = st.selectbox("Answer model", ["Gemini", "Groq"], key="onboard_qa_provider")
                qa_models = GEMINI_MODELS if qa_provider == "Gemini" else GROQ_MODELS
                qa_default = os.getenv("GEMINI_MODEL", GEMINI_MODELS[0]) if qa_provider == "Gemini" else os.getenv("GROQ_MODEL", GROQ_MODELS[0])
                qa_model = st.selectbox("Answer model version", qa_models,
                                        index=qa_models.index(qa_default) if qa_default in qa_models else 0,
                                        key="onboard_qa_model")
                ask_onboarding = st.form_submit_button("Ask repository", type="primary")
            if ask_onboarding and onboarding_question.strip():
                qa_key_available = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) if qa_provider == "Gemini" else bool(os.getenv("GROQ_API_KEY"))
                if not qa_key_available:
                    st.error(f"Configure the {qa_provider} API key in `.env` before asking a question.")
                else:
                    try:
                        qa_pipeline = RAGPipeline(collection_name=project["collection"], model=qa_model,
                                                  provider=qa_provider.lower(), client=_client,
                                                  user_id=SS.user["id"])
                        answer = qa_pipeline.answer(onboarding_question.strip(), top_k=6, search_mode="hybrid", feature="onboarding")
                        st.session_state["onboard_answer"] = {"collection": project["collection"], "result": answer}
                    except Exception as exc:
                        st.error(f"Repository question failed: {exc}")
            saved_answer = st.session_state.get("onboard_answer")
            if saved_answer and saved_answer["collection"] == project["collection"]:
                st.markdown(saved_answer["result"].get("answer", ""))
                for source in saved_answer["result"].get("sources", []):
                    with st.expander(f"{source.get('file_path', 'unknown')}:{source.get('start_line', '?')}-{source.get('end_line', '?')} · {source.get('name', '')}"):
                        st.code(source.get("content", ""), language=Path(source.get("file_path", "")).suffix.lstrip(".") or "text")


# ══════════════════════════════════════════════════════════════════════════════
# GIT REPOSITORY COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Compare":
    from comparison.service import compare_revisions, list_refs

    st.markdown("## Repository Comparison")
    st.caption("Compare Git branches, tags, commits, or other resolvable revisions without checking out either tree.")
    projects = []
    for project_item in H.get("projects", []):
        candidate = Path(project_item.get("repository_path") or project_item.get("repo", ""))
        if not candidate.is_dir():
            repo_name = Path(project_item.get("repo", "").rstrip("/")).name.removesuffix(".git")
            fallback = PROJECT_ROOT / "data" / "repositories" / repo_name
            candidate = fallback if fallback.is_dir() else candidate
        if candidate.is_dir():
            projects.append((project_item, candidate.resolve()))

    if not projects:
        st.info("Index or open a local Git repository first. This comparison view uses the checked-out repository's Git object database.")
    else:
        project_labels = {f"{item['repo']} · {item['collection']}": (item, root) for item, root in projects}
        selected_project = st.selectbox("Repository", list(project_labels), key="compare_project")
        project, repo_root = project_labels[selected_project]
        try:
            refs = list_refs(repo_root)
        except Exception as exc:
            refs = []
            st.error(f"Could not read Git references: {exc}")
        if not refs:
            st.info("No Git branches, tags, or commits were found for this repository.")
        else:
            st.caption("Available references: " + ", ".join(refs[:40]) + (" …" if len(refs) > 40 else ""))
            ref_cols = st.columns(2)
            with ref_cols[0]:
                base_ref = st.text_input("Base branch, tag, or commit", value="HEAD~1", key="compare_base_ref")
            with ref_cols[1]:
                target_ref = st.text_input("Target branch, tag, or commit", value="HEAD", key="compare_target_ref")
            max_files = st.slider("Maximum changed files to inspect", 100, 3000, 1000, step=100, key="compare_max_files")
            if st.button("Compare revisions", type="primary", key="compare_submit"):
                if not base_ref.strip() or not target_ref.strip():
                    st.warning("Provide both Git references.")
                else:
                    with st.spinner("Reading changed Git blobs and analyzing component metadata..."):
                        try:
                            comparison = compare_revisions(repo_root, base_ref.strip(), target_ref.strip(), max_files=max_files)
                            st.session_state["comparison_report"] = {
                                "collection": project["collection"],
                                "base_ref": base_ref.strip(),
                                "target_ref": target_ref.strip(),
                                "report": comparison,
                            }
                        except Exception as exc:
                            st.error(f"Revision comparison failed: {exc}")

            saved_comparison = st.session_state.get("comparison_report")
            report = (saved_comparison["report"] if saved_comparison
                      and saved_comparison["collection"] == project["collection"]
                      and saved_comparison["base_ref"] == base_ref.strip()
                      and saved_comparison["target_ref"] == target_ref.strip() else None)
            if report:
                st.markdown(f"**{report['base']['name']}** `{report['base']['commit'][:12]}` → **{report['target']['name']}** `{report['target']['commit'][:12]}`")
                summary_cols = st.columns(4)
                summary_cols[0].metric("Changed files", report["total_changed_files"])
                summary_cols[1].metric("Added", report["file_counts"].get("A", 0))
                summary_cols[2].metric("Removed", report["file_counts"].get("D", 0))
                summary_cols[3].metric("Modified", report["file_counts"].get("M", 0))
                if report["files_truncated"]:
                    st.warning(f"Showing the first {len(report['files'])} changed files for responsiveness; {report['total_changed_files']} changed in total.")
                if report["skipped_large_or_binary_files"]:
                    st.warning(f"Skipped {len(report['skipped_large_or_binary_files'])} large or non-text file(s) during component analysis.")
                if report["parse_errors"]:
                    with st.expander(f"Python files that could not be analyzed ({len(report['parse_errors'])})"):
                        st.dataframe(report["parse_errors"], use_container_width=True, hide_index=True)

                st.markdown("### Impact summaries")
                for impact in report["impact_summaries"]:
                    st.markdown(f"- {impact}")

                tab_arch, tab_symbols, tab_deps, tab_config, tab_files = st.tabs(
                    ["Architecture & APIs", "Functions & classes", "Dependencies", "Configuration", "Changed files"]
                )
                with tab_arch:
                    st.markdown("**Modules added / removed**")
                    st.dataframe([{"change": "added", "module": path} for path in report["architecture"]["modules_added"]]
                                 + [{"change": "removed", "module": path} for path in report["architecture"]["modules_removed"]],
                                 use_container_width=True, hide_index=True)
                    st.markdown("**API routes**")
                    st.dataframe([{"change": "added", "file": path, "method": method, "route": route}
                                  for path, method, route in report["apis"]["added"]]
                                 + [{"change": "removed", "file": path, "method": method, "route": route}
                                    for path, method, route in report["apis"]["removed"]],
                                 use_container_width=True, hide_index=True)
                    st.markdown("**Module import edges changed**")
                    st.dataframe([{"change": "added", "file": path, "imports": module}
                                  for path, module in report["architecture"]["imports_added"]]
                                 + [{"change": "removed", "file": path, "imports": module}
                                    for path, module in report["architecture"]["imports_removed"]],
                                 use_container_width=True, hide_index=True)
                with tab_symbols:
                    symbols = report["symbols"]
                    symbol_rows = ([{"change": "added", **item} for item in symbols["added"]]
                                   + [{"change": "removed", **item} for item in symbols["removed"]]
                                   + [{"change": "modified", **item} for item in symbols["modified"]])
                    st.dataframe(symbol_rows, use_container_width=True, hide_index=True)
                with tab_deps:
                    dependencies = report["dependencies"]
                    dependency_rows = ([{"change": "added", **item} for item in dependencies["added"]]
                                       + [{"change": "removed", **item} for item in dependencies["removed"]]
                                       + [{"change": "updated", **item} for item in dependencies["updated"]])
                    st.caption("Dependency names and declared version constraints are read from changed manifests; lockfile resolution is not inferred.")
                    st.dataframe(dependency_rows, use_container_width=True, hide_index=True)
                with tab_config:
                    config = report["configuration"]
                    config_rows = ([{"change": "added", "path": path, "key": key} for path, key in config["keys_added"]]
                                   + [{"change": "removed", "path": path, "key": key} for path, key in config["keys_removed"]]
                                   + [{"change": "updated", "path": path, "key": key} for path, key in config["keys_updated"]])
                    st.caption("Configuration values are not displayed; only key names and change categories are shown.")
                    st.dataframe(config_rows, use_container_width=True, hide_index=True)
                with tab_files:
                    st.dataframe(report["files"], use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# AI DEBUGGING ASSISTANT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Debug":
    st.markdown("## AI Debugging Assistant")
    st.caption("Submit a failure to retrieve repository evidence, compare likely causes, and preview an evidence-backed patch. Confidence values are model estimates.")
    if not SS.collection:
        st.info("Mount one of your indexed repositories from the sidebar before debugging.")
    else:
        with st.form("debug_assistant_form"):
            error_text = st.text_area("Error or stack trace", height=190,
                                      placeholder="Paste an exception, stack trace, or failing test output.")
            failing_test = st.text_area("Failing test (optional)", height=100,
                                        placeholder="Test name, assertion, expected and actual values...")
            debug_context = st.text_area("Additional context (optional)", height=80,
                                         placeholder="Recent changes, environment, inputs, or reproduction steps...")
            dcol1, dcol2, dcol3 = st.columns([1, 1, 1])
            with dcol1:
                debug_provider = st.selectbox("AI model", ["Gemini", "Groq"], key="debug_provider")
            debug_models = GEMINI_MODELS if debug_provider == "Gemini" else GROQ_MODELS
            debug_default = os.getenv("GEMINI_MODEL", GEMINI_MODELS[0]) if debug_provider == "Gemini" else os.getenv("GROQ_MODEL", GROQ_MODELS[0])
            with dcol2:
                debug_model = st.selectbox("Model", debug_models,
                                           index=debug_models.index(debug_default) if debug_default in debug_models else 0,
                                           key="debug_model")
            with dcol3:
                debug_top_k = st.slider("Evidence snippets", 3, 15, 8, key="debug_top_k")
            debug_submit = st.form_submit_button("Trace failure and propose fix", type="primary", use_container_width=True)

        if debug_submit:
            key_available = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) if debug_provider == "Gemini" else bool(os.getenv("GROQ_API_KEY"))
            if not (error_text.strip() or failing_test.strip()):
                st.warning("Paste an error, stack trace, or failing test to continue.")
            elif not key_available:
                st.error(f"Configure the {debug_provider} API key in `.env` before requesting an analysis.")
            else:
                with st.spinner("Retrieving repository evidence and analyzing probable causes..."):
                    try:
                        pipeline = RAGPipeline(collection_name=SS.collection, model=debug_model,
                                               provider=debug_provider.lower(), client=_client,
                                               user_id=SS.user["id"])
                        report = pipeline.debug(error_text, failing_test, debug_context, int(debug_top_k))
                        st.session_state["debug_report"] = {"collection": SS.collection, "report": report}
                    except Exception as exc:
                        st.error(f"Debug analysis failed: {exc}")

        stored_debug = st.session_state.get("debug_report")
        report = stored_debug["report"] if stored_debug and stored_debug["collection"] == SS.collection else None
        if report:
            st.markdown("### Analysis")
            st.write(report.get("summary") or "No summary was returned.")
            if report.get("probable_causes"):
                st.markdown("### Probable root causes")
                for index, cause in enumerate(report["probable_causes"], start=1):
                    with st.container(border=True):
                        st.markdown(f"**{index}. {cause.get('cause', 'Possible cause')}**")
                        confidence = cause.get("confidence")
                        if confidence is not None:
                            st.caption(f"Model confidence estimate: {confidence:.0%}")
                            st.progress(confidence)
                        st.write(cause.get("explanation", ""))
                        if cause.get("evidence"):
                            st.caption("Evidence: " + ", ".join(cause["evidence"]))
            if report.get("alternatives"):
                st.markdown("### Alternative explanations")
                for alternative in report["alternatives"]:
                    confidence = alternative.get("confidence")
                    confidence_text = f" · {confidence:.0%} model estimate" if confidence is not None else ""
                    st.markdown(f"- **{alternative.get('cause', 'Alternative')}**{confidence_text}: {alternative.get('explanation', '')} "
                                f"(evidence: {', '.join(alternative.get('evidence', [])) or 'none'})")
            st.caption("Confidence is generated by the model and is not a calibrated probability. Verify the evidence and run the failing test before relying on a diagnosis.")

            st.markdown("### Retrieved repository evidence")
            for source in report.get("sources", []):
                with st.expander(f"[{source['id']}] {source['file_path']}:{source['start_line']}-{source['end_line']} · {source.get('name', '')}"):
                    st.code(source.get("content", ""), language=Path(source["file_path"]).suffix.lstrip(".") or "text")

            st.markdown("### Proposed patch previews")
            st.caption("Preview only. CodeLens does not apply or write these changes.")
            if not report.get("patches"):
                st.info("No patch could be grounded in an exact retrieved source excerpt.")
            for patch in report.get("patches", []):
                st.markdown(f"**{patch['file_path']}** — {patch.get('rationale', '')}")
                st.caption("Evidence: " + ", ".join(patch.get("evidence", [])))
                st.code(patch.get("diff", ""), language="diff")
            if report.get("rejected_patches"):
                st.caption(f"{len(report['rejected_patches'])} proposed patch(es) were omitted because they did not match retrieved code and valid evidence.")


# ══════════════════════════════════════════════════════════════════════════════
# RANKED REPOSITORY CODE SEARCH
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Search":
    import time

    st.markdown("## Repository Code Search")
    st.caption("Search indexed code semantically, by keywords, with hybrid ranking, or by exact function/class symbol.")
    if not SS.collection:
        st.info("Mount one of your indexed repositories from the sidebar to search its code.")
    else:
        mode_label = st.selectbox("Search mode", ["Hybrid", "Semantic", "Keyword", "Exact symbol"], key="repo_search_mode")
        mode_value = {"Hybrid": "hybrid", "Semantic": "semantic", "Keyword": "keyword", "Exact symbol": "exact_symbol"}[mode_label]
        query = st.text_input("Natural-language query or exact symbol", placeholder="e.g. validate_token or where are retries handled?", key="repo_search_query")
        with st.expander("Search filters", expanded=False):
            filter_cols = st.columns(2)
            with filter_cols[0]:
                file_type = st.selectbox("File type", ["All", ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".md", ".json"], key="repo_search_file_type")
                language_filter = st.text_input("Language", placeholder="python", key="repo_search_language")
                directory_filter = st.text_input("Directory prefix", placeholder="src/services", key="repo_search_directory")
            with filter_cols[1]:
                symbol_filter = st.text_input("Exact symbol filter", placeholder="function or class name", key="repo_search_symbol")
                path_filter = st.text_input("Exact file path", placeholder="src/auth/service.py", key="repo_search_path")
                result_count = st.slider("Number of results", 1, 20, 8, key="repo_search_count")
        filters = {
            "file_type": None if file_type == "All" else file_type,
            "language": language_filter.strip() or None,
            "directory": directory_filter.strip().strip("/\\") or None,
            "symbol": symbol_filter.strip() or None,
            "file_path": path_filter.strip() or None,
        }
        if st.button("Search repository", type="primary", key="repo_search_submit") and query.strip():
            try:
                from retrieval.retriever import CodeRetriever
                started = time.perf_counter()
                retriever = CodeRetriever(collection_name=SS.collection, client=_client, embedder=_embedder)
                results = retriever.retrieve(query.strip(), top_k=result_count, mode=mode_value, filters=filters)
                st.session_state["repo_search_results"] = {
                    "collection": SS.collection, "query": query.strip(), "mode": mode_label,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                    "results": [{"score": result.score, **(result.payload or {})} for result in results],
                }
            except Exception as exc:
                st.error(f"Repository search failed: {exc}")

        result_set = st.session_state.get("repo_search_results")
        if result_set and result_set["collection"] == SS.collection:
            st.caption(f"{len(result_set['results'])} ranked results · {result_set['mode']} search · {result_set['elapsed_ms']} ms")
            if not result_set["results"]:
                st.info("No matching snippets. Try a broader query or remove one of the filters.")
            for rank, result in enumerate(result_set["results"], start=1):
                file_path = result.get("file_path", "unknown")
                start_line, end_line = result.get("start_line", "?"), result.get("end_line", "?")
                title = result.get("name") or result.get("type") or "Code result"
                with st.expander(f"{rank}. {title} · {file_path}:{start_line}-{end_line} · score {result.get('score', 0):.4f}", expanded=(rank == 1)):
                    st.caption(f"{result.get('language', 'unknown')} · {result.get('type', 'snippet')} · {file_path} · lines {start_line}–{end_line}")
                    extension = Path(file_path).suffix.lstrip(".") or "text"
                    st.code(result.get("content", ""), language=extension)


# ══════════════════════════════════════════════════════════════════════════════
# REPOSITORY CODE QUALITY DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Quality":
    st.markdown("## Repository Code Quality Dashboard")
    st.caption("Repository source metrics are deterministic scans. Coverage and lint are measured only when available; maintainability and debt values are explicitly heuristic estimates.")
    projects = [p for p in H.get("projects", []) if p.get("repository_path") or Path(p.get("repo", "")).is_dir()]
    if not projects:
        st.info("Index a local repository first to scan its source files.")
    else:
        project_labels = {f"{p['repo']}  ·  {p['collection']}": p for p in projects}
        project_label = st.selectbox("Repository", list(project_labels), key="quality_project")
        project = project_labels[project_label]
        project_root = Path(project.get("repository_path") or project["repo"]).resolve()
        if not project_root.is_dir():
            st.error("The indexed repository source directory is not available on this device.")
        else:
            run_scan = st.button("Scan repository", type="primary", key="quality_scan")
            if run_scan:
                with st.spinner("Measuring source metrics and checking available quality reports..."):
                    try:
                        st.session_state["quality_report"] = {
                            "collection": project["collection"],
                            "report": scan_repository(project_root, run_lint=True),
                        }
                    except Exception as exc:
                        st.error(f"Repository scan failed: {exc}")

            scanned = st.session_state.get("quality_report")
            report = scanned["report"] if scanned and scanned["collection"] == project["collection"] else None
            if report:
                st.markdown("### Measured metrics")
                metric_cols = st.columns(5)
                measured = [
                    ("Python files", report["files_scanned"]),
                    ("Source lines", report["total_lines"]),
                    ("Functions", report["total_functions"]),
                    ("Avg. complexity", report["average_complexity"]),
                    ("Max complexity", report["maximum_complexity"]),
                ]
                for column, (label, value) in zip(metric_cols, measured):
                    column.metric(label, value)
                measured_cols = st.columns(4)
                coverage = report["coverage"]
                measured_cols[0].metric("Line coverage", f"{coverage['percent']}%" if coverage["available"] else "Unavailable")
                lint = report["lint"]
                measured_cols[1].metric("Ruff diagnostics", lint["count"] if lint["available"] else "Unavailable")
                measured_cols[2].metric("Duplicate function bodies", report["duplicate_occurrences"])
                measured_cols[3].metric("Parse errors", len(report["parse_errors"]))
                if not coverage["available"]:
                    st.caption("Coverage is not measured: no valid coverage.xml was found at the repository root.")
                if not lint["available"]:
                    st.caption("Lint is not measured: Ruff is unavailable or its scan did not complete.")

                st.markdown("### Estimated indicators")
                estimate_cols = st.columns(2)
                estimate_cols[0].metric("Maintainability proxy", f"{report['estimated_maintainability']}/100" if report["estimated_maintainability"] is not None else "Unavailable")
                estimate_cols[1].metric("Technical debt planning estimate", f"{report['estimated_debt_minutes']} min")
                st.caption("The maintainability proxy is a local heuristic based on complexity, file length, and duplicate functions; it is not a standard Maintainability Index. Debt minutes use fixed remediation weights and are not measured effort.")

                st.markdown("### File-level metrics")
                st.dataframe(report["files"], use_container_width=True, hide_index=True,
                             column_config={
                                 "average_complexity": st.column_config.NumberColumn("Avg complexity", format="%.2f"),
                                 "max_complexity": st.column_config.NumberColumn("Max complexity"),
                                 "comment_percent": st.column_config.NumberColumn("Comment lines %", format="%.1f"),
                                 "coverage_percent": st.column_config.NumberColumn("Coverage %", format="%.1f"),
                                 "lint_diagnostics": st.column_config.NumberColumn("Lint diagnostics"),
                                 "estimated_maintainability": st.column_config.NumberColumn("Estimated maintainability", format="%d / 100"),
                             })
                if report["parse_errors"]:
                    with st.expander(f"Files that could not be parsed ({len(report['parse_errors'])})"):
                        st.dataframe(report["parse_errors"], use_container_width=True, hide_index=True)
                if lint["diagnostics"]:
                    with st.expander(f"Ruff diagnostics ({lint['count']})"):
                        st.dataframe([{"file": item.get("filename"), "line": item.get("location", {}).get("row"),
                                       "code": item.get("code"), "message": item.get("message")}
                                      for item in lint["diagnostics"]], use_container_width=True, hide_index=True)
                st.markdown("### Improvement suggestions")
                for suggestion in report["suggestions"]:
                    st.markdown(f"- {suggestion}")

                H.setdefault("quality_snapshots", {})
                snapshots = H["quality_snapshots"].get(project["collection"], [])
                if st.button("Save trend snapshot", key="quality_snapshot"):
                    snapshots.append({
                        "scanned_at": report["scanned_at"],
                        "files_scanned": report["files_scanned"],
                        "total_lines": report["total_lines"],
                        "total_functions": report["total_functions"],
                        "average_complexity": report["average_complexity"],
                        "maximum_complexity": report["maximum_complexity"],
                        "duplicate_occurrences": report["duplicate_occurrences"],
                        "coverage_percent": report["coverage"]["percent"],
                        "lint_diagnostics": report["lint_diagnostics"],
                        "estimated_maintainability": report["estimated_maintainability"],
                        "estimated_debt_minutes": report["estimated_debt_minutes"],
                    })
                    H["quality_snapshots"][project["collection"]] = snapshots[-30:]
                    save_history(H)
                    st.success("Quality snapshot saved to this account's repository history.")
                    st.rerun()

            H.setdefault("quality_snapshots", {})
            snapshots = H["quality_snapshots"].get(project["collection"], [])
            if snapshots:
                st.markdown("### Scan trends")
                st.caption("Trends show saved snapshots; scan the repository and save a snapshot after each review.")
                st.dataframe(snapshots, use_container_width=True, hide_index=True)
                if len(snapshots) > 1:
                    import pandas as pd
                    trend = pd.DataFrame(snapshots)
                    trend["scanned_at"] = pd.to_datetime(trend["scanned_at"], errors="coerce")
                    trend = trend.dropna(subset=["scanned_at"]).set_index("scanned_at")
                    st.markdown("**Measured complexity and duplication**")
                    st.line_chart(trend[["average_complexity", "duplicate_occurrences"]])
                    st.markdown("**Estimated maintainability proxy**")
                    st.line_chart(trend[["estimated_maintainability"]])
                    st.markdown("**Estimated technical debt planning time**")
                    st.line_chart(trend[["estimated_debt_minutes"]])
                    if trend["coverage_percent"].notna().any():
                        st.markdown("**Measured test coverage**")
                        st.line_chart(trend[["coverage_percent"]])
                    if trend["lint_diagnostics"].notna().any():
                        st.markdown("**Measured lint diagnostics**")
                        st.line_chart(trend[["lint_diagnostics"]])


# ══════════════════════════════════════════════════════════════════════════════
# REPOSITORY HEALTH MONITORING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Health":
    from repository_health.service import scan_repository_health

    st.markdown("## Repository Health Monitoring")
    st.caption("Run on demand. Source and quality checks are deterministic; registry checks and test execution are opt-in.")
    projects = []
    for project_item in H.get("projects", []):
        candidate = Path(project_item.get("repository_path") or project_item.get("repo", ""))
        if not candidate.is_dir():
            repo_name = Path(project_item.get("repo", "").rstrip("/")).name.removesuffix(".git")
            fallback = PROJECT_ROOT / "data" / "repositories" / repo_name
            candidate = fallback if fallback.is_dir() else candidate
        if candidate.is_dir():
            projects.append((project_item, candidate.resolve()))

    if not projects:
        st.info("Index a repository first to monitor its health.")
    else:
        labels = {f"{item['repo']} · {item['collection']}": (item, root) for item, root in projects}
        selected = st.selectbox("Repository", list(labels), key="health_project")
        project, repo_root = labels[selected]
        H.setdefault("health_reports", {})
        H.setdefault("health_dependency_state", {})
        H.setdefault("quality_snapshots", {})
        history = H["health_reports"].get(project["collection"], [])
        options = st.columns(2)
        with options[0]:
            check_registries = st.checkbox("Check package registries for outdated packages and advisories", value=False,
                                           help="May contact npm and Python package audit services. Runs only when selected.", key="health_registry_checks")
        with options[1]:
            run_tests = st.checkbox("Run pytest during this scan", value=False,
                                    help="Executes this repository's pytest suite. Results are not written into the repository.", key="health_run_tests")

        if st.button("Run health scan", type="primary", key="health_scan"):
            try:
                with st.spinner("Checking dependency manifests, source health, indexing status, and available test reports..."):
                    try:
                        collections = set(QdrantStore(collection_name=project["collection"], client=_client).list_collections())
                    except Exception:
                        collections = set()
                    previous_state = H["health_dependency_state"].get(project["collection"])
                    report = scan_repository_health(
                        repo_root, project,
                        previous={"dependency_state": previous_state} if previous_state else None,
                        check_registries=check_registries, run_tests=run_tests,
                        qdrant_collections=collections,
                        quality_snapshots=H["quality_snapshots"].get(project["collection"], []),
                    )
                H["health_dependency_state"][project["collection"]] = report.pop("dependency_state")
                history.append(report)
                H["health_reports"][project["collection"]] = history[-30:]
                save_history(H)
                st.success("Health report saved to this account's repository history.")
            except Exception as exc:
                st.error(f"Health scan failed: {exc}")

        reports = H["health_reports"].get(project["collection"], [])
        if reports:
            report = reports[-1]
            st.caption(f"Latest report · {report['scanned_at']} · {len(reports)} report(s) retained")
            cols = st.columns(5)
            cols[0].metric("Index", report["indexing"]["status"])
            cols[1].metric("Test suite", report["tests"]["status"])
            cols[2].metric("Security findings", len(report["security"]["findings"]))
            cols[3].metric("Outdated packages", len(report["outdated"]["packages"]))
            cols[4].metric("Dependency changes", sum(len(report["dependency_changes"][key]) for key in ("added", "removed", "changed")))

            st.markdown("### Repository summary")
            st.write(f"Measured source quality: {report['quality']['files_scanned']} Python files, average complexity {report['quality']['average_complexity']}, maximum complexity {report['quality']['maximum_complexity']}, and {report['quality']['duplicate_occurrences']} duplicated function bodies.")
            st.caption(f"Coverage: {report['quality']['coverage_percent'] if report['quality']['coverage_percent'] is not None else 'unavailable'}% · Maintainability {report['quality']['estimated_maintainability'] if report['quality']['estimated_maintainability'] is not None else 'unavailable'} and debt minutes are estimates. Lint is not rerun by this scan.")
            st.markdown("### Improvement suggestions")
            for suggestion in report["suggestions"]:
                st.markdown(f"- {suggestion}")

            st.markdown("### Dependency changes")
            changes = report["dependency_changes"]
            if not changes.get("baseline"):
                st.caption("This first report establishes the dependency baseline; later scans will show additions, removals, and specification changes.")
            if changes["manifest_changes"]:
                st.dataframe(changes["manifest_changes"], use_container_width=True, hide_index=True)
            dependency_rows = []
            for kind in ("added", "removed"):
                dependency_rows.extend({"change": kind, **item} for item in changes[kind])
            dependency_rows.extend({"change": "specification updated", **item} for item in changes["changed"])
            if dependency_rows:
                st.dataframe(dependency_rows, use_container_width=True, hide_index=True)
            elif changes.get("baseline") and not changes["manifest_changes"]:
                st.caption("No dependency changes detected since the previous saved health scan.")

            security = report["security"]
            st.markdown(f"### Security findings · {security['status']}")
            if security.get("detail"):
                st.caption(security["detail"])
            if security["findings"]:
                st.dataframe(security["findings"], use_container_width=True, hide_index=True)
            elif security["status"] == "completed":
                st.success("No advisories were reported by the completed audits.")
            elif security["status"] == "not requested":
                st.caption("Select registry checks when scanning to run available security audits.")

            outdated = report["outdated"]
            st.markdown(f"### Outdated packages · {outdated['status']}")
            if outdated.get("detail"):
                st.caption(outdated["detail"])
            if outdated["packages"]:
                st.dataframe(outdated["packages"], use_container_width=True, hide_index=True)

            st.markdown("### Test status")
            test_result = report["tests"]
            st.write(f"**{test_result['status']}** · passed {test_result['passed'] if test_result['passed'] is not None else '—'} · failed {test_result['failed'] if test_result['failed'] is not None else '—'} · skipped {test_result['skipped'] if test_result['skipped'] is not None else '—'}")
            if test_result.get("source"):
                st.caption(f"Source: {test_result['source']}. {test_result.get('detail', '')}")

            st.markdown("### Indexing status")
            st.write(f"**{report['indexing']['status']}** · indexed {report['indexing'].get('files')} files and {report['indexing'].get('chunks')} chunks; current scan sees {report['indexing'].get('source_files')} relevant files.")

            quality_history = report.get("quality_history", [])
            if quality_history:
                st.markdown("### Code quality trends")
                st.dataframe(quality_history, use_container_width=True, hide_index=True)
                if len(quality_history) > 1:
                    import pandas as pd
                    trend = pd.DataFrame(quality_history)
                    trend["scanned_at"] = pd.to_datetime(trend["scanned_at"], errors="coerce")
                    trend = trend.dropna(subset=["scanned_at"]).set_index("scanned_at")
                    fields = [name for name in ("average_complexity", "duplicate_occurrences", "coverage_percent", "estimated_maintainability") if name in trend and trend[name].notna().any()]
                    if fields:
                        st.line_chart(trend[fields])
                st.caption("Quality trend data comes from saved scans in the Repository Quality page.")

            st.markdown("### Historical health reports")
            historical = [{"scanned_at": item["scanned_at"], "index": item["indexing"]["status"],
                           "tests": item["tests"]["status"], "security findings": len(item["security"]["findings"]),
                           "outdated packages": len(item["outdated"]["packages"]),
                           "dependency changes": sum(len(item["dependency_changes"][key]) for key in ("added", "removed", "changed"))}
                          for item in reversed(reports)]
            st.dataframe(historical, use_container_width=True, hide_index=True)
            report_choices = list(range(len(reports) - 1, -1, -1))
            selected_report_index = st.selectbox(
                "Inspect saved report", report_choices,
                format_func=lambda index: reports[index]["scanned_at"], key="health_history_report",
            )
            with st.expander("Saved report details"):
                st.json(reports[selected_report_index])


# ══════════════════════════════════════════════════════════════════════════════
# SUBSCRIPTION USAGE AND PLANS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Usage & Plans":
    from subscription.billing import load_billing_adapter
    from subscription.plans import PLANS

    st.markdown("## Usage & Plans")
    st.caption("Usage is metered per account. Quotas are checked by shared server-side services before AI requests and repository indexing.")
    current_user = SS.user
    for project in H.get("projects", []):
        project_path = Path(project.get("repository_path") or "")
        source_bytes = project.get("storage_bytes") or measure_repository_source_bytes(project_path)
        sync_repository_usage(current_user["id"], project["collection"], source_bytes)
    summary = usage_summary(current_user["id"])
    plan = summary["plan"]
    st.markdown(f"### Current plan: {plan['name']}")
    usage_cols = st.columns(4)
    usage_cols[0].metric("AI tokens this month", f"{summary['tokens']:,} / {plan['monthly_tokens']:,}")
    usage_cols[1].metric("AI requests today", f"{summary['daily_requests']:,} / {plan['daily_ai_requests']:,}")
    usage_cols[2].metric("Repositories", f"{summary['repositories']} / {plan['max_repositories']}")
    usage_cols[3].metric("Indexed source storage", f"{summary['storage_bytes'] / (1024 * 1024):.1f} / {plan['storage_bytes'] / (1024 * 1024):.0f} MiB")
    st.progress(min(1.0, summary["tokens"] / plan["monthly_tokens"]))
    st.caption(f"Token accounting for {summary['month']} · input {summary['input_tokens']:,} · output {summary['output_tokens']:,}. Repository storage measures supported indexed source files and excludes model/vector overhead.")
    if summary["token_sources"]:
        st.caption("Token counts: " + " · ".join(f"{item['token_source']} {item['tokens']:,} ({item['requests']} requests)" for item in summary["token_sources"]))

    st.markdown("### Usage by feature")
    if summary["feature_usage"]:
        st.dataframe(summary["feature_usage"], use_container_width=True, hide_index=True)
    else:
        st.caption("No AI requests have been metered this month.")
    if summary["repository_usage"]:
        st.markdown("### Repository storage")
        st.dataframe([{"collection": item["collection"], "indexed source MiB": round(item["source_bytes"] / (1024 * 1024), 2),
                       "last indexed": item["updated_at"]} for item in summary["repository_usage"]],
                     use_container_width=True, hide_index=True)

    st.markdown("### Plan configuration")
    plan_rows = []
    for key, config in PLANS.items():
        plan_rows.append({
            "plan": config["name"], "AI tokens / month": f"{config['monthly_tokens']:,}",
            "AI requests / day": f"{config['daily_ai_requests']:,}",
            "repositories": config["max_repositories"],
            "source storage": f"{config['storage_bytes'] / (1024 * 1024):g} MiB",
            "max repository": f"{config['max_repository_bytes'] / (1024 * 1024):g} MiB",
            "features": ", ".join(sorted(config["features"])),
        })
    st.dataframe(plan_rows, use_container_width=True, hide_index=True)
    st.caption("Free includes core Ask/Search, quality, API Explorer, health, and reports. Pro and Team also include AI Debugging, Onboarding, Refactoring, and Repository Comparison. Team has higher individual-account limits; shared seats and collaboration are not enabled here.")

    st.markdown("### Upgrade")
    target_plan = st.selectbox("Choose a plan", ["pro", "team"], format_func=lambda value: PLANS[value]["name"], key="usage_target_plan")
    try:
        billing_adapter = load_billing_adapter()
        billing_error = None
    except Exception as exc:
        billing_adapter, billing_error = None, str(exc)
    if billing_error:
        st.error(f"Billing adapter configuration error: {billing_error}")
    elif not billing_adapter:
        st.info("Billing is not connected. No payment has been taken; ask your CodeLens administrator to configure a real billing provider.")
        st.button("Upgrade unavailable", disabled=True, key="usage_upgrade_unavailable")
    elif st.button(f"Continue to {PLANS[target_plan]['name']} checkout", type="primary", key="usage_upgrade"):
        try:
            checkout_url = billing_adapter.create_checkout_url(user_id=current_user["id"], plan=target_plan)
            if not isinstance(checkout_url, str) or not checkout_url.startswith("https://"):
                raise ValueError("Billing adapter returned an invalid hosted checkout URL.")
            st.link_button(f"Open {PLANS[target_plan]['name']} checkout", checkout_url)
            st.caption("The account plan changes only after the provider confirms payment through its verified webhook integration.")
        except Exception as exc:
            st.error(f"Could not create a billing checkout session: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# AI CODE REFACTORING WORKSPACE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Refactor":
    st.markdown("## AI Code Refactoring")
    st.caption("Inspect Python files from your indexed repositories. Suggestions are previewed first and only written after explicit approval.")
    projects = [p for p in H.get("projects", []) if p.get("repository_path") or Path(p.get("repo", "")).is_dir()]
    if not projects:
        st.info("Index a local repository first. Existing remote indexes can be refactored once their checked-out source path is available.")
    else:
        project_labels = {f"{p['repo']}  ·  {p['collection']}": p for p in projects}
        project_label = st.selectbox("Repository", list(project_labels), key="refactor_project")
        project = project_labels[project_label]
        project_root = Path(project.get("repository_path") or project["repo"]).resolve()
        if not project_root.is_dir():
            st.error("The repository source directory is not available on this device.")
        else:
            py_files = []
            for base, dirs, names in os.walk(project_root):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"venv", ".venv", "__pycache__", "node_modules"}]
                for name in names:
                    if name.endswith(".py"):
                        path = Path(base) / name
                        try:
                            if path.stat().st_size <= 1_000_000:
                                py_files.append(path.relative_to(project_root).as_posix())
                        except OSError:
                            pass
                if len(py_files) >= 1000:
                    break
            py_files.sort()
            if not py_files:
                st.info("This workflow currently analyzes Python files; none were found in the selected repository.")
            else:
                relative_path = st.selectbox("Python file", py_files, key="refactor_file")
                try:
                    source_path = scoped_file(project_root, relative_path)
                    source = source_path.read_text(encoding="utf-8")
                    analysis = analyze_python(source)
                except (OSError, UnicodeError, RefactoringError) as exc:
                    st.error(f"Could not open this source file: {exc}")
                    analysis = None

                if analysis is not None:
                    choices = ["Entire file"] + [fn["selection"] for fn in analysis["functions"]]
                    selected = st.selectbox("Analysis target", choices, key="refactor_target")
                    selection = None if selected == "Entire file" else selected
                    fn = next((item for item in analysis["functions"] if item["selection"] == selection), None)

                    if analysis["duplicate_groups"]:
                        st.warning("Repeated function bodies: " + "; ".join(", ".join(group) for group in analysis["duplicate_groups"]))
                    if fn:
                        st.write(f"Static signals for `{fn['name']}`: complexity **{fn['complexity']}**, **{fn['lines']} lines**")
                        if fn["issues"]:
                            st.caption(" · ".join(fn["issues"]))
                        else:
                            st.caption("No high complexity or long-function signals detected by the static scan.")

                    provider = st.selectbox("AI Review model", ["Gemini", "Groq"], key="refactor_provider")
                    models = GEMINI_MODELS if provider == "Gemini" else GROQ_MODELS
                    default_model = os.getenv("GEMINI_MODEL", GEMINI_MODELS[0]) if provider == "Gemini" else os.getenv("GROQ_MODEL", GROQ_MODELS[0])
                    model = st.selectbox("Model", models, index=models.index(default_model) if default_model in models else 0, key="refactor_model")
                    pending_key = f"{source_path}:{selection or 'file'}"
                    analyze_clicked = st.button("Analyze and Suggest Refactor", type="primary", key="refactor_analyze")
                    if analyze_clicked:
                        key_available = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) if provider == "Gemini" else bool(os.getenv("GROQ_API_KEY"))
                        if not key_available:
                            st.error(f"Configure the {provider} API key in `.env` before requesting a refactor.")
                        else:
                            try:
                                from llm.client import LLMClient
                                client = LLMClient(provider=provider.lower(), model=model, user_id=SS.user["id"])
                                response = client.generate("Return the requested JSON refactoring proposal.", make_prompt(source, analysis, selection), feature="refactor")
                                raw = response.strip()
                                if raw.startswith("```"):
                                    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                                proposal = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
                                if not all(key in proposal for key in ("suggested_code", "explanation", "issues", "behavior_notes")):
                                    raise ValueError("The model response did not include the required proposal fields.")
                                updated = replace_selection(source, proposal["suggested_code"], analysis, selection)
                                st.session_state["refactor_pending"] = {
                                    "key": pending_key, "path": str(source_path), "original": source,
                                    "updated": updated, "proposal": proposal, "selection": selection,
                                }
                            except Exception as exc:
                                st.error(f"Refactor proposal failed: {exc}")

                    pending = st.session_state.get("refactor_pending")
                    if pending and pending["key"] == pending_key:
                        proposal = pending["proposal"]
                        st.markdown("### Review proposal")
                        st.write(proposal["explanation"])
                        st.markdown("**Issues addressed**")
                        for issue in proposal["issues"]:
                            st.markdown(f"- {issue}")
                        if proposal["behavior_notes"]:
                            st.markdown("**Behavior preservation notes**")
                            st.write(proposal["behavior_notes"])
                        before_col, after_col = st.columns(2)
                        with before_col:
                            st.markdown("**Before**")
                            st.code(pending["original"], language="python")
                        with after_col:
                            st.markdown("**After**")
                            st.code(pending["updated"], language="python")
                        with st.expander("Unified diff preview", expanded=True):
                            st.code(unified_preview(pending["original"], pending["updated"], relative_path), language="diff")
                        approval_token = hashlib.sha256((pending["path"] + pending["original"] + pending["updated"]).encode()).hexdigest()[:16]
                        approved = st.checkbox("I reviewed this preview and approve writing it to the source file", key=f"refactor_approve_{approval_token}")
                        if st.button("Apply approved refactor", disabled=not approved, key=f"refactor_apply_{approval_token}"):
                            try:
                                apply_approved_change(pending["path"], pending["original"], pending["updated"], approved=approved)
                                del st.session_state["refactor_pending"]
                                st.success("Refactor applied. Reload the file to review the saved source.")
                                st.rerun()
                            except RefactoringError as exc:
                                st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# ENGINEERING REPORT EXPORT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Reports":
    import re
    from engineering_reports.service import SECTIONS, assemble_report, render_markdown, render_pdf

    st.markdown("## Engineering Report Export")
    st.caption("Preview a report assembled from saved or current CodeLens analyses. Exporting does not start new scans or LLM requests.")
    report_projects = [project for project in H.get("projects", [])
                       if Path(project.get("repository_path") or project.get("repo", "")).is_dir()]
    if not report_projects:
        st.info("Index a local repository before exporting an engineering report.")
    else:
        report_project_labels = {f"{project['repo']} · {project['collection']}": project for project in report_projects}
        report_project_label = st.selectbox("Repository", list(report_project_labels), key="engineering_report_project")
        report_project = report_project_labels[report_project_label]
        st.caption("Available sections are populated only when a matching analysis was already saved or is open in this session.")
        selected_sections = st.multiselect("Report sections", SECTIONS, default=list(SECTIONS), key="engineering_report_sections")
        if st.button("Build report preview", type="primary", key="engineering_report_build"):
            collection = report_project["collection"]
            comparison_saved = st.session_state.get("comparison_report")
            debug_saved = st.session_state.get("debug_report")
            quality_saved = st.session_state.get("quality_report")
            api_saved = st.session_state.get("api_explorer_report")
            pending_refactor = st.session_state.get("refactor_pending")
            repository_root = Path(report_project.get("repository_path") or report_project["repo"]).resolve()
            if pending_refactor:
                try:
                    if not Path(pending_refactor.get("path", "")).resolve().is_relative_to(repository_root):
                        pending_refactor = None
                except (OSError, ValueError):
                    pending_refactor = None
            comparison_saved = comparison_saved if comparison_saved and comparison_saved.get("collection") == collection else None
            debug_saved = debug_saved if debug_saved and debug_saved.get("collection") == collection else None
            quality_saved = quality_saved if quality_saved and quality_saved.get("collection") == collection else None
            api_saved = api_saved if api_saved and api_saved.get("collection") == collection else None
            report_data = assemble_report(
                report_project, H, selected_sections=selected_sections,
                quality_result=quality_saved, comparison_result=comparison_saved,
                debug_result=debug_saved, refactor_result=pending_refactor,
                api_result=api_saved.get("report") if api_saved else None,
            )
            st.session_state["engineering_report_preview"] = {
                "collection": collection, "report": report_data,
                "markdown": render_markdown(report_data),
            }

        preview = st.session_state.get("engineering_report_preview")
        if preview and preview.get("collection") == report_project["collection"]:
            st.markdown(f"### Preview · {preview['report']['repository']}")
            st.caption(f"Generated {preview['report']['generated_at']} · Repository version: {preview['report']['repository_version']}")
            st.markdown(preview["markdown"])
            filename = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(report_project["repo"].rstrip("/")).name).strip("-") or "repository"
            export_col1, export_col2 = st.columns(2)
            with export_col1:
                st.download_button("Download Markdown", data=preview["markdown"],
                                   file_name=f"{filename}-engineering-report.md", mime="text/markdown",
                                   key="engineering_report_download_md", use_container_width=True)
            with export_col2:
                st.download_button("Download PDF", data=render_pdf(preview["markdown"]),
                                   file_name=f"{filename}-engineering-report.pdf", mime="application/pdf",
                                   key="engineering_report_download_pdf", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# HISTORY (AUDIT ARCHIVE · ASYMMETRIC TABS)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "History":
    st.markdown("""
    <div style='margin-bottom: 1.4rem;'>
        <h2 style='color:#0f172a; font-size:1.8rem; font-weight:800; letter-spacing:-0.03em; margin:0;'>
            Audit Archive and Knowledge Ledger
        </h2>
        <div style='color:#64748b; font-size:0.88rem; margin-top:0.25rem;'>
            Full chronological record of indexed repositories, vector dimensions, and Q&A dialogues.
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab_proj, tab_qa = st.tabs(["  Indexed Repositories Ledger  ", "  Q&A Intelligence Records  "])

    with tab_proj:
        if not H.get("projects"):
            st.info("No repositories indexed yet.")
        else:
            for proj in H["projects"]:
                repo_name = proj["repo"].rstrip("/").split("/")[-1] if "/" in proj["repo"] else Path(proj["repo"]).name
                with st.expander(f"{repo_name}  |  {proj['date']}"):
                    c1, c2 = st.columns([3, 2])
                    with c1:
                        st.markdown(f"**Collection Identifier:** `{proj['collection']}`")
                        st.markdown(f"**Source Repository:** `{proj['repo']}`")
                    with c2:
                        st.metric("Files Scanned", proj["files"])
                        st.metric("Chunks Stored", proj["chunks"])

                    if SS.collection != proj["collection"]:
                        if st.button("Mount into Active Workspace ->", key=f"hist_load_{proj['id']}"):
                            SS.collection = proj["collection"]
                            SS.chat = []
                            SS.page = "Ask"
                            st.rerun()

    with tab_qa:
        qa_colls = list({q["collection"] for q in H["qa"]}) if H.get("qa") else []
        if qa_colls:
            fcoll = st.selectbox("Filter records by collection", ["All Collections"] + qa_colls, key="hist_filter_coll")
        else:
            fcoll = "All Collections"

        fqa = [q for q in H.get("qa", []) if fcoll == "All Collections" or q.get("collection") == fcoll]
        if not fqa:
            st.info("No recorded questions matching this filter.")
        else:
            for qa in fqa[:60]:
                q_preview = qa["question"][:85] + ("..." if len(qa["question"]) > 85 else "")
                with st.expander(f"Question: {q_preview}  |  {qa.get('date','')}"):
                    st.markdown(f"**Target Collection:** `{qa.get('collection','')}`")
                    st.markdown(f"**Question:** {qa['question']}")
                    st.divider()
                    st.markdown(qa["answer"])

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    if st.button("Purge Entire History Ledger"):
        SS.history = {"projects": [], "qa": []}
        save_history(SS.history)
        st.success("History purged.")
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS (ENVIRONMENT, USER PROFILE & TOPOLOGY MATRIX)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Settings":
    st.markdown("""
    <div style='margin-bottom: 1.4rem;'>
        <h2 style='color:#0f172a; font-size:1.8rem; font-weight:800; letter-spacing:-0.03em; margin:0;'>
            Engine Configuration and Topology
        </h2>
        <div style='color:#64748b; font-size:0.88rem; margin-top:0.25rem;'>
            API authentication vaults, user profile management, default reasoning parameters, and vector database topology.
        </div>
    </div>
    """, unsafe_allow_html=True)

    env_path = PROJECT_ROOT / ".env"
    env_text = env_path.read_text() if env_path.exists() else ""

    def get_env_val(key):
        for line in env_text.splitlines():
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip()
        return ""

    # ── User Profile and Saved Credentials Bento Card ─────────────────────────
    st.markdown("<div class='sec-title'>User Profile</div>", unsafe_allow_html=True)
    st.markdown("<div class='bento-card' style='margin-bottom: 1.4rem;'>", unsafe_allow_html=True)

    prof_u1, prof_u2 = st.columns([1, 1])
    with prof_u1:
        edit_name = st.text_input("Profile Display Name", value=curr_user.get("name", ""), key="edit_prof_name")
        st.text_input("Google Account Email", value=curr_user.get("email", ""), disabled=True, key="edit_prof_email")
    with prof_u2:
        edit_role = st.text_input("Role / Title", value=curr_user.get("role", "Software Engineer"), key="edit_prof_role")
        saved_status_desc = "Saved to account database" if not curr_user.get("is_guest") else "Temporary Guest Session"
        st.text_input("Profile Storage Status", value=saved_status_desc, disabled=True, key="edit_prof_status")

    prof_act1, prof_act2 = st.columns([2.5, 1])
    with prof_act1:
        if st.button("Update Profile", key="btn_update_save_prof"):
            curr_user["name"] = edit_name.strip() or curr_user.get("name", "Active User")
            curr_user["role"] = edit_role.strip() or "Software Engineer"
            save_profile(curr_user)
            st.session_state.user = curr_user
            st.success("User profile saved.")
            st.rerun()
    with prof_act2:
        if st.button("Sign Out of Profile", key="btn_settings_signout", type="secondary"):
            if curr_user.get("provider") == "google":
                st.logout()
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.clear()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Asymmetric 2-Column Settings Matrix ────────────────────────────────────
    set_col1, set_col2 = st.columns([1, 1])

    with set_col1:
        st.markdown("<div class='sec-title'>Authentication Vault</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card'>", unsafe_allow_html=True)
        g_key = st.text_input(
            "Gemini API Key",
            value=get_env_val("GEMINI_API_KEY"),
            type="password",
            key="cfg_gemini"
        )
        st.caption("Obtain key at [aistudio.google.com](https://aistudio.google.com)")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        gr_key = st.text_input(
            "Groq API Key",
            value=get_env_val("GROQ_API_KEY"),
            type="password",
            key="cfg_groq"
        )
        st.caption("Obtain key at [console.groq.com](https://console.groq.com)")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)

        st.markdown("<div class='sec-title'>Vector Store Topology</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card'>", unsafe_allow_html=True)
        vs_mode = st.radio(
            "Storage Topology Mode",
            ["Local (Embedded disk DB)", "Cloud Cluster (Qdrant Cloud)"],
            index=0 if is_local_q else 1,
            key="cfg_vsmode"
        )
        if vs_mode == "Cloud Cluster (Qdrant Cloud)":
            qurl = st.text_input("Qdrant Cluster URL", value=get_env_val("QDRANT_URL"), placeholder="https://xxx.cloud.qdrant.io:6333")
            qkey = st.text_input("Qdrant Cluster API Key", value=get_env_val("QDRANT_API_KEY"), type="password")
        else:
            qurl = "local"
            qkey = ""
        st.markdown("</div>", unsafe_allow_html=True)

    with set_col2:
        st.markdown("<div class='sec-title'>Default Reasoning Models</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card'>", unsafe_allow_html=True)
        dm_g = st.selectbox(
            "Default Gemini Model",
            GEMINI_MODELS,
            index=GEMINI_MODELS.index(get_env_val("GEMINI_MODEL")) if get_env_val("GEMINI_MODEL") in GEMINI_MODELS else 0,
            key="cfg_gmodel"
        )
        dm_gr = st.selectbox(
            "Default Groq Model",
            GROQ_MODELS,
            index=GROQ_MODELS.index(get_env_val("GROQ_MODEL")) if get_env_val("GROQ_MODEL") in GROQ_MODELS else 0,
            key="cfg_grmodel"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)

        st.markdown("<div class='sec-title' style='color:#dc2626 !important;'>Collection Pruning Zone</div>", unsafe_allow_html=True)
        st.markdown("<div class='bento-card' style='border-color: #fecaca;'>", unsafe_allow_html=True)
        if COLLECTIONS:
            del_coll = st.selectbox("Select collection to permanently remove", COLLECTIONS, key="cfg_del_coll")
            if st.button("Permanently Delete Collection", type="secondary"):
                try:
                    _client.delete_collection(del_coll)
                    if SS.collection == del_coll:
                        SS.collection = None
                    st.success(f"Deleted {del_coll}.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        else:
            st.caption("No vector collections currently exist.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    if st.button("Save Environment Configuration"):
        new_lines = []
        for line in env_text.splitlines():
            k = line.split("=")[0].strip()
            if k == "GEMINI_API_KEY": new_lines.append(f"GEMINI_API_KEY={g_key}")
            elif k == "GROQ_API_KEY": new_lines.append(f"GROQ_API_KEY={gr_key}")
            elif k == "GEMINI_MODEL": new_lines.append(f"GEMINI_MODEL={dm_g}")
            elif k == "GROQ_MODEL": new_lines.append(f"GROQ_MODEL={dm_gr}")
            elif k == "QDRANT_URL": new_lines.append(f"QDRANT_URL={qurl}")
            elif k == "QDRANT_API_KEY": new_lines.append(f"QDRANT_API_KEY={qkey}")
            else: new_lines.append(line)

        # Ensure critical keys exist
        keys_present = {line.split("=")[0].strip() for line in new_lines}
        if "GEMINI_API_KEY" not in keys_present: new_lines.append(f"GEMINI_API_KEY={g_key}")
        if "GROQ_API_KEY" not in keys_present: new_lines.append(f"GROQ_API_KEY={gr_key}")
        if "GEMINI_MODEL" not in keys_present: new_lines.append(f"GEMINI_MODEL={dm_g}")
        if "GROQ_MODEL" not in keys_present: new_lines.append(f"GROQ_MODEL={dm_gr}")
        if "QDRANT_URL" not in keys_present: new_lines.append(f"QDRANT_URL={qurl}")

        env_path.write_text("\n".join(new_lines))
        st.success(".env updated successfully.")


# ══════════════════════════════════════════════════════════════════════════════
# ABOUT (ENGINE BLUEPRINT & ASYMMETRIC SPECS)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "About":
    st.markdown("""
    <div class='bento-hero' style='margin-bottom:1.5rem;'>
        <div class='bento-hero-title'>CodeLens AI <span>Engine Blueprint</span></div>
        <p class='bento-hero-sub'>
            High-performance Retrieval-Augmented Generation platform built specifically for AST-level understanding of complex software architectures.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Asymmetric Bento Features Grid (Unequal weights: 2:1 and 1:2) ────────
    st.markdown("<div class='sec-title'>Core Capabilities and Architecture</div>", unsafe_allow_html=True)
    f_row1_a, f_row1_b = st.columns([1.8, 1.2])
    with f_row1_a:
        st.markdown("""
        <div class='bento-card' style='height:100%;'>
            <div style='font-size:0.75rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.3rem;'>SYNTACTIC PARSING</div>
            <div style='font-size:1.05rem; font-weight:800; color:#0f172a;'>Tree-sitter AST and Dense Semantic Retrieval</div>
            <div style='font-size:0.85rem; color:#475569; margin-top:0.4rem; line-height:1.6;'>
                Unlike naive line chunkers that split functions in half, CodeLens inspects syntactic Abstract Syntax Trees (AST) to extract logical classes, functions, and module boundaries intact.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with f_row1_b:
        st.markdown("""
        <div class='bento-card' style='height:100%;'>
            <div style='font-size:0.75rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.3rem;'>VECTOR TRANSFORM</div>
            <div style='font-size:1.05rem; font-weight:800; color:#0f172a;'>Sub-Millisecond Embeddings</div>
            <div style='font-size:0.85rem; color:#475569; margin-top:0.4rem; line-height:1.6;'>
                Powered by <code>all-MiniLM-L6-v2</code> running locally on CPU or CUDA. Transforms code blocks into 384-dimensional dense vectors with zero API latency.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    f_row2_a, f_row2_b = st.columns([1.2, 1.8])
    with f_row2_a:
        st.markdown("""
        <div class='bento-card' style='height:100%;'>
            <div style='font-size:0.75rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.3rem;'>STORAGE TOPOLOGY</div>
            <div style='font-size:1.05rem; font-weight:800; color:#0f172a;'>Local or Cloud Qdrant DB</div>
            <div style='font-size:0.85rem; color:#475569; margin-top:0.4rem; line-height:1.6;'>
                Scalable vector database supporting in-memory, embedded disk persistence, or high-throughput remote cloud clusters.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with f_row2_b:
        st.markdown("""
        <div class='bento-card' style='height:100%;'>
            <div style='font-size:0.75rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.3rem;'>INTELLIGENCE LAYER</div>
            <div style='font-size:1.05rem; font-weight:800; color:#0f172a;'>Dual LLM Synthesis (Gemini + Groq)</div>
            <div style='font-size:0.85rem; color:#475569; margin-top:0.4rem; line-height:1.6;'>
                Retrieved code snippets are injected into strict prompt frames. The LLM generates verified answers and includes file citations and line ranges.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Pipeline Architecture Terminal ────────────────────────────────────────
    st.markdown("<div class='sec-title'>Ingestion and Retrieval Pipeline</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='bento-card' style='padding: 1.4rem 1.6rem; background:#f8fafc; border:1px solid #cbd5e1;'>
        <div style='display:flex; align-items:center; gap:0.4rem; margin-bottom: 0.8rem;'>
            <span class='dot-indicator red'></span>
            <span class='dot-indicator amber'></span>
            <span class='dot-indicator green'></span>
            <span style='font-size: 0.72rem; color: #475569; font-family:"JetBrains Mono",monospace; font-weight:700; margin-left: 0.5rem;'>PIPELINE_SCHEMATIC.SYS</span>
        </div>
        <pre style='color: #0f172a; font-family: "JetBrains Mono", monospace; font-size: 0.82rem; line-height: 1.7; margin:0; overflow-x:auto;'>
  Git Repository / Local Directory
        |
        v
  +--------------+     +--------------+     +-----------------+
  | GitHubLoader |---->| RepoScanner  |---->| CodeChunker     |
  | (git clone)  |     |(filter noise)|     |(AST + Fallback) |
  +--------------+     +--------------+     +--------+--------+
                                                     | code chunks
                                                     v
                                            +-----------------+
                                            | CodeEmbedder    |
                                            | (MiniLM-L6-v2)  |
                                            +--------+--------+
                                                     | 384d vectors
                                                     v
                                            +-----------------+
                                            | Qdrant DB       |
                                            | (Cosine Index)  |
                                            +--------+--------+
                                                     |
  User Prompt ----> MiniLM Embed ----> Similarity Search +
                                                     | top-k snippets
                                                     v
                                            +-----------------+
                                            | Context Builder |
                                            +--------+--------+
                                                     |
                                                     v
                                            +-----------------+
                                            | Gemini / Groq   |
                                            +--------+--------+
                                                     |
                                                     v
                                            Synthesized Answer + Citations
        </pre>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Tech Stack Matrix ─────────────────────────────────────────────────────
    st.markdown("<div class='sec-title'>Technology Stack</div>", unsafe_allow_html=True)
    ts1, ts2, ts3, ts4 = st.columns([1, 1, 1, 1])
    with ts1:
        st.markdown("""
        <div class='bento-card'>
            <div style='font-weight:700; color:#0f172a; font-size:0.9rem;'>Frontend Studio</div>
            <div style='font-size:0.78rem; color:#64748b; margin-top:0.3rem;'>
                Streamlit 1.41+<br>White Bento System<br>Plus Jakarta & JetBrains
            </div>
        </div>
        """, unsafe_allow_html=True)
    with ts2:
        st.markdown("""
        <div class='bento-card'>
            <div style='font-weight:700; color:#0f172a; font-size:0.9rem;'>AI and Embeddings</div>
            <div style='font-size:0.78rem; color:#64748b; margin-top:0.3rem;'>
                Google Gemini API<br>Groq Ultra-Fast API<br>sentence-transformers
            </div>
        </div>
        """, unsafe_allow_html=True)
    with ts3:
        st.markdown("""
        <div class='bento-card'>
            <div style='font-weight:700; color:#0f172a; font-size:0.9rem;'>Vector Storage</div>
            <div style='font-size:0.78rem; color:#64748b; margin-top:0.3rem;'>
                Qdrant Vector DB<br>Local Embedded Engine<br>Cloud Cluster Client
            </div>
        </div>
        """, unsafe_allow_html=True)
    with ts4:
        st.markdown("""
        <div class='bento-card'>
            <div style='font-weight:700; color:#0f172a; font-size:0.9rem;'>AST and Ingestion</div>
            <div style='font-size:0.78rem; color:#64748b; margin-top:0.3rem;'>
                Tree-sitter Language Pack<br>GitPython Core Loader<br>Pathlib & Regex
            </div>
        </div>
        """, unsafe_allow_html=True)
