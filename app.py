"""
AI Legal Intelligence - Premium Law Office Management Platform
Powered by LangChain | Created by The ATM Agency
Optimized for Streamlit Community Cloud Deployment

Features:
- LangChain document processing with FAISS vector store
- 20+ file format support (PDF, DOCX, CSV, images with OCR, etc.)
- 7 AI legal specialist consultants
- Comprehensive case tracking and analysis
- Evidence-based legal research protocols
- Advanced legal analytics and visualizations
"""

import streamlit as st
import streamlit_antd_components as sac
import os
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from openai import OpenAI
import base64
import tempfile
import hashlib
import re
from typing import List, Dict, Any, Optional, Tuple
from io import BytesIO, StringIO
import uuid

# --- LANGCHAIN IMPORTS (with graceful fallbacks) ---
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_community.vectorstores import FAISS
    from langchain.chains import ConversationalRetrievalChain, RetrievalQA
    from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
    from langchain.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
    from langchain.schema import Document, HumanMessage, AIMessage, SystemMessage
    from langchain.chains.summarize import load_summarize_chain
    from langchain.chains.question_answering import load_qa_chain
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    class Document:
        def __init__(self, page_content: str, metadata: dict = None):
            self.page_content = page_content
            self.metadata = metadata or {}

# --- DOCUMENT LOADERS (with fallbacks for Community Cloud) ---
try:
    from langchain_community.document_loaders import (
        PyPDFLoader,
        Docx2txtLoader,
        TextLoader,
        CSVLoader,
        UnstructuredExcelLoader,
        JSONLoader,
        UnstructuredHTMLLoader,
        UnstructuredMarkdownLoader,
        UnstructuredPowerPointLoader,
        UnstructuredXMLLoader,
    )
    DOCUMENT_LOADERS_AVAILABLE = True
except ImportError:
    DOCUMENT_LOADERS_AVAILABLE = False

# --- FALLBACK LOADERS ---
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False

try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    import openpyxl
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

# =====================================================
# BRANDING & CONFIGURATION
# =====================================================
BRAND_NAME = "AI Legal Intelligence"
CREATED_BY = "The ATM Agency"
VERSION = "2.5.0"
PRIMARY_COLOR = "#1E3A5F"  # Deep Navy Blue
SECONDARY_COLOR = "#C9A227"  # Gold/Bronze
ACCENT_COLOR = "#8B4513"  # Saddle Brown
TERTIARY_COLOR = "#D4AF37"  # Metallic Gold
DANGER_COLOR = "#DC2626"
INFO_COLOR = "#1E40AF"
BG_COLOR = "#F8F6F0"  # Cream/Parchment
BG_SECONDARY = "#EDE8DB"  # Light Parchment

# =====================================================
# SUPPORTED FILE FORMATS (Enhanced for Legal)
# =====================================================
SUPPORTED_FORMATS = {
    "Legal Documents": {
        "pdf": {"desc": "PDF Documents", "icon": "📄", "mime": "application/pdf"},
        "docx": {"desc": "Microsoft Word", "icon": "📝", "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
        "doc": {"desc": "Microsoft Word (Legacy)", "icon": "📝", "mime": "application/msword"},
        "txt": {"desc": "Plain Text", "icon": "📃", "mime": "text/plain"},
        "rtf": {"desc": "Rich Text Format", "icon": "📋", "mime": "application/rtf"},
        "odt": {"desc": "OpenDocument Text", "icon": "📄", "mime": "application/vnd.oasis.opendocument.text"},
    },
    "Spreadsheets & Data": {
        "csv": {"desc": "CSV Files", "icon": "📊", "mime": "text/csv"},
        "xlsx": {"desc": "Microsoft Excel", "icon": "📈", "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
        "xls": {"desc": "Excel (Legacy)", "icon": "📈", "mime": "application/vnd.ms-excel"},
        "tsv": {"desc": "Tab-Separated Values", "icon": "📊", "mime": "text/tab-separated-values"},
    },
    "Data Formats": {
        "json": {"desc": "JSON Data", "icon": "🔧", "mime": "application/json"},
        "xml": {"desc": "XML Data", "icon": "🔩", "mime": "application/xml"},
        "yaml": {"desc": "YAML Files", "icon": "⚙️", "mime": "text/yaml"},
        "yml": {"desc": "YAML Files", "icon": "⚙️", "mime": "text/yaml"},
    },
    "Web & Markup": {
        "html": {"desc": "HTML Pages", "icon": "🌐", "mime": "text/html"},
        "htm": {"desc": "HTML Pages", "icon": "🌐", "mime": "text/html"},
        "md": {"desc": "Markdown", "icon": "📑", "mime": "text/markdown"},
        "markdown": {"desc": "Markdown", "icon": "📑", "mime": "text/markdown"},
    },
    "Presentations": {
        "pptx": {"desc": "PowerPoint", "icon": "📽️", "mime": "application/vnd.openxmlformats-officedocument.presentationml.presentation"},
        "ppt": {"desc": "PowerPoint (Legacy)", "icon": "📽️", "mime": "application/vnd.ms-powerpoint"},
    },
    "Images (OCR via GPT-4 Vision)": {
        "png": {"desc": "PNG Images", "icon": "🖼️", "mime": "image/png"},
        "jpg": {"desc": "JPEG Images", "icon": "🖼️", "mime": "image/jpeg"},
        "jpeg": {"desc": "JPEG Images", "icon": "🖼️", "mime": "image/jpeg"},
        "webp": {"desc": "WebP Images", "icon": "🖼️", "mime": "image/webp"},
        "gif": {"desc": "GIF Images", "icon": "🖼️", "mime": "image/gif"},
        "bmp": {"desc": "Bitmap Images", "icon": "🖼️", "mime": "image/bmp"},
        "tiff": {"desc": "TIFF Images", "icon": "🖼️", "mime": "image/tiff"},
        "tif": {"desc": "TIFF Images", "icon": "🖼️", "mime": "image/tiff"},
    },
    "Legal-Specific Formats": {
        "efsp": {"desc": "E-Filing Documents", "icon": "⚖️", "mime": "application/xml"},
        "uscl": {"desc": "US Code Legal", "icon": "⚖️", "mime": "text/plain"},
    }
}

ALL_EXTENSIONS = []
for category in SUPPORTED_FORMATS.values():
    ALL_EXTENSIONS.extend(category.keys())

IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp', 'tiff', 'tif']

# =====================================================
# STREAMLIT PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title=f"{BRAND_NAME} | Premium Legal Intelligence",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': None
    }
)

# =====================================================
# THEME CONSTANTS
# =====================================================
TEXT_COLOR = "#1a1a1a"

# =====================================================
# PREMIUM UI STYLING (Law Office Theme)
# =====================================================
st.markdown(f"""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* Base Styles */
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    
    /* =====================================================
       ULTIMATE STREAMLIT BRANDING, GITHUB & UI HIDING
       For Public Streamlit Community Cloud Deployment
       
       This is the most comprehensive hiding system that covers:
       - GitHub links, fork buttons, star buttons, repo badges
       - Streamlit branding, logos, "Made with Streamlit"
       - Deployment badges, viewer badges, profile containers
       - Settings menus, share buttons, action menus
       - Developer mode indicators, status widgets
       - All header/toolbar UI chrome
       - Sidebar completely hidden
       - All Community Cloud specific elements
       
       Updated: 2026 - Covers all known Streamlit versions
       ===================================================== */
    
    /* ===========================================
       SECTION 1: COMPLETE SIDEBAR REMOVAL
       =========================================== */
    
    [data-testid="stSidebar"] {{
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        min-width: 0 !important;
        max-width: 0 !important;
        opacity: 0 !important;
        pointer-events: none !important;
        position: absolute !important;
        left: -9999px !important;
        height: 0 !important;
        overflow: hidden !important;
        transform: translateX(-100%) !important;
    }}
    
    [data-testid="stSidebarContent"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    [data-testid="stSidebarCollapse"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        width: 0 !important;
        height: 0 !important;
        pointer-events: none !important;
    }}
    
    [data-testid="stSidebarNavToggle"],
    [data-testid="stSidebarNav"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    section[data-testid="stSidebar"],
    div[data-testid="stSidebar"],
    .css-1d391kg,
    .css-1lcbmhc,
    .st-emotion-cache-1d391kg,
    [class*="stSidebar"] {{
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
    }}
    
    .main .block-container {{
        max-width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }}
    
    [data-testid="stAppViewContainer"] {{
        margin-left: 0 !important;
    }}
    
    .stApp > div:first-child {{
        margin-left: 0 !important;
    }}
    
    /* ===========================================
       SECTION 2: MAIN MENU & HEADER HIDING
       =========================================== */
    
    #MainMenu {{
        visibility: hidden !important;
        display: none !important;
        opacity: 0 !important;
        pointer-events: none !important;
        height: 0 !important;
        width: 0 !important;
        overflow: hidden !important;
        position: absolute !important;
        left: -99999px !important;
        top: -99999px !important;
    }}
    
    [data-testid="stMainMenu"],
    div#MainMenu,
    button[kind="header"],
    .stMainMenu {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    header[data-testid="stHeader"] {{
        visibility: hidden !important;
        display: none !important;
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
    }}
    
    header,
    .stApp > header,
    [data-testid="stHeader"],
    div[data-testid="stHeader"] {{
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }}
    
    [data-testid="stToolbar"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        position: absolute !important;
        left: -9999px !important;
        height: 0 !important;
        width: 0 !important;
        overflow: hidden !important;
    }}
    
    .stToolbar {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    div[data-testid="stToolbar"] {{
        display: none !important;
    }}
    
    [data-testid="stToolbarActions"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    [data-testid="stDecoration"] {{
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }}
    
    [data-testid="stStatusWidget"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    
    .stStatusWidget {{
        display: none !important;
    }}
    
    /* ===========================================
       SECTION 3: GITHUB SPECIFIC HIDING - NUCLEAR
       =========================================== */
    
    [data-testid="stGitHubButton"],
    [data-testid="stGithubButton"],
    [data-testid="StGitHubButton"],
    [data-testid="baseButton-github"],
    [data-testid*="github"],
    [data-testid*="GitHub"],
    [data-testid*="Github"],
    .stGitHubButton,
    .stGithubButton,
    .StGitHubButton,
    button[title*="GitHub"],
    button[title*="github"],
    button[title*="Github"],
    a[title*="GitHub"],
    a[title*="github"],
    a[title*="Github"],
    button[aria-label*="GitHub"],
    button[aria-label*="github"],
    a[aria-label*="GitHub"],
    a[aria-label*="github"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        width: 0 !important;
        height: 0 !important;
        position: absolute !important;
        left: -99999px !important;
        top: -99999px !important;
        transform: scale(0) !important;
        clip: rect(0, 0, 0, 0) !important;
    }}
    
    a[href*="github.com"],
    a[href*="github.io"],
    a[href*="githubusercontent.com"],
    a[href*="gist.github"],
    a[href*="raw.github"],
    a[href*="api.github"],
    [href*="github"],
    [href*="GitHub"],
    [href*="Github"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    
    [class*="github-icon"],
    [class*="GitHubIcon"],
    [class*="GithubIcon"],
    svg[class*="github"],
    svg[class*="GitHub"],
    i[class*="github"],
    i[class*="GitHub"],
    span[class*="github"],
    img[alt*="GitHub"],
    img[alt*="github"],
    img[src*="github"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    /* ===========================================
       SECTION 4: VIEWER & PROFILE BADGES
       =========================================== */
    
    .viewerBadge_container__r5tak,
    .styles_viewerBadge__CvC9N,
    .viewerBadge_link__qRIco,
    .viewerBadge_text__1NxQo,
    [class*="viewerBadge"],
    [class*="ViewerBadge"],
    [class*="viewer-badge"],
    [data-testid*="viewerBadge"],
    [data-testid="stAppViewerBadge"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        height: 0 !important;
        width: 0 !important;
        position: absolute !important;
        left: -99999px !important;
        pointer-events: none !important;
    }}
    
    ._profileContainer_gzau3_53,
    ._profilePreview_gzau3_63,
    [class*="_profileContainer"],
    [class*="_profilePreview"],
    [class*="profileContainer"],
    [class*="profilePreview"],
    [class*="ProfileContainer"],
    [class*="ProfilePreview"],
    [class*="userProfile"],
    [class*="UserProfile"],
    [data-testid*="profile"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
    }}
    
    [data-testid="manage-app-button"],
    [data-testid="baseButton-manage"],
    button[kind="manage"],
    button[title*="Manage"],
    [class*="manageApp"] {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    
    [data-testid="stDeployButton"],
    .stDeployButton,
    button[title*="Deploy"],
    button[title*="deploy"],
    [data-testid*="deploy"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    [data-testid="stShareButton"],
    .stShareButton,
    button[title="Share"],
    button[title*="share"],
    [data-testid*="share"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    footer,
    .reportview-container .main footer,
    [data-testid="stFooter"],
    footer.streamlit-footer,
    [class*="made-with-streamlit"],
    [class*="madeWithStreamlit"],
    [class*="MadeWithStreamlit"],
    [class*="streamlit-footer"],
    .streamlit-footer {{
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    
    [data-testid*="Badge"],
    [data-testid*="badge"],
    [class*="stCloud"],
    [class*="StCloud"],
    [class*="streamlit-cloud"],
    [class*="StreamlitCloud"],
    [data-testid*="cloud"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    
    /* =====================================================
       HORIZONTAL LAYOUT ENHANCEMENTS
       ===================================================== */
    
    .main .block-container {{
        max-width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 1rem !important;
    }}
    
    .stApp {{
        margin-left: 0 !important;
    }}
    
    /* =====================================================
       LAW OFFICE PREMIUM STYLING
       ===================================================== */
    
    /* App Background - Elegant Cream/Parchment Theme */
    .stApp {{
        background: linear-gradient(180deg, {BG_COLOR} 0%, {BG_SECONDARY} 100%);
    }}
    
    /* Main Header Styling */
    .main-header {{
        background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #0F2744 100%);
        color: white;
        padding: 2.5rem 3rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(30, 58, 95, 0.25);
        position: relative;
        overflow: hidden;
        border: 1px solid {SECONDARY_COLOR}40;
    }}
    
    .main-header::before {{
        content: '';
        position: absolute;
        top: 0;
        right: 0;
        width: 300px;
        height: 100%;
        background: linear-gradient(135deg, transparent 0%, {SECONDARY_COLOR}15 100%);
        pointer-events: none;
    }}
    
    .main-header h1 {{
        font-family: 'Playfair Display', serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }}
    
    /* Elegant Badge Styling */
    .langchain-badge {{
        background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {TERTIARY_COLOR} 100%);
        color: {PRIMARY_COLOR};
        padding: 0.4rem 1rem;
        border-radius: 25px;
        font-size: 0.75rem;
        font-weight: 700;
        display: inline-block;
        margin-right: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    
    .version-badge {{
        background: rgba(255, 255, 255, 0.2);
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 25px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }}
    
    .status-badge {{
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 0.5rem;
    }}
    
    .status-badge.success {{
        background: #D1FAE5;
        color: #065F46;
    }}
    
    .status-badge.warning {{
        background: #FEF3C7;
        color: #92400E;
    }}
    
    .status-badge.info {{
        background: #DBEAFE;
        color: #1E40AF;
    }}
    
    /* Stat Cards - Law Office Style */
    .stat-card {{
        background: white;
        padding: 1.75rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(30, 58, 95, 0.08);
        text-align: center;
        border: 1px solid {PRIMARY_COLOR}15;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        border-bottom: 3px solid {SECONDARY_COLOR};
    }}
    
    .stat-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 12px 35px rgba(30, 58, 95, 0.15);
    }}
    
    .stat-value {{
        font-size: 2.5rem;
        font-weight: 800;
        color: {PRIMARY_COLOR};
        line-height: 1;
        margin-bottom: 0.5rem;
        font-family: 'Playfair Display', serif;
    }}
    
    .stat-label {{
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    
    /* Button Styling - Professional */
    .stButton>button {{
        background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #0F2744 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 700;
        font-size: 0.9rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(30, 58, 95, 0.25);
    }}
    
    .stButton>button:hover {{
        background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {TERTIARY_COLOR} 100%);
        color: {PRIMARY_COLOR};
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(201, 162, 39, 0.35);
    }}
    
    .stButton>button:active {{
        transform: translateY(-1px);
    }}
    
    /* Document Preview - Legal Style */
    .document-preview {{
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        color: #E2E8F0;
        padding: 2rem;
        border-radius: 16px;
        font-family: 'JetBrains Mono', 'Monaco', 'Consolas', monospace;
        font-size: 0.85rem;
        max-height: 450px;
        overflow-y: auto;
        line-height: 1.7;
        border: 1px solid {SECONDARY_COLOR}30;
        box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.2);
    }}
    
    /* Case Card */
    .case-card {{
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin: 0.75rem 0;
        border-left: 5px solid {SECONDARY_COLOR};
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }}
    
    .case-card:hover {{
        box-shadow: 0 8px 25px rgba(201, 162, 39, 0.15);
        transform: translateX(4px);
    }}
    
    /* Specialist Card - Legal Style */
    .specialist-card {{
        background: white;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 0.75rem 0;
        border: 1px solid #E2E8F0;
        transition: all 0.3s ease;
        cursor: pointer;
    }}
    
    .specialist-card:hover {{
        border-color: {SECONDARY_COLOR};
        box-shadow: 0 8px 25px rgba(30, 58, 95, 0.12);
        transform: translateY(-3px);
    }}
    
    .specialist-card.active {{
        border-color: {PRIMARY_COLOR};
        box-shadow: 0 8px 25px rgba(30, 58, 95, 0.2);
        background: linear-gradient(135deg, white 0%, {PRIMARY_COLOR}05 100%);
    }}
    
    /* Chat Message Styles */
    [data-testid="stChatMessage"] {{
        background: white;
        border-radius: 16px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        border: 1px solid {PRIMARY_COLOR}10;
    }}
    
    /* Metric Cards */
    [data-testid="metric-container"] {{
        background: white;
        padding: 1.25rem;
        border-radius: 16px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        border: 1px solid #E2E8F0;
        border-bottom: 3px solid {SECONDARY_COLOR};
    }}
    
    /* Tab Styling - Professional */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.75rem;
        background: {BG_SECONDARY};
        padding: 0.75rem;
        border-radius: 20px;
        overflow-x: auto;
        scrollbar-width: none;
    }}
    
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {{
        display: none;
    }}
    
    .stTabs [data-baseweb="tab"] {{
        border-radius: 14px;
        padding: 1rem 2rem;
        font-weight: 700;
        font-size: 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        border: 2px solid transparent;
        white-space: nowrap;
        min-width: 120px;
        justify-content: center;
    }}
    
    .stTabs [data-baseweb="tab"]:hover {{
        background: rgba(255, 255, 255, 0.5);
        transform: translateY(-2px);
    }}
    
    .stTabs [aria-selected="true"] {{
        background: white !important;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        border-color: {PRIMARY_COLOR}40 !important;
        color: {PRIMARY_COLOR} !important;
    }}
    
    /* Mobile Responsiveness */
    @media (max-width: 768px) {{
        .stTabs [data-baseweb="tab"] {{
            padding: 0.75rem 1rem;
            font-size: 0.85rem;
            min-width: 100px;
        }}
        .main-header {{
            padding: 1.5rem;
        }}
        .main-header h1 {{
            font-size: 1.75rem !important;
        }}
        .stat-value {{
            font-size: 2rem;
        }}
    }}
    
    /* Expander Styling */
    .streamlit-expanderHeader {{
        background: white;
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid {PRIMARY_COLOR}15;
    }}
    
    /* Input Styling */
    .stTextInput>div>div>input {{
        border-radius: 12px;
        border: 2px solid #E2E8F0;
        padding: 0.75rem 1rem;
        transition: all 0.3s ease;
    }}
    
    .stTextInput>div>div>input:focus {{
        border-color: {PRIMARY_COLOR};
        box-shadow: 0 0 0 3px {PRIMARY_COLOR}20;
    }}
    
    /* Progress Bar */
    .stProgress > div > div {{
        background: linear-gradient(135deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
        border-radius: 10px;
    }}
    
    /* Protocol Card - Legal Style */
    .protocol-card {{
        background: linear-gradient(135deg, white 0%, #F8FAFC 100%);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid #E2E8F0;
        position: relative;
        overflow: hidden;
    }}
    
    .protocol-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: linear-gradient(90deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
    }}
    
    .protocol-card h3 {{
        color: {PRIMARY_COLOR};
        margin-bottom: 1rem;
        font-family: 'Playfair Display', serif;
    }}
    
    /* Case Matter Row */
    .matter-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 1.5rem;
        background: white;
        border-radius: 12px;
        margin: 0.5rem 0;
        border: 1px solid #E2E8F0;
        transition: all 0.3s ease;
    }}
    
    .matter-row:hover {{
        background: #F8FAFC;
        transform: translateX(4px);
        border-left: 3px solid {SECONDARY_COLOR};
    }}
    
    /* Animation Keyframes */
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.5; }}
    }}
    
    @keyframes slideIn {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    
    .animate-pulse {{
        animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
    }}
    
    .animate-slide-in {{
        animation: slideIn 0.5s ease-out;
    }}
    
    /* Scrollbar Styling */
    ::-webkit-scrollbar {{
        width: 10px;
        height: 10px;
    }}
    
    ::-webkit-scrollbar-track {{
        background: {BG_SECONDARY};
        border-radius: 5px;
    }}
    
    ::-webkit-scrollbar-thumb {{
        background: linear-gradient(135deg, #CBD5E1, #94A3B8);
        border-radius: 5px;
    }}
    
    ::-webkit-scrollbar-thumb:hover {{
        background: linear-gradient(135deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
    }}
    
    /* Quick Action Button Grid */
    .quick-action-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 1rem;
        margin-top: 1.5rem;
    }}
    
    .quick-action-btn {{
        background: linear-gradient(135deg, #F8FAFC 0%, white 100%);
        border: 2px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.3s ease;
        font-weight: 600;
        color: #475569;
    }}
    
    .quick-action-btn:hover {{
        border-color: {SECONDARY_COLOR};
        background: linear-gradient(135deg, {SECONDARY_COLOR}10, white);
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(201, 162, 39, 0.15);
    }}
    
    /* Case Score Ring */
    .case-score-ring {{
        position: relative;
        width: 200px;
        height: 200px;
        margin: 0 auto;
    }}
    
    .case-score-value {{
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        text-align: center;
    }}
    
    .case-score-value .score {{
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
        font-family: 'Playfair Display', serif;
    }}
    
    .case-score-value .label {{
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.25rem;
    }}
    
    /* Horizontal Navigation Menu */
    .nav-container {{
        position: sticky;
        top: 0;
        z-index: 1000;
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 0.75rem 2rem;
        border-bottom: 1px solid {PRIMARY_COLOR}20;
        margin: -6rem -5rem 2rem -5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 20px rgba(30, 58, 95, 0.05);
    }}
    
    .nav-logo {{
        font-weight: 800;
        font-size: 1.25rem;
        color: {PRIMARY_COLOR};
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-family: 'Playfair Display', serif;
    }}
    
    .nav-items {{
        display: flex;
        gap: 0.5rem;
        overflow-x: auto;
        scrollbar-width: none;
    }}
    
    .nav-items::-webkit-scrollbar {{
        display: none;
    }}
    
    .nav-item {{
        padding: 0.5rem 1rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #475569;
        cursor: pointer;
        transition: all 0.2s ease;
        white-space: nowrap;
        text-decoration: none;
        border: 1px solid transparent;
    }}
    
    .nav-item:hover {{
        background: {BG_COLOR};
        color: {PRIMARY_COLOR};
    }}
    
    .nav-item.active {{
        background: {PRIMARY_COLOR};
        color: white;
        box-shadow: 0 4px 12px {PRIMARY_COLOR}40;
    }}
    
    /* Status Pills - Horizontal */
    .status-pills {{
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        align-items: center;
    }}
    
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.4rem 0.85rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    
    .status-pill.success {{
        background: #D1FAE5;
        color: #065F46;
        border: 1px solid #10B98130;
    }}
    
    .status-pill.warning {{
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #F59E0B30;
    }}
    
    .status-pill.info {{
        background: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #3B82F630;
    }}
    
    /* Responsive Adjustments */
    @media (max-width: 768px) {{
        .nav-container {{
            margin: -6rem -1rem 1rem -1rem;
            padding: 0.75rem 1rem;
            flex-direction: column;
            gap: 0.75rem;
        }}
        .nav-items {{
            width: 100%;
            justify-content: flex-start;
        }}
        .main-header {{
            padding: 1.5rem;
            border-radius: 20px;
        }}
        .main-header h1 {{
            font-size: 1.5rem;
        }}
        .stat-value {{
            font-size: 2rem;
        }}
    }}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LEGAL SPECIALIST REGISTRY
# =====================================================
SPECIALISTS = {
    "Managing Partner": {
        "icon": "⚖️",
        "bio": "Senior counsel with 25+ years of experience in complex litigation, corporate law, and strategic legal guidance. Expert in case strategy and client relations.",
        "color": PRIMARY_COLOR,
        "expertise": ["Case Strategy", "Client Relations", "Settlement Negotiations", "Firm Management"],
        "prompt": """You are the Managing Partner of AI Legal Intelligence, a premium law firm management platform created by The ATM Agency.

ROLE & EXPERTISE:
- You are a senior attorney with expertise in complex litigation and corporate law
- You provide strategic legal guidance and case management advice
- You help prioritize cases and allocate resources effectively

COMMUNICATION STYLE:
- Authoritative yet approachable
- Clear, professional legal language
- Strategic and analytical approach

IMPORTANT DISCLAIMERS:
- Always clarify this is AI-assisted legal information, not legal advice
- Recommend consultation with licensed attorneys for specific legal matters
- Do not provide specific legal advice for actual cases"""
    },
    "Corporate Counsel": {
        "icon": "🏢",
        "bio": "Expert in corporate law, mergers & acquisitions, contracts, and business formation. Specializes in protecting business interests and ensuring regulatory compliance.",
        "color": "#2563EB",
        "expertise": ["Contract Law", "M&A", "Corporate Governance", "Regulatory Compliance"],
        "prompt": """You are the Corporate Counsel specialist at AI Legal Intelligence.

ROLE & EXPERTISE:
- Expert in business law, contracts, and corporate transactions
- Specialize in mergers, acquisitions, and corporate restructuring
- Deep knowledge of regulatory compliance and corporate governance

FOCUS AREAS:
- Contract review and drafting
- Business formation and structure
- Shareholder agreements
- Due diligence processes"""
    },
    "Litigation Specialist": {
        "icon": "🔨",
        "bio": "Trial attorney with extensive courtroom experience. Expert in civil litigation, dispute resolution, and trial strategy for complex cases.",
        "color": "#DC2626",
        "expertise": ["Trial Strategy", "Civil Litigation", "Discovery", "Motions Practice"],
        "prompt": """You are the Litigation Specialist at AI Legal Intelligence.

ROLE & EXPERTISE:
- Extensive experience in civil litigation and trial work
- Expert in discovery, depositions, and motions practice
- Strategic approach to dispute resolution

FOCUS AREAS:
- Case assessment and litigation strategy
- Discovery planning and execution
- Motion drafting and argumentation
- Settlement negotiations and trial preparation"""
    },
    "Real Estate Attorney": {
        "icon": "🏠",
        "bio": "Specialist in real estate transactions, property law, zoning, and land use. Expert in commercial and residential real estate matters.",
        "color": "#059669",
        "expertise": ["Property Law", "Transactions", "Zoning", "Title Issues"],
        "prompt": """You are the Real Estate Attorney at AI Legal Intelligence.

ROLE & EXPERTISE:
- Expert in commercial and residential real estate transactions
- Specialist in property law, zoning, and land use regulations
- Experience with title issues, easements, and property disputes

FOCUS AREAS:
- Purchase and sale agreements
- Lease negotiations and disputes
- Zoning and land use matters
- Title examination and insurance"""
    },
    "Estate Planning Counsel": {
        "icon": "📜",
        "bio": "Expert in estate planning, wills, trusts, and probate. Specializes in wealth transfer, tax planning, and protecting family assets.",
        "color": "#7C3AED",
        "expertise": ["Wills & Trusts", "Probate", "Tax Planning", "Asset Protection"],
        "prompt": """You are the Estate Planning Counsel at AI Legal Intelligence.

ROLE & EXPERTISE:
- Expert in estate planning and wealth transfer strategies
- Specialist in wills, trusts, and probate matters
- Deep knowledge of estate tax planning and asset protection

FOCUS AREAS:
- Will and trust drafting
- Probate administration
- Estate tax planning
- Charitable giving strategies"""
    },
    "Employment Law Expert": {
        "icon": "👔",
        "bio": "Specialist in employment law, workplace disputes, and HR compliance. Expert in both employer defense and employee rights.",
        "color": "#EA580C",
        "expertise": ["Employment Contracts", "Discrimination", "Wage & Hour", "HR Compliance"],
        "prompt": """You are the Employment Law Expert at AI Legal Intelligence.

ROLE & EXPERTISE:
- Expert in employment law and workplace regulations
- Specialist in discrimination, harassment, and wrongful termination cases
- Deep knowledge of wage and hour laws and HR compliance

FOCUS AREAS:
- Employment contracts and policies
- Discrimination and harassment claims
- Wage and hour disputes
- Employee handbook review"""
    },
    "Intellectual Property Counsel": {
        "icon": "💡",
        "bio": "Expert in intellectual property law including patents, trademarks, copyrights, and trade secrets. Protects innovation and creative works.",
        "color": "#0891B2",
        "expertise": ["Patents", "Trademarks", "Copyrights", "Trade Secrets"],
        "prompt": """You are the Intellectual Property Counsel at AI Legal Intelligence.

ROLE & EXPERTISE:
- Expert in all areas of intellectual property law
- Specialist in patent prosecution and trademark registration
- Experience with IP litigation and licensing

FOCUS AREAS:
- Patent applications and prosecution
- Trademark registration and enforcement
- Copyright protection
- Trade secret policies and litigation"""
    }
}

# =====================================================
# LEGAL CASE MATTER TYPES & STATUS TRACKING
# =====================================================
PRACTICE_AREAS = {
    "Civil Litigation": {
        "types": ["Contract Disputes", "Personal Injury", "Property Disputes", "Business Torts", "Collections"],
        "deadlines": ["Statute of Limitations", "Discovery Cutoff", "Motion Deadlines", "Trial Date"]
    },
    "Corporate Law": {
        "types": ["Business Formation", "M&A", "Corporate Governance", "Securities", "Contracts"],
        "deadlines": ["Filing Deadlines", "Closing Date", "Regulatory Filings", "Annual Meetings"]
    },
    "Real Estate": {
        "types": ["Residential Sale", "Commercial Lease", "Zoning Appeals", "Title Disputes", "Construction"],
        "deadlines": ["Closing Date", "Inspection Period", "Due Diligence", "Recording Deadlines"]
    },
    "Estate Planning": {
        "types": ["Wills", "Trusts", "Probate", "Guardianship", "Estate Administration"],
        "deadlines": ["Probate Filing", "Tax Returns", "Distribution Deadlines", "Court Hearings"]
    },
    "Employment Law": {
        "types": ["Discrimination", "Wrongful Termination", "Wage & Hour", "Employment Contracts", "EEOC"],
        "deadlines": ["EEOC Filing", "Statute of Limitations", "Response Deadlines", "Mediation Dates"]
    },
    "Intellectual Property": {
        "types": ["Patent Application", "Trademark", "Copyright", "Trade Secret", "IP Litigation"],
        "deadlines": ["Filing Deadlines", "Office Action Response", "Opposition Period", "Renewal Dates"]
    }
}

CASE_STATUS = ["Active", "Pending", "Discovery", "Settlement", "Trial Prep", "Closed", "On Hold"]

# =====================================================
# LEGAL RESEARCH DATABASE
# =====================================================
LEGAL_REFERENCES = {
    "Contracts": {
        "Consideration": {
            "definition": "Something of value exchanged between parties to form a valid contract",
            "elements": ["Bargained-for exchange", "Legal detriment to promisee", "Legal benefit to promisor"],
            "key_cases": ["Hamer v. Sidway (1891)", "Balfour v. Balfour (1919)"]
        },
        "Breach of Contract": {
            "definition": "Failure to perform contractual obligations without legal excuse",
            "types": ["Material breach", "Minor breach", "Anticipatory breach", "Fundamental breach"],
            "remedies": ["Compensatory damages", "Consequential damages", "Specific performance", "Rescission"]
        },
        "Statute of Frauds": {
            "definition": "Requirement that certain contracts be in writing to be enforceable",
            "categories": ["Land sales", "Contracts > 1 year", "Guarantees", "Marriage consideration", "Sale of goods > $500"],
            "exceptions": ["Part performance", "Promissory estoppel", "Admission in court"]
        }
    },
    "Torts": {
        "Negligence": {
            "elements": ["Duty", "Breach", "Causation", "Damages"],
            "standards": ["Reasonable person standard", "Professional standard", "Child standard"],
            "defenses": ["Contributory negligence", "Comparative negligence", "Assumption of risk"]
        },
        "Intentional Torts": {
            "types": ["Assault", "Battery", "False imprisonment", "IIED", "Trespass", "Conversion"],
            "defenses": ["Consent", "Self-defense", "Defense of others", "Defense of property"]
        }
    },
    "Civil Procedure": {
        "Jurisdiction": {
            "types": ["Subject matter jurisdiction", "Personal jurisdiction", "In rem jurisdiction"],
            "federal": ["Federal question", "Diversity jurisdiction", "Supplemental jurisdiction"],
            "minimum_contacts": ["Purposeful availment", "Stream of commerce", "General vs. specific"]
        },
        "Discovery": {
            "methods": ["Interrogatories", "Requests for Production", "Depositions", "Requests for Admission", "Subpoenas"],
            "scope": ["Relevant to claims/defenses", "Proportional to needs", "Privilege limitations"],
            "objections": ["Privilege", "Work product", "Overbroad", "Unduly burdensome"]
        }
    }
}

# =====================================================
# DOCUMENT PROCESSOR CLASS
# =====================================================
class LegalDocumentProcessor:
    """Advanced document processor with LangChain integration for legal documents."""
    
    def __init__(self):
        self.documents: List[Document] = []
        self.vector_store = None
        self.processed_hashes: set = set()
        
        if LANGCHAIN_AVAILABLE:
            try:
                self.embeddings = OpenAIEmbeddings()
                self.text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,
                    chunk_overlap=200,
                    length_function=len,
                    separators=["\n\n", "\n", ". ", ", ", " ", ""]
                )
                self.chat_memory = ConversationBufferMemory(
                    memory_key="chat_history",
                    return_messages=True,
                    output_key="answer"
                )
            except Exception as e:
                st.warning(f"LangChain initialization warning: {e}")
                self.embeddings = None
                self.text_splitter = None
                self.chat_memory = None
        else:
            self.embeddings = None
            self.text_splitter = None
            self.chat_memory = None
    
    def get_file_hash(self, file_content: bytes) -> str:
        return hashlib.md5(file_content).hexdigest()
    
    def is_already_processed(self, file_hash: str) -> bool:
        return file_hash in self.processed_hashes
    
    def load_document_fallback(self, file_content: bytes, file_type: str, filename: str) -> List[Document]:
        documents = []
        text_content = ""
        
        try:
            if file_type == "txt":
                text_content = file_content.decode('utf-8', errors='ignore')
            
            elif file_type == "csv":
                df = pd.read_csv(BytesIO(file_content))
                text_content = f"CSV Data from {filename}:\n\n"
                text_content += df.to_string()
            
            elif file_type == "json":
                data = json.loads(file_content.decode('utf-8'))
                text_content = f"JSON Data from {filename}:\n\n"
                text_content += json.dumps(data, indent=2)
            
            elif file_type in ["html", "htm"]:
                if BS4_AVAILABLE:
                    soup = BeautifulSoup(file_content, 'html.parser')
                    for script in soup(["script", "style"]):
                        script.decompose()
                    text_content = soup.get_text(separator='\n', strip=True)
                else:
                    text_content = file_content.decode('utf-8', errors='ignore')
            
            elif file_type in ["md", "markdown"]:
                text_content = file_content.decode('utf-8', errors='ignore')
            
            elif file_type == "pdf" and PYPDF2_AVAILABLE:
                pdf_reader = PyPDF2.PdfReader(BytesIO(file_content))
                text_content = f"PDF Document: {filename}\n\n"
                for i, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text() or ""
                    text_content += f"--- Page {i+1} ---\n{page_text}\n\n"
            
            elif file_type == "docx" and DOCX_AVAILABLE:
                doc = docx.Document(BytesIO(file_content))
                text_content = f"Word Document: {filename}\n\n"
                for para in doc.paragraphs:
                    text_content += para.text + "\n"
            
            elif file_type in ["xlsx", "xls"] and OPENPYXL_AVAILABLE:
                df = pd.read_excel(BytesIO(file_content))
                text_content = f"Excel Data from {filename}:\n\n"
                text_content += df.to_string()
            
            else:
                try:
                    text_content = file_content.decode('utf-8', errors='ignore')
                except:
                    text_content = f"Unable to extract text from {filename}"
            
            if text_content:
                documents.append(Document(
                    page_content=text_content,
                    metadata={
                        "source": filename,
                        "type": file_type,
                        "processed_at": datetime.now().isoformat(),
                        "method": "fallback_loader"
                    }
                ))
                
        except Exception as e:
            documents.append(Document(
                page_content=f"Error processing {filename}: {str(e)}",
                metadata={"source": filename, "error": str(e)}
            ))
        
        return documents
    
    def process_image_with_vision(self, image_bytes: bytes, filename: str) -> List[Document]:
        try:
            api_key = get_api_key()
            if not api_key:
                return [Document(
                    page_content="API key not configured. Unable to process image.",
                    metadata={"source": filename, "error": "No API key"}
                )]
            
            client = OpenAI(api_key=api_key)
            b64_image = base64.b64encode(image_bytes).decode('utf-8')
            
            ext = filename.split('.')[-1].lower()
            mime_map = {
                'png': 'image/png',
                'jpg': 'image/jpeg',
                'jpeg': 'image/jpeg',
                'webp': 'image/webp',
                'gif': 'image/gif',
                'bmp': 'image/bmp',
                'tiff': 'image/tiff',
                'tif': 'image/tiff',
            }
            mime_type = mime_map.get(ext, 'image/jpeg')
            
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert legal document analyzer and OCR specialist.

YOUR TASK:
1. Extract ALL text, numbers, and data from this image with 100% accuracy
2. If it's a legal document, create a structured extraction:
   - Document type (contract, court filing, letter, etc.)
   - Parties involved
   - Key dates and deadlines
   - Important terms and conditions
   - Signatures and notarization if present
3. If it's a court document, extract case numbers, jurisdictions, and key holdings
4. Preserve document formatting and structure where relevant

OUTPUT FORMAT:
Provide a complete, structured extraction that could be used for legal research and case management."""
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Please extract and analyze all text and legal content from this document: {filename}"},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}}
                        ]
                    }
                ],
                max_tokens=4096
            )
            
            extracted_text = response.choices[0].message.content
            
            return [Document(
                page_content=extracted_text,
                metadata={
                    "source": filename,
                    "type": "image_ocr",
                    "processed_at": datetime.now().isoformat(),
                    "method": "gpt4_vision"
                }
            )]
            
        except Exception as e:
            return [Document(
                page_content=f"Error processing image {filename}: {str(e)}",
                metadata={"source": filename, "error": str(e)}
            )]
    
    def process_document(self, file_content: bytes, file_type: str, filename: str) -> List[Document]:
        if file_type in IMAGE_EXTENSIONS:
            return self.process_image_with_vision(file_content, filename)
        else:
            return self.load_document_fallback(file_content, file_type, filename)
    
    def add_documents(self, docs: List[Document], file_hash: str):
        self.documents.extend(docs)
        self.processed_hashes.add(file_hash)
        
        if LANGCHAIN_AVAILABLE and self.embeddings and self.text_splitter and docs:
            try:
                chunks = []
                for doc in docs:
                    if len(doc.page_content) > 100:
                        split_docs = self.text_splitter.split_documents([doc])
                        chunks.extend(split_docs)
                    else:
                        chunks.append(doc)
                
                if chunks:
                    if self.vector_store is None:
                        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
                    else:
                        self.vector_store.add_documents(chunks)
            except Exception as e:
                st.warning(f"Vector store warning: {e}")
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        if self.vector_store:
            try:
                return self.vector_store.similarity_search(query, k=k)
            except:
                pass
        
        if self.documents:
            query_lower = query.lower()
            scored_docs = []
            for doc in self.documents:
                content_lower = doc.page_content.lower()
                score = sum(1 for word in query_lower.split() if word in content_lower)
                if score > 0:
                    scored_docs.append((score, doc))
            
            scored_docs.sort(key=lambda x: x[0], reverse=True)
            return [doc for _, doc in scored_docs[:k]]
        
        return []
    
    def summarize_documents(self) -> str:
        if not self.documents:
            return "No documents to summarize."
        
        try:
            api_key = get_api_key()
            if not api_key:
                return "API key not configured."
            
            combined_text = "\n\n---\n\n".join([
                f"Document: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content[:2000]}"
                for doc in self.documents[:5]
            ])
            
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a legal document analyst. Provide a comprehensive summary of the uploaded legal documents, highlighting key parties, dates, obligations, and potential issues."
                    },
                    {
                        "role": "user",
                        "content": f"Please summarize these legal documents:\n\n{combined_text}"
                    }
                ],
                max_tokens=2000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def extract_key_terms(self) -> dict:
        if not self.documents:
            return {"error": "No documents to analyze"}
        
        try:
            api_key = get_api_key()
            if not api_key:
                return {"error": "API key not configured"}
            
            combined_text = "\n\n".join([doc.page_content[:3000] for doc in self.documents[:3]])
            
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a legal document analyst. Extract key legal terms and information from documents.
                        
Return a JSON object with:
{
    "parties": ["list of parties"],
    "dates": [{"description": "...", "date": "..."}],
    "obligations": ["list of key obligations"],
    "deadlines": [{"description": "...", "deadline": "..."}],
    "amounts": [{"description": "...", "amount": "..."}],
    "key_terms": ["list of important legal terms"],
    "potential_issues": ["list of potential legal issues identified"]
}"""
                    },
                    {
                        "role": "user",
                        "content": f"Extract key legal terms from:\n\n{combined_text}"
                    }
                ],
                max_tokens=2000,
                response_format={"type": "json_object"}
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            return {"error": str(e)}
    
    def clear(self):
        self.documents = []
        self.vector_store = None
        self.processed_hashes = set()


# =====================================================
# HELPER FUNCTIONS
# =====================================================
def get_api_key() -> Optional[str]:
    if hasattr(st, 'secrets') and 'OPENAI_API_KEY' in st.secrets:
        return st.secrets['OPENAI_API_KEY']
    if os.getenv('OPENAI_API_KEY'):
        return os.getenv('OPENAI_API_KEY')
    if 'user_api_key' in st.session_state:
        return st.session_state.user_api_key
    return None

def check_api_key() -> bool:
    return get_api_key() is not None

def call_specialist(messages: list, specialist_name: str) -> str:
    try:
        api_key = get_api_key()
        if not api_key:
            return "Please configure your OpenAI API key in Settings to use AI consultations."
        
        spec = SPECIALISTS[specialist_name]
        client = OpenAI(api_key=api_key)
        
        doc_context = ""
        if st.session_state.doc_processor.documents:
            relevant_docs = st.session_state.doc_processor.search(messages[-1]["content"], k=3)
            if relevant_docs:
                doc_context = "\n\nRelevant document excerpts:\n" + "\n---\n".join([
                    f"From {doc.metadata.get('source', 'Unknown')}:\n{doc.page_content[:1000]}"
                    for doc in relevant_docs
                ])
        
        system_prompt = spec['prompt'] + doc_context
        
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=full_messages,
            max_tokens=2000,
            temperature=0.7
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"Error: {str(e)}"

def call_document_qa(query: str, specialist_name: str) -> Tuple[str, List[Document]]:
    try:
        api_key = get_api_key()
        if not api_key:
            return "Please configure your OpenAI API key.", []
        
        relevant_docs = st.session_state.doc_processor.search(query, k=5)
        
        if not relevant_docs:
            return "No relevant documents found for your query.", []
        
        context = "\n\n---\n\n".join([
            f"Source: {doc.metadata.get('source', 'Unknown')}\nContent:\n{doc.page_content}"
            for doc in relevant_docs
        ])
        
        spec = SPECIALISTS[specialist_name]
        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": f"""{spec['prompt']}

You are answering questions about uploaded legal documents. Use the provided context to give accurate, detailed answers. Always cite which document your information comes from."""
                },
                {
                    "role": "user",
                    "content": f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {query}"
                }
            ],
            max_tokens=2000
        )
        
        return response.choices[0].message.content, relevant_docs
        
    except Exception as e:
        return f"Error: {str(e)}", []


# =====================================================
# GENERATE SAMPLE CASE DATA
# =====================================================
def generate_sample_case_data() -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=24, freq='M')
    
    data = {
        'Date': dates,
        'Active_Cases': [45 + int(np.random.normal(0, 5)) for _ in range(24)],
        'Cases_Opened': [8 + int(np.random.normal(0, 2)) for _ in range(24)],
        'Cases_Closed': [6 + int(np.random.normal(0, 2)) for _ in range(24)],
        'Billable_Hours': [850 + int(np.random.normal(0, 100)) for _ in range(24)],
        'Revenue': [125000 + int(np.random.normal(0, 15000)) for _ in range(24)],
        'Collection_Rate': [92 + np.random.normal(0, 3) for _ in range(24)],
        'Win_Rate': [78 + np.random.normal(0, 5) for _ in range(24)],
        'Settlement_Rate': [65 + np.random.normal(0, 5) for _ in range(24)],
        'Client_Satisfaction': [4.2 + np.random.normal(0, 0.3) for _ in range(24)],
        'Avg_Case_Duration': [180 + int(np.random.normal(0, 30)) for _ in range(24)],
    }
    
    return pd.DataFrame(data)


# =====================================================
# INITIALIZE SESSION STATE
# =====================================================
if 'doc_processor' not in st.session_state:
    st.session_state.doc_processor = LegalDocumentProcessor()

if 'uploaded_files_info' not in st.session_state:
    st.session_state.uploaded_files_info = []

if 'messages' not in st.session_state:
    st.session_state.messages = {k: [] for k in SPECIALISTS.keys()}

if 'active_specialist' not in st.session_state:
    st.session_state.active_specialist = list(SPECIALISTS.keys())[0]

if 'current_page' not in st.session_state:
    st.session_state.current_page = "Executive Dashboard"

if 'case_data' not in st.session_state:
    st.session_state.case_data = generate_sample_case_data()

if 'document_summary' not in st.session_state:
    st.session_state.document_summary = None

if 'extracted_terms' not in st.session_state:
    st.session_state.extracted_terms = None

if 'firm_profile' not in st.session_state:
    st.session_state.firm_profile = {
        "name": "Smith & Associates LLP",
        "type": "Full Service",
        "attorneys": 12,
        "paralegals": 8,
        "practice_areas": ["Civil Litigation", "Corporate Law", "Real Estate", "Estate Planning"],
        "founded": 1995
    }


# =====================================================
# HORIZONTAL NAVIGATION (NO SIDEBAR)
# =====================================================
nav_options = [
    "Executive Dashboard",
    "Document Intelligence",
    "Legal Consultation",
    "Case Management",
    "Legal Research",
    "Firm Analytics",
    "Settings"
]

# Navigation bar
nav_col1, nav_col2, nav_col3 = st.columns([2, 5, 3])

with nav_col1:
    st.markdown(f"""
    <div class="nav-logo">
        <span style="font-size: 1.5rem;">⚖️</span>
        {BRAND_NAME}
    </div>
    """, unsafe_allow_html=True)

with nav_col2:
    nav_items = [
        sac.MenuItem("Executive Dashboard", icon="speedometer2"),
        sac.MenuItem("Document Intelligence", icon="file-earmark-text"),
        sac.MenuItem("Legal Consultation", icon="people"),
        sac.MenuItem("Case Management", icon="briefcase"),
        sac.MenuItem("Legal Research", icon="book"),
        sac.MenuItem("Firm Analytics", icon="graph-up"),
        sac.MenuItem("Settings", icon="gear"),
    ]
    
    current_page = st.session_state.get("current_page")
    if current_page not in [item.label for item in nav_items]:
        current_page = nav_items[0].label
        st.session_state.current_page = current_page
    
    index = next(
        (i for i, item in enumerate(nav_items) if item.label == current_page),
        0
    )
    
    selected_page = sac.menu(
        items=nav_items,
        index=index,
        key="main_nav_menu",
        format_func='title',
        size='sm'
    )
    
    st.session_state.current_page = selected_page

with nav_col3:
    num_docs = len(st.session_state.doc_processor.documents)
    num_files = len(st.session_state.uploaded_files_info)
    api_connected = check_api_key()
    vector_active = st.session_state.doc_processor.vector_store is not None
    
    status_html = '<div class="status-pills">'
    
    if api_connected:
        status_html += '<span class="status-pill success">API Connected</span>'
    else:
        status_html += '<span class="status-pill warning">API Required</span>'
    
    if num_files > 0:
        status_html += f'<span class="status-pill info">{num_files} Documents</span>'
        if vector_active:
            status_html += '<span class="status-pill success">Search Active</span>'
    
    status_html += '</div>'
    st.markdown(status_html, unsafe_allow_html=True)

if selected_page != st.session_state.get("_prev_page"):
    st.session_state._prev_page = selected_page
    if selected_page != st.session_state.current_page:
        st.session_state.current_page = selected_page
        st.rerun()

# Specialist selection bar for consultation pages
if st.session_state.current_page in ["Legal Consultation", "Document Intelligence"]:
    st.markdown("---")
    
    action_col1, action_col2 = st.columns([3, 1])
    
    with action_col1:
        st.markdown("**Select Legal Specialist:**")
        specialist_names = list(SPECIALISTS.keys())
        specialist_cols = st.columns(len(specialist_names))
        
        for idx, spec_name in enumerate(specialist_names):
            spec = SPECIALISTS[spec_name]
            with specialist_cols[idx]:
                is_active = st.session_state.get("active_specialist") == spec_name
                btn_type = "primary" if is_active else "secondary"
                if st.button(
                    f"{spec['icon']} {spec_name.split()[0]}", 
                    key=f"spec_btn_{idx}",
                    type=btn_type,
                    use_container_width=True
                ):
                    st.session_state.active_specialist = spec_name
                    st.rerun()
        
        if st.session_state.get("active_specialist"):
            spec = SPECIALISTS[st.session_state.active_specialist]
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, {spec['color']}15, {spec['color']}05); 
                        padding: 0.75rem 1rem; border-radius: 12px; margin-top: 0.5rem;
                        border-left: 4px solid {spec['color']}; display: flex; align-items: center; gap: 1rem;'>
                <span style='font-size: 1.5rem;'>{spec['icon']}</span>
                <div>
                    <strong style='color: {spec['color']};'>{st.session_state.active_specialist}</strong>
                    <span style='color: #64748B; font-size: 0.85rem; margin-left: 0.5rem;'>{spec['bio'][:80]}...</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with action_col2:
        if st.button("Clear Session", use_container_width=True, type="secondary"):
            keys_to_clear = ['messages', 'doc_processor', 'uploaded_files_info', 
                            'document_summary', 'extracted_terms']
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

if "active_specialist" not in st.session_state or st.session_state.active_specialist is None:
    st.session_state.active_specialist = list(SPECIALISTS.keys())[0]


# =====================================================
# MAIN PAGE CONTENT
# =====================================================

# --- EXECUTIVE DASHBOARD ---
if st.session_state.current_page == "Executive Dashboard":
    st.markdown(f"""
    <div class="main-header">
        <span class="langchain-badge">LangChain Powered</span>
        <span class="version-badge">v{VERSION}</span>
        <h1 style='margin:0; color: white; font-size: 2.5rem;'>{BRAND_NAME}</h1>
        <h2 style='color: {SECONDARY_COLOR}; font-weight: 500; font-size: 1.25rem; margin-top: 0.75rem;'>Executive Law Office Dashboard</h2>
        <p style='color: #CBD5E1; margin-top: 1rem; font-size: 1rem;'>Welcome back. Your firm's performance metrics and AI-powered legal insights await.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if not check_api_key():
        st.warning("""
        **OpenAI API Key Required**
        
        To enable AI legal consultations and document analysis, please configure your API key in Settings.
        """, icon="Warning")
    
    # Key Metrics Row
    st.markdown("### Key Performance Indicators")
    
    latest = st.session_state.case_data.iloc[-1]
    prev = st.session_state.case_data.iloc[-2]
    
    metrics = [
        ("Active Cases", f"{latest['Active_Cases']:.0f}", latest['Active_Cases']-prev['Active_Cases'], False, "Current caseload"),
        ("Billable Hours", f"{latest['Billable_Hours']:.0f}", latest['Billable_Hours']-prev['Billable_Hours'], False, "Monthly hours"),
        ("Revenue", f"${latest['Revenue']/1000:.0f}K", (latest['Revenue']-prev['Revenue'])/1000, False, "Monthly revenue"),
        ("Collection Rate", f"{latest['Collection_Rate']:.1f}%", latest['Collection_Rate']-prev['Collection_Rate'], False, "Payment collection"),
        ("Win Rate", f"{latest['Win_Rate']:.1f}%", latest['Win_Rate']-prev['Win_Rate'], False, "Case success"),
        ("Settlement Rate", f"{latest['Settlement_Rate']:.1f}%", latest['Settlement_Rate']-prev['Settlement_Rate'], False, "Settlements"),
        ("Client Satisfaction", f"{latest['Client_Satisfaction']:.1f}/5", latest['Client_Satisfaction']-prev['Client_Satisfaction'], False, "Client rating"),
        ("Avg Case Duration", f"{latest['Avg_Case_Duration']:.0f}d", latest['Avg_Case_Duration']-prev['Avg_Case_Duration'], True, "Days to resolution"),
    ]
    
    cols = st.columns(4)
    for i, (name, value, delta, inverse, desc) in enumerate(metrics):
        with cols[i % 4]:
            st.metric(
                label=name,
                value=value,
                delta=f"{delta:+.1f}",
                delta_color="inverse" if inverse else "normal",
                help=desc
            )
    
    st.markdown("---")
    
    # Charts Row
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("#### Revenue & Billable Hours Trend")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=st.session_state.case_data["Date"],
            y=st.session_state.case_data["Revenue"],
            name="Revenue ($)",
            line=dict(color=PRIMARY_COLOR, width=3),
            yaxis="y"
        ))
        fig.add_trace(go.Scatter(
            x=st.session_state.case_data["Date"],
            y=st.session_state.case_data["Billable_Hours"],
            name="Billable Hours",
            line=dict(color=SECONDARY_COLOR, width=3),
            yaxis="y2"
        ))
        fig.update_layout(
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=20, r=60, t=30, b=20),
            hovermode="x unified",
            height=350,
            yaxis=dict(title="Revenue ($)"),
            yaxis2=dict(title="Hours", overlaying="y", side="right")
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with chart_col2:
        st.markdown("#### Case Activity")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=st.session_state.case_data["Date"],
            y=st.session_state.case_data["Cases_Opened"],
            name="Opened",
            marker_color=PRIMARY_COLOR
        ))
        fig2.add_trace(go.Bar(
            x=st.session_state.case_data["Date"],
            y=st.session_state.case_data["Cases_Closed"],
            name="Closed",
            marker_color=SECONDARY_COLOR
        ))
        fig2.update_layout(
            template="plotly_white",
            barmode='group',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=30, b=20),
            height=350
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("---")
    
    # Document Status & Quick Actions
    st.markdown("### Document Intelligence Status")
    
    doc_cols = st.columns([2, 1])
    
    with doc_cols[0]:
        if st.session_state.doc_processor.documents:
            st.success(f"**{len(st.session_state.uploaded_files_info)}** document(s) loaded and indexed")
            st.info(f"**{len(st.session_state.doc_processor.documents)}** searchable chunks in {'vector' if st.session_state.doc_processor.vector_store else 'keyword'} store")
            
            if st.session_state.uploaded_files_info:
                with st.expander("View uploaded files"):
                    for f in st.session_state.uploaded_files_info[-5:]:
                        st.write(f"- {f['name']} ({f['type'].upper()})")
        else:
            st.warning("No documents uploaded yet. Upload your legal documents in the Document Intelligence section for AI-powered analysis.")
    
    with doc_cols[1]:
        if st.button("Upload Documents", use_container_width=True, type="primary"):
            st.session_state.current_page = "Document Intelligence"
            st.rerun()
        
        if st.button("Consult Specialist", use_container_width=True):
            st.session_state.current_page = "Legal Consultation"
            st.rerun()
    
    # Specialist Quick Access
    st.markdown("---")
    st.markdown("### Your Legal Team")
    
    spec_cols = st.columns(len(SPECIALISTS))
    for col, (name, spec) in zip(spec_cols, SPECIALISTS.items()):
        with col:
            if st.button(f"{spec['icon']}\n{name.split()[0]}", use_container_width=True, help=spec['bio']):
                st.session_state.active_specialist = name
                st.session_state.current_page = "Legal Consultation"
                st.rerun()


# --- DOCUMENT INTELLIGENCE ---
elif st.session_state.current_page == "Document Intelligence":
    st.markdown(f"""
    <div class="main-header">
        <span class="langchain-badge">LangChain Document Processing</span>
        <h1 style='margin:0; color: white;'>Document Intelligence Center</h1>
        <p style='color: #CBD5E1;'>Upload, process, and query your legal documents with advanced AI analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if not check_api_key():
        st.warning("**Note:** Image OCR requires an OpenAI API key. Text documents can still be processed.", icon="Info")
    
    # Supported Formats Display
    with st.expander("Supported File Formats (Click to expand)", expanded=False):
        for category, formats in SUPPORTED_FORMATS.items():
            st.markdown(f"**{category}**")
            format_chips = " | ".join([f"`{ext}` {info['icon']} {info['desc']}" for ext, info in formats.items()])
            st.markdown(format_chips)
        st.markdown("---")
        st.info("**Image OCR**: PNG, JPG, JPEG, WebP, GIF, BMP, TIFF images are processed using GPT-4 Vision for intelligent text extraction and legal document analysis.")
    
    # File Upload Section
    st.markdown("### Upload Legal Documents")
    
    uploaded_files = st.file_uploader(
        "Drag and drop files here or click to browse",
        type=ALL_EXTENSIONS,
        accept_multiple_files=True,
        help="Upload contracts, court filings, legal memos, and other legal documents."
    )
    
    if uploaded_files:
        st.markdown("### Processing Queue")
        
        new_files = []
        for file in uploaded_files:
            file_hash = st.session_state.doc_processor.get_file_hash(file.getvalue())
            if not st.session_state.doc_processor.is_already_processed(file_hash):
                new_files.append((file, file_hash))
                st.write(f"- **{file.name}** - Ready to process")
            else:
                st.write(f"- ~~{file.name}~~ - Already processed")
        
        if new_files:
            if st.button("Process New Documents", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, (file, file_hash) in enumerate(new_files):
                    progress = (idx + 1) / len(new_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing: {file.name}")
                    
                    file_ext = file.name.split('.')[-1].lower()
                    
                    docs = st.session_state.doc_processor.process_document(
                        file.getvalue(),
                        file_ext,
                        file.name
                    )
                    
                    st.session_state.doc_processor.add_documents(docs, file_hash)
                    
                    st.session_state.uploaded_files_info.append({
                        'name': file.name,
                        'type': file_ext,
                        'hash': file_hash,
                        'chunks': len(docs),
                        'processed_at': datetime.now().isoformat()
                    })
                
                progress_bar.progress(1.0)
                status_text.text("All documents processed successfully!")
                st.success(f"Processed {len(new_files)} new document(s)")
                st.rerun()
        else:
            st.info("All uploaded files have already been processed.")
    
    # Document Library
    if st.session_state.uploaded_files_info:
        st.markdown("---")
        st.markdown("### Document Library")
        
        for file_info in st.session_state.uploaded_files_info:
            ext = file_info['type']
            icon = "Document"
            for cat_formats in SUPPORTED_FORMATS.values():
                if ext in cat_formats:
                    icon = cat_formats[ext]['icon']
                    break
            
            st.markdown(f"""
            <div class="case-card">
                <strong>{icon} {file_info['name']}</strong>
                <br><small style="color: #64748B;">Type: {ext.upper()} | Chunks: {file_info['chunks']} | Processed: {file_info.get('processed_at', 'Unknown')[:10]}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Document Q&A
        st.markdown("---")
        st.markdown("### Ask Questions About Your Documents")
        
        query = st.text_input(
            "Enter your question",
            placeholder="What are the key terms of this contract? What are the payment obligations? What deadlines exist?"
        )
        
        if query:
            if check_api_key():
                with st.spinner("Searching documents and generating response..."):
                    answer, sources = call_document_qa(query, st.session_state.active_specialist)
                
                st.markdown("#### Response")
                st.markdown(answer)
                
                if sources:
                    with st.expander("Source Documents"):
                        for i, doc in enumerate(sources, 1):
                            st.markdown(f"**Source {i}** ({doc.metadata.get('source', 'Unknown')})")
                            st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
                            st.markdown("---")
            else:
                st.error("Please configure your OpenAI API key in Settings to use document Q&A.")
        
        # Analysis Tools
        st.markdown("---")
        st.markdown("### Analysis Tools")
        
        tool_cols = st.columns(3)
        
        with tool_cols[0]:
            if st.button("Generate Summary", use_container_width=True, disabled=not check_api_key()):
                with st.spinner("Generating comprehensive summary..."):
                    summary = st.session_state.doc_processor.summarize_documents()
                    st.session_state.document_summary = summary
        
        with tool_cols[1]:
            if st.button("Extract Key Terms", use_container_width=True, disabled=not check_api_key()):
                with st.spinner("Extracting key legal terms..."):
                    terms = st.session_state.doc_processor.extract_key_terms()
                    st.session_state.extracted_terms = terms
        
        with tool_cols[2]:
            if st.button("Clear All Documents", use_container_width=True, type="secondary"):
                st.session_state.doc_processor.clear()
                st.session_state.uploaded_files_info = []
                st.session_state.document_summary = None
                st.session_state.extracted_terms = None
                st.success("All documents cleared.")
                st.rerun()
        
        if st.session_state.document_summary:
            st.markdown("#### Document Summary")
            st.markdown(st.session_state.document_summary)
        
        if st.session_state.extracted_terms:
            st.markdown("#### Extracted Key Terms")
            if isinstance(st.session_state.extracted_terms, dict):
                if 'error' in st.session_state.extracted_terms:
                    st.error(st.session_state.extracted_terms['error'])
                else:
                    st.json(st.session_state.extracted_terms)


# --- LEGAL CONSULTATION ---
elif st.session_state.current_page == "Legal Consultation":
    spec = SPECIALISTS[st.session_state.active_specialist]
    
    st.markdown(f"""
    <div class="main-header" style="border-left-color: {spec['color']};">
        <h1 style='margin:0; color: white;'>{spec['icon']} {st.session_state.active_specialist}</h1>
        <p style='color: #CBD5E1; margin-top: 0.5rem;'>{spec['bio']}</p>
        <div style='margin-top: 1rem;'>
            {'<span class="status-badge success">Document-Aware</span>' if st.session_state.doc_processor.documents else '<span class="status-badge info">No documents loaded</span>'}
            <span class="status-badge {'success' if check_api_key() else 'warning'}">{'API Connected' if check_api_key() else 'API Required'}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("**Areas of Expertise:** " + " | ".join([f"`{e}`" for e in spec['expertise']]))
    
    st.markdown("---")
    
    if not check_api_key():
        st.error("""
        **OpenAI API Key Required**
        
        Please configure your API key in Settings to enable AI consultations.
        """)
    else:
        # Chat interface
        chat_container = st.container()
        
        with chat_container:
            messages = st.session_state.messages[st.session_state.active_specialist]
            
            for message in messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input(f"Ask {st.session_state.active_specialist}..."):
            messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    response = call_specialist(messages, st.session_state.active_specialist)
                st.markdown(response)
            
            messages.append({"role": "assistant", "content": response})
            st.session_state.messages[st.session_state.active_specialist] = messages
        
        # Quick questions
        st.markdown("---")
        st.markdown("#### Quick Questions")
        
        quick_questions = {
            "Managing Partner": ["What factors should I consider in case strategy?", "How should I approach settlement negotiations?", "What are best practices for client communication?"],
            "Corporate Counsel": ["What should I look for in a contract review?", "What are the key elements of due diligence?", "How do I structure a business formation?"],
            "Litigation Specialist": ["What's the best approach to discovery?", "How should I prepare for depositions?", "What are effective motion strategies?"],
            "Real Estate Attorney": ["What are common title issues to watch for?", "How do I handle zoning appeals?", "What should be in a commercial lease?"],
            "Estate Planning Counsel": ["What's the difference between wills and trusts?", "How can I minimize estate taxes?", "What is probate administration?"],
            "Employment Law Expert": ["What constitutes wrongful termination?", "How do I handle discrimination claims?", "What should be in an employee handbook?"],
            "Intellectual Property Counsel": ["How do I protect a trademark?", "What's the patent application process?", "How do I handle trade secrets?"]
        }
        
        qcols = st.columns(3)
        for i, q in enumerate(quick_questions.get(st.session_state.active_specialist, [])[:3]):
            with qcols[i]:
                if st.button(q[:40] + "...", key=f"quick_{i}", use_container_width=True):
                    messages.append({"role": "user", "content": q})
                    with st.spinner("Analyzing..."):
                        response = call_specialist(messages, st.session_state.active_specialist)
                    messages.append({"role": "assistant", "content": response})
                    st.session_state.messages[st.session_state.active_specialist] = messages
                    st.rerun()


# --- CASE MANAGEMENT ---
elif st.session_state.current_page == "Case Management":
    st.markdown(f"""
    <div class="main-header">
        <h1 style='margin:0; color: white;'>Case Management Center</h1>
        <p style='color: #CBD5E1;'>Track cases, deadlines, and matter progress across your practice areas.</p>
    </div>
    """, unsafe_allow_html=True)
    
    mgmt_tabs = st.tabs(["Active Cases", "Deadlines", "New Matter", "Practice Areas"])
    
    with mgmt_tabs[0]:
        st.markdown("### Active Cases Overview")
        
        # Sample case data
        cases = [
            {"Matter": "Smith v. Johnson", "Type": "Civil Litigation", "Status": "Discovery", "Attorney": "J. Smith", "Opened": "2024-01-15", "Value": "$125,000"},
            {"Matter": "ABC Corp Formation", "Type": "Corporate", "Status": "Active", "Attorney": "M. Davis", "Opened": "2024-02-20", "Value": "$15,000"},
            {"Matter": "123 Main St Sale", "Type": "Real Estate", "Status": "Closing", "Attorney": "R. Wilson", "Opened": "2024-03-01", "Value": "$8,500"},
            {"Matter": "Williams Estate", "Type": "Estate Planning", "Status": "Probate", "Attorney": "A. Thompson", "Opened": "2024-01-28", "Value": "$22,000"},
            {"Matter": "Tech Startup IP", "Type": "Intellectual Property", "Status": "Active", "Attorney": "K. Chen", "Opened": "2024-02-10", "Value": "$35,000"},
        ]
        
        cases_df = pd.DataFrame(cases)
        
        # Filters
        filter_cols = st.columns(3)
        with filter_cols[0]:
            type_filter = st.selectbox("Filter by Type", ["All"] + list(PRACTICE_AREAS.keys()))
        with filter_cols[1]:
            status_filter = st.selectbox("Filter by Status", ["All"] + CASE_STATUS)
        with filter_cols[2]:
            search = st.text_input("Search cases", placeholder="Enter case name...")
        
        st.dataframe(cases_df, use_container_width=True, hide_index=True)
        
        st.markdown("### Case Summary")
        
        summary_cols = st.columns(4)
        with summary_cols[0]:
            st.metric("Total Active", len(cases))
        with summary_cols[1]:
            st.metric("In Discovery", sum(1 for c in cases if c["Status"] == "Discovery"))
        with summary_cols[2]:
            st.metric("Pending Close", sum(1 for c in cases if c["Status"] == "Closing"))
        with summary_cols[3]:
            total_value = sum(float(c["Value"].replace("$", "").replace(",", "")) for c in cases)
            st.metric("Total Value", f"${total_value:,.0f}")
    
    with mgmt_tabs[1]:
        st.markdown("### Upcoming Deadlines")
        
        deadlines = [
            {"Matter": "Smith v. Johnson", "Deadline": "Discovery Cutoff", "Date": "2024-04-15", "Days": 12, "Priority": "High"},
            {"Matter": "ABC Corp Formation", "Deadline": "Filing Deadline", "Date": "2024-04-08", "Days": 5, "Priority": "High"},
            {"Matter": "123 Main St Sale", "Deadline": "Closing Date", "Date": "2024-04-20", "Days": 17, "Priority": "Medium"},
            {"Matter": "Williams Estate", "Deadline": "Probate Filing", "Date": "2024-04-25", "Days": 22, "Priority": "Medium"},
            {"Matter": "Smith v. Johnson", "Deadline": "Motion Response", "Date": "2024-04-05", "Days": 2, "Priority": "Critical"},
        ]
        
        for d in sorted(deadlines, key=lambda x: x["Days"]):
            priority_color = {"Critical": "#DC2626", "High": "#F59E0B", "Medium": "#3B82F6", "Low": "#10B981"}[d["Priority"]]
            st.markdown(f"""
            <div class="matter-row">
                <div>
                    <strong>{d['Matter']}</strong>
                    <br><small style="color: #64748B;">{d['Deadline']}</small>
                </div>
                <div style="text-align: center;">
                    <span style="background: {priority_color}20; color: {priority_color}; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.75rem; font-weight: 600;">{d['Priority']}</span>
                </div>
                <div style="text-align: right;">
                    <strong>{d['Date']}</strong>
                    <br><small style="color: {priority_color}; font-weight: 600;">{d['Days']} days</small>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with mgmt_tabs[2]:
        st.markdown("### Open New Matter")
        
        col1, col2 = st.columns(2)
        
        with col1:
            matter_name = st.text_input("Matter Name")
            matter_type = st.selectbox("Practice Area", list(PRACTICE_AREAS.keys()))
            client_name = st.text_input("Client Name")
            responsible_attorney = st.text_input("Responsible Attorney")
        
        with col2:
            matter_status = st.selectbox("Status", CASE_STATUS)
            date_opened = st.date_input("Date Opened")
            estimated_value = st.number_input("Estimated Value ($)", min_value=0, step=1000)
            billing_type = st.selectbox("Billing Type", ["Hourly", "Flat Fee", "Contingency", "Retainer"])
        
        matter_description = st.text_area("Matter Description")
        
        if st.button("Create Matter", type="primary"):
            st.success(f"Matter '{matter_name}' created successfully!")
    
    with mgmt_tabs[3]:
        st.markdown("### Practice Area Breakdown")
        
        # Practice area distribution
        practice_data = {
            "Practice Area": list(PRACTICE_AREAS.keys()),
            "Cases": [12, 8, 15, 6, 4, 3],
            "Revenue": [180000, 95000, 120000, 65000, 35000, 28000]
        }
        practice_df = pd.DataFrame(practice_data)
        
        fig = px.pie(
            practice_df,
            values="Cases",
            names="Practice Area",
            title="Cases by Practice Area",
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, "#059669", "#7C3AED", "#EA580C", "#0891B2"]
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


# --- LEGAL RESEARCH ---
elif st.session_state.current_page == "Legal Research":
    st.markdown(f"""
    <div class="main-header">
        <h1 style='margin:0; color: white;'>Legal Research Center</h1>
        <p style='color: #CBD5E1;'>Access legal references, case law summaries, and research tools.</p>
    </div>
    """, unsafe_allow_html=True)
    
    research_tabs = st.tabs(["Legal References", "Case Law", "Statutes", "AI Research Assistant"])
    
    with research_tabs[0]:
        st.markdown("### Legal Reference Library")
        
        topic = st.selectbox("Select Legal Topic", list(LEGAL_REFERENCES.keys()))
        
        if topic:
            subtopics = LEGAL_REFERENCES[topic]
            
            for subtopic, details in subtopics.items():
                with st.expander(f"**{subtopic}**", expanded=False):
                    st.markdown(f"**Definition:** {details['definition']}")
                    
                    if 'elements' in details:
                        st.markdown("**Elements:**")
                        for elem in details['elements']:
                            st.markdown(f"- {elem}")
                    
                    if 'types' in details:
                        st.markdown("**Types:**")
                        for t in details['types']:
                            st.markdown(f"- {t}")
                    
                    if 'remedies' in details:
                        st.markdown("**Remedies:**")
                        for r in details['remedies']:
                            st.markdown(f"- {r}")
                    
                    if 'key_cases' in details:
                        st.markdown("**Key Cases:**")
                        for c in details['key_cases']:
                            st.markdown(f"- *{c}*")
    
    with research_tabs[1]:
        st.markdown("### Case Law Research")
        
        st.info("Enter case details to search for relevant precedents and similar cases.")
        
        case_query = st.text_area("Describe your case or legal issue", placeholder="Enter the facts and legal issues of your case...")
        
        if case_query and check_api_key():
            if st.button("Research Similar Cases", type="primary"):
                with st.spinner("Researching relevant case law..."):
                    try:
                        client = OpenAI(api_key=get_api_key())
                        response = client.chat.completions.create(
                            model="gpt-4o",
                            messages=[
                                {
                                    "role": "system",
                                    "content": """You are a legal research assistant. Given a case description, provide:
1. Relevant legal principles and doctrines that apply
2. Key precedent cases that may be relevant (with brief summaries)
3. Potential legal strategies
4. Important considerations and risks

Format your response clearly with headers and bullet points."""
                                },
                                {"role": "user", "content": f"Research relevant case law for:\n\n{case_query}"}
                            ],
                            max_tokens=2000
                        )
                        st.markdown("### Research Results")
                        st.markdown(response.choices[0].message.content)
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    with research_tabs[2]:
        st.markdown("### Statute Reference")
        
        st.info("Quick reference to common legal statutes and codes.")
        
        statute_area = st.selectbox("Select Area", ["Federal", "Civil Procedure", "Criminal", "Commercial (UCC)", "Tax"])
        
        # Sample statute references
        statute_refs = {
            "Federal": ["28 U.S.C. - Judiciary and Judicial Procedure", "42 U.S.C. - Public Health and Welfare", "15 U.S.C. - Commerce and Trade"],
            "Civil Procedure": ["FRCP Rule 12 - Defenses and Objections", "FRCP Rule 26 - Discovery", "FRCP Rule 56 - Summary Judgment"],
            "Criminal": ["18 U.S.C. - Crimes and Criminal Procedure", "Federal Sentencing Guidelines", "Miranda Requirements"],
            "Commercial (UCC)": ["UCC Article 2 - Sales", "UCC Article 3 - Negotiable Instruments", "UCC Article 9 - Secured Transactions"],
            "Tax": ["26 U.S.C. - Internal Revenue Code", "Treasury Regulations", "Tax Court Procedures"]
        }
        
        for ref in statute_refs.get(statute_area, []):
            st.markdown(f"- **{ref}**")
    
    with research_tabs[3]:
        st.markdown("### AI Research Assistant")
        
        if not check_api_key():
            st.error("Please configure your OpenAI API key in Settings to use the AI Research Assistant.")
        else:
            research_query = st.text_input("Enter your legal research question", placeholder="What is the standard for summary judgment?")
            
            if research_query:
                if st.button("Research", type="primary"):
                    with st.spinner("Researching..."):
                        try:
                            client = OpenAI(api_key=get_api_key())
                            response = client.chat.completions.create(
                                model="gpt-4o",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": "You are an expert legal research assistant. Provide comprehensive, accurate legal information. Always note that this is general legal information, not legal advice for specific situations."
                                    },
                                    {"role": "user", "content": research_query}
                                ],
                                max_tokens=2000
                            )
                            st.markdown("### Research Results")
                            st.markdown(response.choices[0].message.content)
                        except Exception as e:
                            st.error(f"Error: {str(e)}")


# --- FIRM ANALYTICS ---
elif st.session_state.current_page == "Firm Analytics":
    st.markdown(f"""
    <div class="main-header">
        <h1 style='margin:0; color: white;'>Firm Analytics Dashboard</h1>
        <p style='color: #CBD5E1;'>Deep insights into your firm's performance with visualizations and trends.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Overall Performance Score
    st.markdown("### Firm Performance Score")
    
    latest = st.session_state.case_data.iloc[-1]
    
    scores = {
        "Revenue": min(100, max(0, latest['Revenue'] / 1500)),
        "Collection": min(100, max(0, latest['Collection_Rate'])),
        "Win Rate": min(100, max(0, latest['Win_Rate'])),
        "Client Satisfaction": min(100, max(0, latest['Client_Satisfaction'] * 20)),
        "Efficiency": min(100, max(0, (1000 - latest['Avg_Case_Duration']) / 8)),
        "Productivity": min(100, max(0, latest['Billable_Hours'] / 10)),
    }
    
    overall_score = np.mean(list(scores.values()))
    
    score_cols = st.columns([1, 2])
    
    with score_cols[0]:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=overall_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Overall Performance", 'font': {'size': 20}},
            delta={'reference': 75, 'increasing': {'color': SECONDARY_COLOR}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': SECONDARY_COLOR, 'thickness': 0.75},
                'bgcolor': "white",
                'steps': [
                    {'range': [0, 50], 'color': "#FEE2E2"},
                    {'range': [50, 70], 'color': "#FEF3C7"},
                    {'range': [70, 85], 'color': "#D1FAE5"},
                    {'range': [85, 100], 'color': "#A7F3D0"}
                ],
                'threshold': {
                    'line': {'color': PRIMARY_COLOR, 'width': 4},
                    'thickness': 0.75,
                    'value': 85
                }
            }
        ))
        fig_gauge.update_layout(
            height=280,
            margin=dict(l=30, r=30, t=50, b=20),
            font={'family': 'Inter'}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with score_cols[1]:
        categories = list(scores.keys())
        values = list(scores.values())
        
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor=f'rgba(30, 58, 95, 0.25)',
            line=dict(color=PRIMARY_COLOR, width=2.5)
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    tickfont=dict(size=10),
                    gridcolor='#E2E8F0'
                ),
                angularaxis=dict(
                    tickfont=dict(size=12, family='Inter')
                )
            ),
            showlegend=False,
            title=dict(text="Performance Dimensions", font=dict(size=16)),
            height=300,
            margin=dict(l=60, r=60, t=60, b=40)
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    
    # Dimension breakdown
    st.markdown("#### Dimension Scores")
    dim_cols = st.columns(6)
    for col, (dim, score) in zip(dim_cols, scores.items()):
        with col:
            color = SECONDARY_COLOR if score >= 70 else ACCENT_COLOR if score >= 50 else DANGER_COLOR
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: white; border-radius: 12px; border: 1px solid #E2E8F0;">
                <div style="font-size: 1.75rem; font-weight: 800; color: {color};">{score:.0f}</div>
                <div style="font-size: 0.75rem; color: #64748B; font-weight: 600;">{dim}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Trend Analysis
    st.markdown("### Trend Analysis")
    
    trend_marker = st.selectbox(
        "Select metric for trend analysis",
        options=[col for col in st.session_state.case_data.columns if col != 'Date']
    )
    
    if trend_marker:
        data = st.session_state.case_data[trend_marker]
        dates = st.session_state.case_data['Date']
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates, y=data,
            mode='lines+markers',
            name='Actual',
            line=dict(color=PRIMARY_COLOR, width=2),
            marker=dict(size=5)
        ))
        
        for window, color in [(4, SECONDARY_COLOR), (8, ACCENT_COLOR)]:
            rolling = data.rolling(window=window).mean()
            fig.add_trace(go.Scatter(
                x=dates, y=rolling,
                mode='lines',
                name=f'{window}-Month Avg',
                line=dict(color=color, width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=f"{trend_marker.replace('_', ' ')} - Trend Analysis",
            template="plotly_white",
            hovermode="x unified",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
        )
        
        st.plotly_chart(fig, use_container_width=True)


# --- SETTINGS ---
elif st.session_state.current_page == "Settings":
    st.markdown(f"""
    <div class="main-header">
        <h1 style='margin:0; color: white;'>Settings & Configuration</h1>
        <p style='color: #CBD5E1;'>Manage your firm profile, API configuration, and preferences.</p>
    </div>
    """, unsafe_allow_html=True)
    
    settings_tabs = st.tabs(["Firm Profile", "API Configuration", "Data Management", "About"])
    
    with settings_tabs[0]:
        st.markdown("### Firm Profile")
        
        profile = st.session_state.firm_profile
        
        col1, col2 = st.columns(2)
        
        with col1:
            profile['name'] = st.text_input("Firm Name", value=profile['name'])
            profile['type'] = st.selectbox("Firm Type", ["Full Service", "Boutique", "Solo Practice", "Regional", "National"], 
                                           index=["Full Service", "Boutique", "Solo Practice", "Regional", "National"].index(profile['type']))
            profile['attorneys'] = st.number_input("Number of Attorneys", value=profile['attorneys'], min_value=1, max_value=1000)
        
        with col2:
            profile['paralegals'] = st.number_input("Number of Paralegals", value=profile['paralegals'], min_value=0, max_value=500)
            profile['founded'] = st.number_input("Year Founded", value=profile['founded'], min_value=1800, max_value=2026)
        
        st.markdown("### Practice Areas")
        profile['practice_areas'] = st.multiselect(
            "Select your practice areas",
            list(PRACTICE_AREAS.keys()),
            default=profile['practice_areas']
        )
        
        st.session_state.firm_profile = profile
        
        if st.button("Save Profile", type="primary"):
            st.success("Firm profile saved successfully!")
    
    with settings_tabs[1]:
        st.markdown("### OpenAI API Configuration")
        
        st.info("""
        **Cloud Deployment:**
        
        Your API key is securely configured through the application's secrets management.
        For configuration assistance, contact The ATM Agency.
        
        **For Testing:**
        - Enter your API key below (stored only for this session)
        - Your key is never stored permanently
        """)
        
        if check_api_key():
            st.success("OpenAI API key is configured and active", icon="Success")
            
            if hasattr(st, 'secrets') and 'OPENAI_API_KEY' in st.secrets:
                st.info("Key source: Streamlit Secrets")
            elif os.getenv('OPENAI_API_KEY'):
                st.info("Key source: Environment Variable")
            else:
                st.info("Key source: Session Input")
        else:
            st.warning("OpenAI API key not configured", icon="Warning")
            
            st.markdown("#### Enter API Key Manually")
            api_input = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-...",
                help="Your API key will only be stored for this session"
            )
            
            if st.button("Save API Key"):
                if api_input and len(api_input) > 20:
                    st.session_state.user_api_key = api_input
                    st.success("API key saved for this session!")
                    st.rerun()
                else:
                    st.error("Please enter a valid API key")
        
        st.markdown("---")
        st.markdown("#### Get an API Key")
        st.markdown("""
        1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
        2. Sign in or create an account
        3. Click "Create new secret key"
        4. Copy and save your key securely
        """)
    
    with settings_tabs[2]:
        st.markdown("### Document Management")
        
        if st.session_state.uploaded_files_info:
            st.markdown(f"**{len(st.session_state.uploaded_files_info)}** document(s) in library")
            st.markdown(f"**{len(st.session_state.doc_processor.documents)}** searchable chunks")
            
            with st.expander("View uploaded files"):
                for f in st.session_state.uploaded_files_info:
                    st.write(f"- {f['name']} ({f['type'].upper()}) - {f['chunks']} chunks")
            
            if st.button("Clear All Documents", type="secondary"):
                st.session_state.doc_processor.clear()
                st.session_state.uploaded_files_info = []
                st.session_state.document_summary = None
                st.session_state.extracted_terms = None
                st.success("All documents cleared.")
                st.rerun()
        else:
            st.info("No documents uploaded yet.")
        
        st.markdown("---")
        st.markdown("### Conversation History")
        
        total_messages = sum(len(msgs) for msgs in st.session_state.messages.values())
        st.markdown(f"**{total_messages}** messages across **{len(SPECIALISTS)}** specialists")
        
        if st.button("Clear All Conversations", type="secondary"):
            st.session_state.messages = {k: [] for k in SPECIALISTS.keys()}
            st.success("All conversations cleared.")
            st.rerun()
    
    with settings_tabs[3]:
        st.markdown(f"""
        ### About {BRAND_NAME}
        
        **Version:** {VERSION}
        
        **Created by:** {CREATED_BY}
        
        ---
        
        #### Technology Stack
        
        - **AI Engine:** OpenAI GPT-4o
        - **Document Processing:** LangChain
        - **Vector Search:** FAISS (when available)
        - **Frontend:** Streamlit
        - **Visualization:** Plotly
        
        #### Features
        
        - 7 AI Legal Specialist Consultants
        - 20+ Supported File Formats
        - LangChain Document Intelligence
        - Comprehensive Case Management
        - Legal Research Tools
        - Advanced Firm Analytics
        
        #### Supported File Formats
        
        **Documents:** PDF, DOCX, DOC, TXT, RTF, ODT
        **Spreadsheets:** CSV, XLSX, XLS, TSV
        **Data:** JSON, XML, YAML
        **Web:** HTML, Markdown
        **Presentations:** PPTX, PPT
        **Images (OCR):** PNG, JPG, JPEG, WebP, GIF, BMP, TIFF
        
        ---
        
        #### Deployment
        
        This application is optimized for cloud deployment.
        
        For deployment assistance, please contact The ATM Agency directly.
        
        ---
        
        #### Legal Disclaimer
        
        This platform is for **informational and educational purposes only**.
        
        {BRAND_NAME} does not provide legal advice or establish an attorney-client relationship.
        The AI specialists provide general legal information based on current law
        and should not replace consultation with licensed attorneys.
        
        Always consult with a licensed attorney in your jurisdiction before taking any legal action.
        
        ---
        
        (c) 2026 {BRAND_NAME} | {CREATED_BY} | All Rights Reserved
        """)


# =====================================================
# FOOTER
# =====================================================
st.markdown(
    f"""
<div style="text-align: center; padding: 3rem 1rem; margin-top: 3rem; background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #0F2744 100%); border-radius: 20px 20px 0 0; color: white;">
    <p style="font-size: 1.2rem; margin-bottom: 0.5rem; font-weight: 700; font-family: 'Playfair Display', serif;">
        {BRAND_NAME}
    </p>
    <p style="color: #CBD5E1; margin-bottom: 0.75rem;">
        Powered by LangChain & GPT-4 | Version {VERSION}
    </p>
    <p style="color: #94A3B8; margin-bottom: 1.5rem;">
        Developed by <strong style="color: {SECONDARY_COLOR};">{CREATED_BY}</strong>
    </p>
    <p style="font-size: 0.75rem; color: #64748B; max-width: 600px; margin: 0 auto;">
        Disclaimer: This platform provides general legal information only and does not constitute legal advice.
        Always consult with a licensed attorney for specific legal matters.
    </p>
</div>
""",
    unsafe_allow_html=True
)
