import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import cv2
from scipy import ndimage, stats
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from skimage.feature import canny as sk_canny
from astropy.io import fits
import os, datetime, re, io, warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Aditya-L1 Solar Observatory",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════
# CUSTOM CSS — light mode solar theme
# ═══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #1a1a2e;
}

/* Force light background everywhere */
.stApp {
    background: #f5f6fa !important;
}

/* Hide default header */
header[data-testid="stHeader"] { background: #ffffff; border-bottom: 1px solid #e0e4ef; }

/* Main content area */
[data-testid="stAppViewContainer"] { background: #f5f6fa; }
[data-testid="block-container"] { background: #f5f6fa; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e0e4ef;
}
[data-testid="stSidebar"] * { color: #2a2a4a !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label { color: #2a2a4a !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #ffffff;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid #d0d4e8;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6666aa !important;
    font-family: 'Space Mono', monospace;
    font-size: 0.82rem;
    border-radius: 8px;
    padding: 10px 18px;
    border: 1px solid transparent;
    transition: all 0.25s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #e8f0ff, #fff4e8) !important;
    color: #e06010 !important;
    border: 1px solid #e08030 !important;
    box-shadow: 0 2px 8px rgba(224,128,48,0.2);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #d8ddf0;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
}
[data-testid="stMetricValue"] { color: #d06010 !important; font-family: 'Space Mono', monospace; }
[data-testid="stMetricLabel"] { color: #5566aa !important; font-size: 0.75rem; }

/* Cards */
.solar-card {
    background: #ffffff;
    border: 1px solid #d8ddf0;
    border-radius: 16px;
    padding: 20px 24px;
    margin: 8px 0;
    box-shadow: 0 2px 16px rgba(0,0,60,0.07);
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #fff8f0, #f0f4ff, #fff8f0);
    border: 1px solid #e0c090;
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(circle at 70% 50%, rgba(255,160,60,0.10) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(90deg, #c05000, #e07010, #c08000);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    letter-spacing: 0.04em; margin: 0;
}
.hero-sub {
    color: #4466aa; font-size: 0.95rem; margin-top: 6px; letter-spacing: 0.1em;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #fff4e8, #e8f0ff);
    color: #c05000;
    border: 1px solid #e08030;
    border-radius: 10px;
    font-family: 'Space Mono', monospace;
    font-size: 0.82rem;
    padding: 10px 20px;
    transition: all 0.2s ease;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #ffe8d0, #d8e8ff);
    box-shadow: 0 4px 16px rgba(200,100,0,0.2);
    transform: translateY(-1px);
}

/* Sliders */
.stSlider [data-baseweb="slider"] { padding: 6px 0; }

/* Expanders */
.streamlit-expanderHeader {
    background: #f0f2fa !important;
    border: 1px solid #d0d4e8 !important;
    border-radius: 10px !important;
    color: #5544aa !important;
    font-family: 'Space Mono', monospace !important;
}

/* Plotly charts */
.js-plotly-plot { border-radius: 12px; overflow: hidden; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    color: #c05000;
    font-size: 1.1rem;
    letter-spacing: 0.08em;
    border-bottom: 2px solid #e8c090;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Info/warning boxes */
.stInfo, .stWarning, .stError, .stSuccess {
    border-radius: 10px;
    font-family: 'Inter', sans-serif;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #fafbff;
    border: 2px dashed #b0b8d8;
    border-radius: 14px;
    padding: 12px;
}

/* Selectboxes */
[data-baseweb="select"] { background: #ffffff !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #f0f0f8; }
::-webkit-scrollbar-thumb { background: #c0c4d8; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #e08030; }

/* Tag badges */
.badge {
    display: inline-block;
    background: rgba(200,100,0,0.10);
    border: 1px solid rgba(200,100,0,0.35);
    color: #c05000;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-family: 'Space Mono', monospace;
    margin: 2px;
}

/* General text override for light mode */
p, span, div, label { color: #1a1a2e; }
h1, h2, h3 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════

def normalize_img(data, lo=1, hi=99):
    pos = data[data > 0]
    if len(pos) == 0: return np.zeros_like(data)
    lo_v, hi_v = np.percentile(pos, [lo, hi])
    if hi_v == lo_v: return np.zeros_like(data)
    return np.clip((data - lo_v) / (hi_v - lo_v), 0, 1)

def resize_img(img, size=512):
    if img is None: return np.zeros((size, size))
    return cv2.resize(img.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

def get_plate_scale(header):
    if header is None: return 0.698
    for key in ('CDELT1', 'CD1_1', 'SECPIX'):
        if key in header:
            try:
                val = abs(float(header[key]))
                if 0 < val < 0.01: val *= 3600.0
                return val
            except: continue
    return 0.698

def load_fits_file(uploaded_file):
    """Load a FITS file from Streamlit uploader."""
    try:
        bytes_data = uploaded_file.read()
        with fits.open(io.BytesIO(bytes_data),
                       ignore_missing_end=True, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None and np.ndim(hdu.data) >= 2:
                    data = np.array(hdu.data, dtype=np.float64)
                    hdr  = hdu.header
                    if data.ndim == 3:
                        data = data[np.argmax(data.mean(axis=(1,2)))]
                    data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
                    data = np.clip(data, 0, None)
                    dmin = data.min()
                    if dmin < 0: data -= dmin
                    return data, hdr
        return None, None
    except Exception as e:
        st.error(f"FITS load error: {e}")
        return None, None

def detect_solar_disk_cv(data, display_size=512):
    img8 = (normalize_img(data)*255).astype(np.uint8)
    img8 = resize_img(img8, display_size).astype(np.uint8)
    blurred = cv2.GaussianBlur(img8, (9,9), 2)
    h, w = img8.shape
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=min(h,w)//2, param1=80, param2=30,
        minRadius=int(min(h,w)*0.30), maxRadius=int(min(h,w)*0.52))
    if circles is not None:
        c = np.round(circles[0,0]).astype(int)
        return int(c[0]), int(c[1]), int(c[2])
    cy, cx = ndimage.center_of_mass(img8)
    return int(cx), int(cy), int(min(h,w)*0.44)

def correct_limb_darkening(data, cx, cy, r):
    h, w = data.shape
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X-cx)**2 + (Y-cy)**2).astype(np.float64)
    radii = np.arange(0, r, 1)
    profile = [np.median(data[(dist>=rad)&(dist<rad+1)]) if np.any((dist>=rad)&(dist<rad+1)) else np.nan for rad in radii]
    profile = np.array(profile, dtype=np.float64)
    valid = ~np.isnan(profile)
    if valid.sum() < 5: return data
    coeffs = np.polyfit(radii[valid], profile[valid], 4)
    poly   = np.poly1d(coeffs)
    center_val = poly(0)
    if center_val == 0: return data
    dist_clipped = np.clip(dist, 0, r-1)
    correction = np.where(dist < r, center_val / (poly(dist_clipped)+1e-10), 1.0)
    return data * np.clip(correction, 0.5, 3.0)

def detect_active_regions(data, display_size=512, min_area=30, max_frac=0.05, threshold_pct=90):
    corrected = data.copy()
    img_sm   = resize_img(normalize_img(corrected), display_size)
    img8     = (img_sm * 255).astype(np.uint8)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(img8)
    _, otsu  = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    manual   = (enhanced > np.percentile(enhanced, threshold_pct)).astype(np.uint8)*255
    binary   = cv2.bitwise_or(otsu, manual)
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    binary   = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=2)
    binary   = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    h, w     = binary.shape
    cx_s, cy_s = display_size//2, display_size//2
    r_s = int(display_size*0.44*0.90)
    Y, X = np.ogrid[:h, :w]
    binary[(X-cx_s)**2+(Y-cy_s)**2 > r_s**2] = 0
    n_labels, labeled, stats_cv, cents = cv2.connectedComponentsWithStats(binary)
    max_area = display_size**2 * max_frac
    bboxes = []
    for i in range(1, n_labels):
        area_px = int(stats_cv[i, cv2.CC_STAT_AREA])
        if area_px < min_area or area_px > max_area: continue
        bboxes.append({
            'x': int(stats_cv[i, cv2.CC_STAT_LEFT]),
            'y': int(stats_cv[i, cv2.CC_STAT_TOP]),
            'w': int(stats_cv[i, cv2.CC_STAT_WIDTH]),
            'h': int(stats_cv[i, cv2.CC_STAT_HEIGHT]),
            'cx': float(cents[i,0]), 'cy': float(cents[i,1]),
            'area_px': area_px,
        })
    return img_sm, bboxes, labeled

def detect_sunspots(data, display_size=512, umbra_pct=15, penumbra_pct=35):
    img_sm = resize_img(normalize_img(data), display_size)
    img8   = (img_sm * 255).astype(np.uint8)
    cx, cy, r = detect_solar_disk_cv(data, display_size)
    Y, X = np.ogrid[:display_size, :display_size]
    disk_mask = (X-cx)**2 + (Y-cy)**2 <= (r*0.92)**2
    disk_vals = img8[disk_mask]
    if len(disk_vals) == 0: return img_sm, [], img_sm
    p_u = np.percentile(disk_vals, umbra_pct)
    p_p = np.percentile(disk_vals, penumbra_pct)
    umbra   = disk_mask & (img8 < p_u)
    penumb  = disk_mask & (img8 >= p_u) & (img8 < p_p)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    umbra_c = cv2.morphologyEx(umbra.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=2)
    penumb_c= cv2.morphologyEx(penumb.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    n_u, labeled_u, stats_u, cents_u = cv2.connectedComponentsWithStats(umbra_c)
    spots = []
    for i in range(1, n_u):
        area_px = int(stats_u[i, cv2.CC_STAT_AREA])
        if area_px < 8: continue
        spots.append({'cx': float(cents_u[i,0]), 'cy': float(cents_u[i,1]),
                      'area_px': area_px, 'intensity': float(np.mean(img8[labeled_u==i]))})
    overlay = cv2.cvtColor(img8, cv2.COLOR_GRAY2RGB)
    overlay[umbra_c>0]  = [255, 50,  50]
    overlay[penumb_c>0] = [255, 180, 50]
    return img_sm, spots, overlay

def parse_obs_date(header):
    if header is None: return None
    for key in ('DATE-OBS','DATE_OBS','DATE-BEG','DATE'):
        if key not in header: continue
        raw = str(header[key]).strip()
        raw = raw.replace('.',':',2) if 'T' in raw and raw.count('.')>=2 else raw
        raw = raw[:19]
        for fmt in ('%Y-%m-%dT%H:%M:%S','%Y-%m-%d %H:%M:%S','%Y-%m-%d'):
            try: return datetime.datetime.strptime(raw[:len(fmt)], fmt[:len(raw)])
            except: continue
    return None

def limb_darkening_model(mu, I0, u1, u2):
    return I0 * (1 - u1*(1-mu) - u2*(1-mu)**2)

# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 16px 0 8px;">
        <div style="font-size:3rem;">☀️</div>
        <div style="font-family:'Space Mono',monospace; color:#c05000; font-size:1rem; font-weight:700; letter-spacing:0.1em;">ADITYA-L1</div>
        <div style="color:#5566aa; font-size:0.75rem; letter-spacing:0.15em;">SOLAR OBSERVATORY</div>
    </div>
    <hr style="border-color:#d0d4e8; margin:12px 0;">
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-family:Space Mono,monospace; color:#5566aa; font-size:0.8rem; letter-spacing:0.1em; margin-bottom:8px;">INSTRUMENT</div>', unsafe_allow_html=True)
    instrument = st.radio("Select Instrument", ["SUIT (Solar UV)", "VELC (Coronagraph)"], label_visibility="collapsed")

    st.markdown('<hr style="border-color:#d0d4e8;">', unsafe_allow_html=True)
    st.markdown('<div style="font-family:Space Mono,monospace; color:#5566aa; font-size:0.8rem; letter-spacing:0.1em; margin-bottom:8px;">LOAD FITS FILE</div>', unsafe_allow_html=True)

    # ── Local file browser from bundled data directories ──
    DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
    SUIT_DIR = os.path.join(DATA_DIR, 'suit_sub')
    VELC_DIR = os.path.join(DATA_DIR, 'velc_sub')

    if instrument == "SUIT (Solar UV)":
        local_fits_dir = SUIT_DIR
    else:
        local_fits_dir = VELC_DIR

    local_fits_files = sorted(
        [f for f in os.listdir(local_fits_dir) if f.lower().endswith(('.fits','.fit','.fts'))]
    ) if os.path.isdir(local_fits_dir) else []

    local_choice = None
    if local_fits_files:
        st.markdown('<div style="color:#4466aa; font-size:0.76rem; margin-bottom:4px;">Browse bundled files:</div>', unsafe_allow_html=True)
        local_sel = st.selectbox("Select local FITS file", ["— none —"] + local_fits_files, label_visibility="collapsed")
        if local_sel != "— none —":
            local_choice = os.path.join(local_fits_dir, local_sel)

    st.markdown('<div style="color:#4466aa; font-size:0.76rem; margin-top:8px; margin-bottom:4px;">Or upload your own:</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload FITS file", type=['fits','fit','fts'], label_visibility="collapsed")

    st.markdown('<hr style="border-color:#d0d4e8;">', unsafe_allow_html=True)
    st.markdown('<div style="font-family:Space Mono,monospace; color:#5566aa; font-size:0.8rem; letter-spacing:0.1em; margin-bottom:8px;">DISPLAY OPTIONS</div>', unsafe_allow_html=True)
    display_size = st.select_slider("Resolution", options=[256, 384, 512, 768], value=512)
    colormap = st.selectbox("Colormap", ['inferno','magma','viridis','plasma','hot','gray','Spectral_r'], index=0)

    st.markdown('<hr style="border-color:#d0d4e8;">', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.72rem; color:#8899bb; text-align:center; line-height:1.6;">
        Aditya-L1 • ISRO • May 17–22 2024<br>
        Built with Streamlit + Astropy
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# HERO BANNER
# ═══════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">☀ Aditya-L1 Solar Observatory</div>
    <div class="hero-sub">SUIT · VELC · Interactive Analysis Dashboard · May 17–22 2024</div>
    <div style="margin-top:12px; display:flex; gap:8px; flex-wrap:wrap;">
        <span class="badge">NUV Imaging</span>
        <span class="badge">White-Light Corona</span>
        <span class="badge">Active Region Detection</span>
        <span class="badge">CME Tracking</span>
        <span class="badge">Limb Darkening Fit</span>
        <span class="badge">Optical Flow</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# LOAD DATA  (upload takes priority over local selection)
# ═══════════════════════════════════════════════════════

def load_fits_local(path):
    """Load a FITS file directly from the filesystem."""
    try:
        with fits.open(path, ignore_missing_end=True, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None and np.ndim(hdu.data) >= 2:
                    data = np.array(hdu.data, dtype=np.float64)
                    hdr  = hdu.header
                    if data.ndim == 3:
                        data = data[np.argmax(data.mean(axis=(1,2)))]
                    data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
                    data = np.clip(data, 0, None)
                    dmin = data.min()
                    if dmin < 0: data -= dmin
                    return data, hdr
        return None, None
    except Exception as e:
        st.error(f"FITS load error: {e}")
        return None, None

data, header = None, None
if uploaded:
    data, header = load_fits_file(uploaded)
elif local_choice:
    data, header = load_fits_local(local_choice)

if data is not None:
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Image Shape", f"{data.shape[1]} × {data.shape[0]}")
    with col2: st.metric("Max DN", f"{data.max():,.0f}")
    with col3: st.metric("Mean DN", f"{data.mean():,.1f}")

# ═══════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════
tab_overview, tab_image, tab_ar, tab_spots, tab_edge, tab_velc, tab_flow = st.tabs([
    " Overview",
    " Image Viewer",
    " Active Regions",
    " Sunspots",
    " Edge Detection",
    " VELC Corona",
    " Optical Flow",
        
])

# ─────────────────────────────────────────────────────
# TAB 1: OVERVIEW
# ─────────────────────────────────────────────────────
with tab_overview:
    st.markdown('<div class="section-header">▶ Mission Overview</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="solar-card">
            <div style="font-family:Space Mono,monospace; color:#c05000; font-size:0.9rem; margin-bottom:8px;">SUIT Instrument</div>
            <div style="color:#334466; font-size:0.85rem; line-height:1.7;">
                <b>Solar Ultraviolet Imaging Telescope</b><br>
                • NUV/UV imaging (200–400 nm)<br>
                • Full disk & ROI modes<br>
                • 704×704 px resolution<br>
                • 0.698 arcsec/pixel scale<br>
                • Chromosphere & photosphere<br>
                • Sunspot & active region mapping
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="solar-card">
            <div style="font-family:Space Mono,monospace; color:#0055aa; font-size:0.9rem; margin-bottom:8px;">VELC Instrument</div>
            <div style="color:#334466; font-size:0.85rem; line-height:1.7;">
                <b>Visible Emission Line Coronagraph</b><br>
                • White-light corona imaging<br>
                • 2160×1280 px resolution<br>
                • HG & LG gain modes<br>
                • Occulter-based coronagraph<br>
                • CME detection & tracking<br>
                • Solar wind structure
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="solar-card">
            <div style="font-family:Space Mono,monospace; color:#6633aa; font-size:0.9rem; margin-bottom:8px;">Observation Window</div>
            <div style="color:#334466; font-size:0.85rem; line-height:1.7;">
                <b>May 17–22, 2024</b><br>
                • SUIT: 153 FITS files<br>
                • VELC: 121 FITS files<br>
                • 97 full-disk SUIT frames<br>
                • 16 ROI SUIT frames<br>
                • Active solar period<br>
                • Multiple flare candidates
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:24px;">▶ Pipeline Architecture</div>', unsafe_allow_html=True)

    # Pipeline flow diagram using Plotly
    steps = [
        "FITS\nDiscovery", "Header\nParsing", "FD/ROI\nClassify",
        "Limb\nCorrection", "AR\nDetection", "Sunspot\nSegment",
        "Optical\nFlow", "CME\nTracking", "Statistics\n& Export"
    ]
    colors = ['#e06010','#cc4400','#aa2200','#7722cc','#4455dd','#0088cc','#00aaaa','#228855','#558800']
    x_pos = list(range(len(steps)))

    fig_pipe = go.Figure()
    for i, (step, col) in enumerate(zip(steps, colors)):
        fig_pipe.add_trace(go.Scatter(
            x=[i], y=[0], mode='markers+text',
            marker=dict(size=60, color=col, opacity=0.9,
                        line=dict(color='white', width=2)),
            text=[step], textposition='top center',
            textfont=dict(size=10, color='#1a1a2e', family='Space Mono'),
            showlegend=False, hoverinfo='text',
            hovertext=f"Step {i+1}: {step.replace(chr(10),' ')}"
        ))
        if i < len(steps)-1:
            fig_pipe.add_annotation(x=i+0.5, y=0, text="→",
                                    font=dict(size=20, color='#8899aa'),
                                    showarrow=False)
    fig_pipe.update_layout(
        height=160, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(visible=False, range=[-0.5, len(steps)-0.5]),
        yaxis=dict(visible=False, range=[-0.5, 1.0]),
        margin=dict(l=20, r=20, t=40, b=60),
    )
    st.plotly_chart(fig_pipe, width='stretch')

    if not uploaded:
        st.info("  Upload a FITS file in the sidebar to begin interactive analysis.")


# ─────────────────────────────────────────────────────
# TAB 2: IMAGE VIEWER
# ─────────────────────────────────────────────────────
with tab_image:
    st.markdown('<div class="section-header">▶ Multi-Band Image Viewer</div>', unsafe_allow_html=True)

    if data is None:
        st.warning("No FITS file loaded. Select a file in the sidebar.")
    else:
        col_ctrl, col_img = st.columns([1, 3])
        with col_ctrl:
            st.markdown("**Display Settings**")
            show_disk = st.checkbox("Overlay disk circle", value=True)
            show_grid = st.checkbox("Show solar grid", value=True)
            norm_type = st.radio("Stretch", ["Linear", "Log", "Sqrt"])
            apply_ld  = st.checkbox("Apply limb darkening correction", value=False)

        with col_img:
            proc_data = data.copy()
            if apply_ld:
                cx_f, cy_f, r_f = detect_solar_disk_cv(proc_data, proc_data.shape[0])
                proc_data = correct_limb_darkening(proc_data, cx_f, cy_f, r_f)

            img_norm = normalize_img(proc_data, 1, 99)
            if norm_type == "Log":
                img_norm = np.log1p(img_norm * 100) / np.log1p(100)
            elif norm_type == "Sqrt":
                img_norm = np.sqrt(img_norm)

            img_disp = resize_img(img_norm, display_size)
            cx_d, cy_d, r_d = detect_solar_disk_cv(data, display_size)
            ps = get_plate_scale(header)

            fig_img = go.Figure()
            fig_img.add_trace(go.Heatmap(
                z=img_disp, colorscale=colormap, showscale=True,
                colorbar=dict(title='Norm. Intensity', tickfont=dict(color='#333', family='Space Mono'), len=0.8),
                hovertemplate='x: %{x}<br>y: %{y}<br>I: %{z:.4f}<extra></extra>',
            ))
            if show_disk:
                theta = np.linspace(0, 2*np.pi, 200)
                fig_img.add_trace(go.Scatter(
                    x=cx_d + r_d*np.cos(theta), y=cy_d + r_d*np.sin(theta),
                    mode='lines', line=dict(color='#0088cc', width=1.5, dash='dot'),
                    name='Solar Limb', showlegend=True,
                ))
                fig_img.add_trace(go.Scatter(x=[cx_d], y=[cy_d], mode='markers',
                    marker=dict(symbol='cross', size=14, color='#0088cc', line=dict(width=2, color='#0088cc')),
                    name='Disk Center', showlegend=True))
            if show_grid:
                for frac in [0.25, 0.5, 0.75]:
                    for f2 in [frac, 1-frac]:
                        fig_img.add_shape(type='line', x0=f2*display_size, x1=f2*display_size,
                                          y0=0, y1=display_size, line=dict(color='rgba(0,0,0,0.10)', width=0.5))
                        fig_img.add_shape(type='line', x0=0, x1=display_size,
                                          y0=f2*display_size, y1=f2*display_size, line=dict(color='rgba(0,0,0,0.10)', width=0.5))

            fig_img.update_layout(
                title=dict(text=f"FITS Image | Disk R={r_d}px | {ps:.3f}\"/px",
                           font=dict(color='#c05000', family='Space Mono', size=12)),
                height=500, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(240,242,248,0.5)',
                xaxis=dict(showgrid=False, zeroline=False, color='#333', title='Pixel X'),
                yaxis=dict(showgrid=False, zeroline=False, color='#333', title='Pixel Y', scaleanchor='x'),
                legend=dict(font=dict(color='#333'), bgcolor='rgba(255,255,255,0.7)'),
            )
            st.plotly_chart(fig_img, width='stretch')

        # Three colormaps side by side
        st.markdown("**Multi-colormap comparison**")
        cms = ['inferno', 'magma', 'viridis']
        cols = st.columns(3)
        for col, cm in zip(cols, cms):
            with col:
                fig_cm, ax_cm = plt.subplots(figsize=(4, 4), facecolor='#f5f6fa')
                ax_cm.imshow(img_disp, cmap=cm, origin='lower')
                ax_cm.set_title(cm.capitalize(), color='#1a1a2e', fontsize=10, fontfamily='monospace')
                ax_cm.axis('off')
                st.pyplot(fig_cm, width='stretch')
                plt.close(fig_cm)


# ─────────────────────────────────────────────────────
# TAB 3: ACTIVE REGION DETECTION
# ─────────────────────────────────────────────────────
with tab_ar:
    st.markdown('<div class="section-header">▶ Active Region Detection</div>', unsafe_allow_html=True)

    if data is None:
        st.warning("No FITS file loaded.")
    else:
        # Run detection with default parameters
        img_sm, bboxes, labeled = detect_active_regions(data, display_size)

        COLORS = ['#e63333','#22aa55','#e07700','#0077cc','#aa22cc','#009999','#aaaa00','#cc5500']

        # Side-by-side: original | detected
        col_orig, col_det = st.columns(2)

        with col_orig:
            st.markdown("**Original Image**")
            fig_orig = go.Figure()
            fig_orig.add_trace(go.Heatmap(z=img_sm, colorscale=colormap, showscale=False))
            fig_orig.update_layout(
                height=420, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(240,242,248,0.5)',
                margin=dict(l=10,r=10,t=10,b=10),
                xaxis=dict(showgrid=False, zeroline=False, color='#333'),
                yaxis=dict(showgrid=False, zeroline=False, color='#333', scaleanchor='x'),
            )
            st.plotly_chart(fig_orig, width='stretch')

        with col_det:
            st.markdown(f"**{len(bboxes)} Active Regions Detected**")
            fig_ar = go.Figure()
            fig_ar.add_trace(go.Heatmap(z=img_sm, colorscale=colormap, showscale=False))
            for k, box in enumerate(bboxes):
                col_b = COLORS[k % len(COLORS)]
                x0, y0, bw, bh = box['x'], box['y'], box['w'], box['h']
                fig_ar.add_shape(type='rect', x0=x0, y0=y0, x1=x0+bw, y1=y0+bh,
                                 line=dict(color=col_b, width=2))
                fig_ar.add_trace(go.Scatter(
                    x=[box['cx']], y=[box['cy']], mode='markers+text',
                    marker=dict(symbol='cross', size=10, color=col_b, line=dict(width=2, color=col_b)),
                    text=[f"AR{k+1}"], textposition='top right',
                    textfont=dict(size=9, color=col_b, family='Space Mono'),
                    showlegend=False,
                    hovertemplate=f"AR{k+1}<br>Area: {box['area_px']} px<extra></extra>"
                ))
            fig_ar.update_layout(
                height=420, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(240,242,248,0.5)',
                margin=dict(l=10,r=10,t=10,b=10),
                xaxis=dict(showgrid=False, zeroline=False, color='#333'),
                yaxis=dict(showgrid=False, zeroline=False, color='#333', scaleanchor='x'),
            )
            st.plotly_chart(fig_ar, width='stretch')

        # Full-width table and histogram below
        if bboxes:
            st.markdown("**Detected Regions Table**")
            df_boxes = pd.DataFrame(bboxes)
            df_boxes.index = [f"AR{i+1}" for i in range(len(df_boxes))]
            df_boxes['area_arcsec2'] = df_boxes['area_px'] * (get_plate_scale(header)**2)
            st.dataframe(
                df_boxes[['cx','cy','area_px','area_arcsec2']].round(1).rename(columns={
                    'cx':'Center X (px)', 'cy':'Center Y (px)',
                    'area_px':'Area (px²)', 'area_arcsec2':'Area (arcsec²)'}),
                use_container_width=True,
            )
            st.markdown("**Active Region Area Distribution**")
            fig_hist = px.histogram(df_boxes, x='area_px', nbins=20,
                                    title='Active Region Area Distribution',
                                    labels={'area_px':'Area (px²)'})
            fig_hist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(240,242,248,0.6)',
                font=dict(color='#1a1a2e', family='Space Mono'),
                title_font=dict(color='#c05000'),
                xaxis=dict(gridcolor='#d8ddf0'), yaxis=dict(gridcolor='#d8ddf0'),
            )
            fig_hist.update_traces(marker_color='#e07020', marker_line_color='#c05000', marker_line_width=1)
            st.plotly_chart(fig_hist, width='stretch')


# ─────────────────────────────────────────────────────
# TAB 4: SUNSPOT SEGMENTATION
# ─────────────────────────────────────────────────────
with tab_spots:
    st.markdown('<div class="section-header">▶ Sunspot Umbra / Penumbra Segmentation</div>', unsafe_allow_html=True)

    if data is None:
        st.warning("No FITS file loaded.")
    else:
        col_sp1, col_sp2 = st.columns([1, 3])
        with col_sp1:
            st.markdown("**Thresholds**")
            umbra_pct  = st.slider("Umbra threshold %ile", 5, 30, 15, help="Below this: umbra (red)")
            penumb_pct = st.slider("Penumbra threshold %ile", 15, 50, 35, help="Below this (but > umbra): penumbra (orange)")
            st.markdown("---")
           

        with col_sp2:
            img_sm, spots, overlay = detect_sunspots(data, display_size, umbra_pct, penumb_pct)

            fig_sp, axes_sp = plt.subplots(1, 2, figsize=(12, 5), facecolor='#080810')
            axes_sp[0].imshow(img_sm, cmap=colormap, origin='lower')
            axes_sp[0].set_title('Original (Normalised)', color='white', fontsize=11)
            axes_sp[0].axis('off')
            axes_sp[1].imshow(overlay, origin='lower')
            axes_sp[1].set_title(f'Sunspot Segmentation — {len(spots)} umbral regions', color='white', fontsize=11)
            for s in spots:
                axes_sp[1].plot(s['cx'], s['cy'], 'w+', ms=10, mew=1.5)
            axes_sp[1].axis('off')
            fig_sp.patch.set_facecolor('#080810')
            st.pyplot(fig_sp, width='stretch')
            plt.close(fig_sp)

            if spots:
                df_spots_tab = pd.DataFrame(spots)
                df_spots_tab.index = [f"Spot {i+1}" for i in range(len(df_spots_tab))]

                c1s, c2s = st.columns(2)
                with c1s:
                    st.metric("Total Sunspots", len(spots))
                    st.metric("Total Umbral Area", f"{df_spots_tab['area_px'].sum():,} px²")
                with c2s:
                    st.metric("Mean Umbral Intensity", f"{df_spots_tab['intensity'].mean():.1f} DN")
                    st.metric("Largest Spot", f"{df_spots_tab['area_px'].max():,} px²")

                st.dataframe(df_spots_tab[['cx','cy','area_px','intensity']].round(1).rename(columns={
                    'cx':'Center X', 'cy':'Center Y', 'area_px':'Umbral Area (px²)', 'intensity':'Mean DN'
                }), use_container_width=True)  # dataframe kept as-is

# ─────────────────────────────────────────────────────
# TAB 6: EDGE DETECTION COMPARISON
# ─────────────────────────────────────────────────────
with tab_edge:
    st.markdown('<div class="section-header">▶ Edge Detection & Feature Extraction</div>', unsafe_allow_html=True)

    if data is None:
        st.warning("No FITS file loaded.")
    else:
        col_ed1, col_ed2 = st.columns([1, 2])
        with col_ed1:
            st.markdown("**Canny Parameters**")
            canny_lo = st.slider("Canny low threshold", 5, 100, 30)
            canny_hi = st.slider("Canny high threshold", 50, 200, 80)
            dog_sigma1 = st.slider("DoG sigma 1", 1, 5, 1)
            dog_sigma2 = st.slider("DoG sigma 2", 2, 15, 5)
            edge_method = st.multiselect("Show methods", ['Original','Canny','Sobel','Laplacian','DoG'], default=['Original','Canny','DoG'])

        with col_ed2:
            img_d = resize_img(normalize_img(data), display_size)
            img8_d = (img_d * 255).astype(np.uint8)

            method_imgs = {}
            method_imgs['Original']  = (img_d, colormap, 'Original')
            method_imgs['Canny']     = (cv2.Canny(img8_d, canny_lo, canny_hi), 'gray', f'Canny ({canny_lo}–{canny_hi})')
            sx = cv2.Sobel(img8_d.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(img8_d.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            method_imgs['Sobel']     = (np.sqrt(sx**2+sy**2), 'hot', 'Sobel Gradient')
            method_imgs['Laplacian'] = (np.abs(cv2.Laplacian(img8_d.astype(np.float32), cv2.CV_32F, ksize=3)), 'gray', 'Laplacian')
            b1 = gaussian_filter(img_d, sigma=dog_sigma1)
            b2 = gaussian_filter(img_d, sigma=dog_sigma2)
            method_imgs['DoG']       = (b1-b2, 'RdBu_r', f'DoG (σ={dog_sigma1},{dog_sigma2})')

            selected = [m for m in edge_method if m in method_imgs]
            if not selected:
                selected = ['Original']

            n_cols = min(3, len(selected))
            n_rows = (len(selected) + n_cols - 1) // n_cols
            fig_ed, axes_ed = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows), facecolor='#080810', constrained_layout=True)
            axes_ed_flat = np.array(axes_ed).ravel()
            for ax, meth in zip(axes_ed_flat, selected):
                img_m, cm_m, title_m = method_imgs[meth]
                ax.imshow(img_m, cmap=cm_m, origin='lower')
                ax.set_title(title_m, color='white', fontsize=10, fontfamily='monospace')
                ax.axis('off')
            for ax in axes_ed_flat[len(selected):]:
                ax.axis('off')
            st.pyplot(fig_ed, width='stretch')
            plt.close(fig_ed)

        # Edge density metrics
        if 'Canny' in selected:
            canny_img = method_imgs['Canny'][0]
            edge_density = (canny_img > 0).sum() / canny_img.size * 100
            st.metric("Edge Density (Canny)", f"{edge_density:.2f}%",
                      help="Fraction of pixels classified as edges")


# ─────────────────────────────────────────────────────
# TAB 7: VELC CORONA
# ─────────────────────────────────────────────────────
with tab_velc:
    st.markdown('<div class="section-header">▶ VELC Coronagraph Analysis</div>', unsafe_allow_html=True)

    if data is None:
        st.warning("Upload a VELC FITS file (wide 2160×1280 format) in the sidebar.")
    else:
        col_vc1, col_vc2 = st.columns([1, 3])
        with col_vc1:
            st.markdown("**Running Difference**")
            st.info("Upload two consecutive VELC frames to compute running difference & detect CME signatures.")
            uploaded2 = st.file_uploader("Upload 2nd VELC frame", type=['fits','fit','fts'], key='velc2')
            canny_cme_lo = st.slider("CME Canny low", 10, 60, 30, key='cme_lo')
            canny_cme_hi = st.slider("CME Canny high", 40, 150, 80, key='cme_hi')

        with col_vc2:
            img_vc = resize_img(normalize_img(data), display_size)

            if uploaded2:
                data2, hdr2 = load_fits_file(uploaded2)
                if data2 is not None:
                    i1 = resize_img(data.astype(np.float64), display_size)
                    i2 = resize_img(data2.astype(np.float64), display_size)
                    m1 = np.median(i1[i1>0]) if np.any(i1>0) else 1.0
                    m2 = np.median(i2[i2>0]) if np.any(i2>0) else 1.0
                    diff = i2*(m1/(m2+1e-10)) - i1
                    abs_diff = np.abs(diff)

                    fig_rd, axes_rd = plt.subplots(1, 3, figsize=(15, 5), facecolor='#080810')
                    axes_rd[0].imshow(img_vc, cmap='magma', origin='lower')
                    axes_rd[0].set_title('Frame 1 (VELC)', color='white')
                    axes_rd[1].imshow(resize_img(normalize_img(data2), display_size), cmap='magma', origin='lower')
                    axes_rd[1].set_title('Frame 2 (VELC)', color='white')
                    axes_rd[2].imshow(normalize_img(abs_diff), cmap='bwr', origin='lower', vmin=0, vmax=1)
                    axes_rd[2].set_title('Running Difference (CME Signature)', color='white')
                    for ax in axes_rd: ax.axis('off')
                    st.pyplot(fig_rd, width='stretch')
                    plt.close(fig_rd)

                    # CME front via Canny on diff
                    enh_d = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8)).apply(
                        (normalize_img(abs_diff)*255).astype(np.uint8))
                    edges_d = cv2.Canny(enh_d, canny_cme_lo, canny_cme_hi)
                    edge_pts = np.argwhere(edges_d > 0)
                    cx_c, cy_c = display_size//2, display_size//2
                    if len(edge_pts):
                        dists = [np.sqrt((c-cx_c)**2+(r-cy_c)**2) for r,c in edge_pts if display_size*0.25 < np.sqrt((c-cx_c)**2+(r-cy_c)**2) < display_size*0.8]
                        if dists:
                            front_r = max(dists)
                            st.success(f"CME front detected at {front_r:.1f} px from occulter center (~{front_r*0.698*1.496e8/206265/1e6:.1f} M km)")
            else:
                # Single frame coronal brightness
                fig_vc_s = go.Figure()
                fig_vc_s.add_trace(go.Heatmap(z=img_vc, colorscale='magma', showscale=True,
                                               colorbar=dict(title='Intensity', tickfont=dict(color='white'))))
                fig_vc_s.update_layout(
                    title=dict(text='VELC Coronagraph Frame', font=dict(color='#44bbff', family='Space Mono', size=12)),
                    height=420, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=False, zeroline=False, color='white'),
                    yaxis=dict(showgrid=False, zeroline=False, color='white', scaleanchor='x'),
                )
                st.plotly_chart(fig_vc_s, width='stretch')

                # Column brightness profile
                col_brt = np.mean(img_vc, axis=0)
                row_brt = np.mean(img_vc, axis=1)
                fig_brt = make_subplots(rows=1, cols=2, subplot_titles=('Column Brightness Profile','Row Brightness Profile'))
                fig_brt.add_trace(go.Scatter(y=col_brt, mode='lines', line=dict(color='#00aaff', width=2), name='Column mean'), row=1, col=1)
                fig_brt.add_trace(go.Scatter(y=row_brt, mode='lines', line=dict(color='#ff6b35', width=2), name='Row mean'), row=1, col=2)
                fig_brt.update_layout(height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,8,0.5)',
                                       font=dict(color='white', family='Space Mono'),
                                       xaxis=dict(gridcolor='#1a1a2a'), yaxis=dict(gridcolor='#1a1a2a'),
                                       xaxis2=dict(gridcolor='#1a1a2a'), yaxis2=dict(gridcolor='#1a1a2a'))
                st.plotly_chart(fig_brt, width='stretch')


# ─────────────────────────────────────────────────────
# TAB 8: OPTICAL FLOW
# ─────────────────────────────────────────────────────
with tab_flow:
    st.markdown('<div class="section-header">▶ Optical Flow — Active Region Drift</div>', unsafe_allow_html=True)

    col_of1, col_of2 = st.columns([1, 3])
    with col_of1:
        st.markdown("**Upload Two Frames**")
        f1_up = st.file_uploader("Frame 1 (earlier)", type=['fits','fit','fts'], key='of1')
        f2_up = st.file_uploader("Frame 2 (later)",   type=['fits','fit','fts'], key='of2')
        pyr_scale = st.slider("Pyramid scale", 0.3, 0.8, 0.5, step=0.05)
        winsize   = st.slider("Window size", 5, 31, 15)
        of_levels = st.slider("Pyramid levels", 1, 5, 3)
        quiver_step = st.slider("Quiver density (px)", 10, 60, 25, help="Sample every N pixels for arrow display")
        run_of = st.button("💨 Compute Optical Flow")

    with col_of2:
        if f1_up and f2_up and (run_of or True):
            d1_of, h1_of = load_fits_file(f1_up)
            d2_of, h2_of = load_fits_file(f2_up)
            if d1_of is not None and d2_of is not None:
                sz_of = min(display_size, 512)
                img1_of = (normalize_img(resize_img(d1_of, sz_of))*255).astype(np.uint8)
                img2_of = (normalize_img(resize_img(d2_of, sz_of))*255).astype(np.uint8)

                flow_of = cv2.calcOpticalFlowFarneback(
                    img1_of, img2_of, None,
                    pyr_scale=pyr_scale, levels=of_levels, winsize=winsize,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                mag_of, ang_of = cv2.cartToPolar(flow_of[...,0], flow_of[...,1])
                hsv_of = np.zeros((*img1_of.shape, 3), dtype=np.uint8)
                hsv_of[...,0] = ang_of*180/np.pi/2
                hsv_of[...,1] = 255
                hsv_of[...,2] = cv2.normalize(mag_of, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                flow_rgb_of = cv2.cvtColor(hsv_of, cv2.COLOR_HSV2RGB)

                fig_of, axes_of = plt.subplots(1, 3, figsize=(15, 5), facecolor='#080810')
                axes_of[0].imshow(img1_of, cmap='inferno', origin='lower'); axes_of[0].set_title('Frame 1', color='white'); axes_of[0].axis('off')
                axes_of[1].imshow(img2_of, cmap='inferno', origin='lower'); axes_of[1].set_title('Frame 2', color='white'); axes_of[1].axis('off')
                axes_of[2].imshow(flow_rgb_of, origin='lower'); axes_of[2].set_title('Optical Flow (Hue=Dir, V=Speed)', color='white'); axes_of[2].axis('off')
                fig_of.suptitle('Dense Optical Flow — Solar Feature Motion', color='white', fontsize=13)
                st.pyplot(fig_of, width='stretch')
                plt.close(fig_of)

                # Quiver plot using Plotly
                step = quiver_step
                Y_q, X_q = np.mgrid[step//2:sz_of:step, step//2:sz_of:step]
                U_q = flow_of[Y_q, X_q, 0]
                V_q = flow_of[Y_q, X_q, 1]
                speed = np.sqrt(U_q**2 + V_q**2)

                fig_qv = go.Figure()
                fig_qv.add_trace(go.Heatmap(z=normalize_img(mag_of), colorscale='hot', showscale=True,
                                             colorbar=dict(title='Flow Speed', tickfont=dict(color='white', size=9))))
                for i in range(X_q.shape[0]):
                    for j in range(X_q.shape[1]):
                        if speed[i,j] > 0.5:
                            scale = min(step*0.8, step*0.8*speed[i,j]/speed.max())
                            fig_qv.add_annotation(
                                x=X_q[i,j]+U_q[i,j]*scale, y=Y_q[i,j]+V_q[i,j]*scale,
                                ax=X_q[i,j], ay=Y_q[i,j],
                                xref='x', yref='y', axref='x', ayref='y',
                                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2,
                                arrowcolor=f'rgba(0,200,255,{min(1.0, speed[i,j]/max(speed.max(),1))})',
                            )
                fig_qv.update_layout(
                    title=dict(text='Flow Quiver Plot (arrows = motion direction & speed)',
                               font=dict(color='#44bbff', family='Space Mono', size=11)),
                    height=420, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=False, zeroline=False, color='white', range=[0, sz_of]),
                    yaxis=dict(showgrid=False, zeroline=False, color='white', range=[0, sz_of], scaleanchor='x'),
                )
                st.plotly_chart(fig_qv, width='stretch')

                c1f, c2f, c3f = st.columns(3)
                c1f.metric("Mean Flow Speed", f"{mag_of.mean():.2f} px/frame")
                c2f.metric("Max Flow Speed",  f"{mag_of.max():.2f} px/frame")
                c3f.metric("Active Pixels (>0.5px)", f"{(mag_of>0.5).sum():,}")
        else:
            st.info("Upload two FITS frames above to compute optical flow.")
