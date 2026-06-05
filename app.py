import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bitcoin Direction Predictor",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* Dark crypto theme */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%);
    border-right: 1px solid #1e3a5f;
}

[data-testid="stSidebar"] .stRadio label {
    font-family: 'Space Mono', monospace;
    color: #94a3b8;
    font-size: 0.85rem;
}

/* Headers */
h1, h2, h3 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #0f1629 0%, #1a2744 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin: 8px 0;
}

.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #f7931a;
}

.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 4px;
}

/* Prediction result */
.pred-naik {
    background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
    border: 2px solid #10b981;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    margin: 20px 0;
}

.pred-turun {
    background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    margin: 20px 0;
}

.pred-label {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}

.pred-sub {
    font-size: 0.9rem;
    color: #cbd5e1;
    margin-top: 8px;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #f7931a;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    margin-bottom: 4px;
}

/* Info box */
.info-box {
    background: #0f1629;
    border-left: 3px solid #f7931a;
    border-radius: 0 8px 8px 0;
    padding: 16px 20px;
    margin: 12px 0;
    font-size: 0.9rem;
    color: #cbd5e1;
    line-height: 1.7;
}

/* Conclusion box */
.conclusion-box {
    background: linear-gradient(135deg, #0f1629 0%, #1a2744 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 24px;
    margin: 12px 0;
}

/* Streamlit overrides */
.stSlider > div > div > div > div {
    background: #f7931a !important;
}

div[data-testid="stMetric"] {
    background: #0f1629;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px;
}

.stButton button {
    background: linear-gradient(135deg, #f7931a, #e67e00);
    color: #0a0e1a;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.95rem;
    border: none;
    border-radius: 8px;
    padding: 12px 32px;
    width: 100%;
    transition: all 0.2s;
    letter-spacing: 0.05em;
}

.stButton button:hover {
    background: linear-gradient(135deg, #ffaa33, #f7931a);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(247,147,26,0.3);
}

/* Tab styling */
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #64748b;
}

.stTabs [aria-selected="true"] {
    color: #f7931a !important;
    border-bottom-color: #f7931a !important;
}

/* Number input */
.stNumberInput input {
    font-family: 'Space Mono', monospace;
    background: #0f1629;
    color: #e2e8f0;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
}

/* History table */
.history-row-naik {
    color: #10b981;
}
.history-row-turun {
    color: #ef4444;
}

/* Warning/info override */
.stAlert {
    background: #0f1629;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ─── LOAD MODEL & DATA ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base = os.path.dirname(__file__)
    with open(os.path.join(base, 'model_rf_tuned.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    return pd.read_csv(os.path.join(base, 'bitcoin_clean.csv'))

@st.cache_data
def load_stats():
    base = os.path.dirname(__file__)
    with open(os.path.join(base, 'feature_stats.json')) as f:
        return json.load(f)

model = load_model()
df = load_data()
stats = load_stats()

# Feature config
FITUR_KOLOM = ['open','high','low','close','volume','sp500_close','gold_close',
               'dxy_close','fng_score','hash_rate','google_trends_score','btc_vol_7d','btc_vol_14d']

# Top 6 by importance (from analysis)
TOP6 = ['gold_close', 'sp500_close', 'dxy_close', 'close', 'fng_score', 'btc_vol_14d']
RANDOM_COLS = [c for c in FITUR_KOLOM if c not in TOP6]

# ─── SESSION STATE ───────────────────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0;'>
        <div style='font-size:3rem;'>₿</div>
        <div style='font-family:Space Mono,monospace; font-size:1rem; color:#f7931a; font-weight:700;'>BTC PREDICTOR</div>
        <div style='font-size:0.72rem; color:#475569; margin-top:4px;'>Random Forest · Tuned</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    menu = st.radio(
        "NAVIGASI",
        ["📊  Dataset & Visualisasi", "🔮  Prediksi Arah BTC", "📝  Kesimpulan & Saran"],
        label_visibility="visible"
    )

    st.markdown("---")
    st.markdown(f"""
    <div style='font-family:Space Mono,monospace; font-size:0.7rem; color:#475569; padding:8px;'>
    📁 Dataset: 2021–2026<br>
    📈 Total Data: {len(df):,} baris<br>
    🎯 Model: RF Tuned<br>
    ⚙️ max_depth: None<br>
    ⚙️ min_samples_split: 5<br>
    ⚙️ n_estimators: 100
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MENU 1 — DATASET & VISUALISASI (INTERACTIVE)
# ══════════════════════════════════════════════════════════════════════════════

# Plotly layout base config
PLOTLY_LAYOUT = dict(
    paper_bgcolor='#0a0e1a',
    plot_bgcolor='#0f1629',
    font=dict(color='#94a3b8', family='Space Mono, monospace', size=11),
    title_font=dict(color='#e2e8f0', size=14),
    xaxis=dict(gridcolor='#1e3a5f', zerolinecolor='#1e3a5f'),
    yaxis=dict(gridcolor='#1e3a5f', zerolinecolor='#1e3a5f'),
    legend=dict(bgcolor='#0f1629', bordercolor='#1e3a5f', borderwidth=1),
    margin=dict(l=50, r=30, t=50, b=40),
    hovermode='x unified',
)

if "Dataset" in menu:
    df['date'] = pd.to_datetime(df['date'])

    st.markdown("""
    <div style='margin-bottom:8px;'>
        <span class='section-header'>Menu 01</span>
        <h1 style='color:#f7931a; margin:0; font-size:2.4rem;'>Dataset & Visualisasi</h1>
        <p style='color:#64748b; font-family:Space Mono,monospace; font-size:0.8rem;'>Bitcoin Market Analysis · 2021–2026 · Interaktif</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Overview stats
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Hari", f"{len(df):,}")
    with col2:
        st.metric("Harga Rata-rata", f"${df['close'].mean():,.0f}")
    with col3:
        st.metric("Harga Tertinggi", f"${df['close'].max():,.0f}")
    with col4:
        st.metric("Harga Terendah", f"${df['close'].min():,.0f}")
    with col5:
        naik_pct = df['target_direction'].mean() * 100
        st.metric("Frekuensi Naik", f"{naik_pct:.1f}%")

    st.markdown("---")

    # ── Tentang Dataset
    st.markdown("### 📋 Tentang Dataset")
    st.markdown("""
    <div class='info-box'>
    Dataset ini berisi data historis harian pasar Bitcoin dari <b>Januari 2021 hingga Januari 2026</b> (±5 tahun / 1.826 hari).
    Terdiri dari <b>22 kolom</b> yang mencakup:<br><br>
    • <b>Data Harga OHLCV Bitcoin</b> — Open, High, Low, Close, Volume perdagangan harian<br>
    • <b>Indikator Makroekonomi</b> — Harga Emas, Indeks S&P500, Indeks Dollar AS (DXY)<br>
    • <b>Indikator Sentimen & On-Chain</b> — Fear & Greed Index, Hash Rate, Google Trends<br>
    • <b>Fitur Turunan</b> — Return harian BTC, Log Return, Volatilitas 7 & 14 hari<br>
    • <b>Target Prediksi</b> — <code>target_direction</code>: 1 = Harga esok naik, 0 = Harga esok turun
    </div>
    """, unsafe_allow_html=True)

    # ── Tampilan Dataset Lengkap
    st.markdown("### 🗃️ Tampilan Dataset")

    with st.expander("⚙️ Filter & Pengaturan Tampilan Dataset", expanded=True):
        fc1, fc2, fc3 = st.columns([2, 2, 1])
        with fc1:
            all_cols = list(df.columns)
            selected_cols = st.multiselect(
                "Pilih Kolom yang Ditampilkan",
                options=all_cols,
                default=all_cols,
                key='col_select'
            )
        with fc2:
            date_min = df['date'].min().date()
            date_max = df['date'].max().date()
            date_range = st.date_input(
                "Filter Rentang Tanggal",
                value=(date_min, date_max),
                min_value=date_min,
                max_value=date_max,
                key='date_range'
            )
        with fc3:
            dir_filter = st.radio(
                "Filter Target",
                ["Semua", "Naik (1)", "Turun (0)"],
                key='dir_filter'
            )

    df_display = df.copy()
    if len(date_range) == 2:
        df_display = df_display[
            (df_display['date'].dt.date >= date_range[0]) &
            (df_display['date'].dt.date <= date_range[1])
        ]
    if dir_filter == "Naik (1)":
        df_display = df_display[df_display['target_direction'] == 1]
    elif dir_filter == "Turun (0)":
        df_display = df_display[df_display['target_direction'] == 0]

    if selected_cols:
        df_show = df_display[selected_cols].reset_index(drop=True)
    else:
        df_show = df_display.reset_index(drop=True)

    st.caption(f"Menampilkan **{len(df_show):,}** baris · **{len(df_show.columns)}** kolom")
    st.dataframe(df_show, use_container_width=True, height=400)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 1 — HARGA BTC HISTORIS (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 📈 Visualisasi 1 — Pergerakan Harga Bitcoin")

    with st.expander("⚙️ Pengaturan Grafik Harga", expanded=True):
        vc1, vc2 = st.columns([3, 1])
        with vc1:
            price_cols = st.multiselect(
                "Pilih kolom harga yang ditampilkan:",
                options=['close', 'open', 'high', 'low'],
                default=['close'],
                key='price_select'
            )
        with vc2:
            show_volume = st.checkbox("Tampilkan Volume", value=False, key='show_vol')
            show_fng    = st.checkbox("Tampilkan FnG Index", value=False, key='show_fng')

    if price_cols:
        color_map = {'close': '#f7931a', 'open': '#3b82f6', 'high': '#10b981', 'low': '#ef4444'}
        rows = 1 + int(show_volume) + int(show_fng)
        row_heights = [0.6] + ([0.2] * (rows - 1))

        subplot_titles = ['Harga BTC (USD)']
        if show_volume: subplot_titles.append('Volume')
        if show_fng:    subplot_titles.append('Fear & Greed Index')

        fig_price = make_subplots(
            rows=rows, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=row_heights,
            subplot_titles=subplot_titles
        )

        for col_name in price_cols:
            fig_price.add_trace(go.Scatter(
                x=df['date'], y=df[col_name],
                name=col_name.upper(),
                line=dict(color=color_map.get(col_name, '#ffffff'), width=1.5),
                fill='tozeroy' if col_name == 'close' and len(price_cols) == 1 else None,
                fillcolor='rgba(247,147,26,0.05)',
                hovertemplate=f'<b>{col_name.upper()}</b>: $%{{y:,.0f}}<extra></extra>'
            ), row=1, col=1)

        cur_row = 2
        if show_volume:
            fig_price.add_trace(go.Bar(
                x=df['date'], y=df['volume'],
                name='Volume',
                marker_color='#334155',
                hovertemplate='<b>Volume</b>: %{y:,.0f}<extra></extra>'
            ), row=cur_row, col=1)
            cur_row += 1

        if show_fng:
            fig_price.add_trace(go.Scatter(
                x=df['date'], y=df['fng_score'],
                name='Fear & Greed',
                line=dict(color='#a855f7', width=1.5),
                fill='tozeroy', fillcolor='rgba(168,85,247,0.08)',
                hovertemplate='<b>FnG</b>: %{y:.0f}<extra></extra>'
            ), row=cur_row, col=1)
            fig_price.add_hline(y=50, line_dash='dash', line_color='#475569',
                                annotation_text='Neutral (50)', row=cur_row, col=1)

        fig_price.update_layout(
            **PLOTLY_LAYOUT,
            height=250 + 120 * (rows - 1),
            showlegend=True,
        )
        fig_price.update_yaxes(tickprefix='$', tickformat=',.0f', row=1, col=1)
        st.plotly_chart(fig_price, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
        🔍 <b>Insight:</b> Harga Bitcoin menunjukkan volatilitas sangat tinggi. Dua bull market besar terjadi
        di 2021 dan 2024–2025 dengan koreksi tajam di antaranya. Harga ATH tercatat di atas $124.000.
        Volume tinggi umumnya muncul bersamaan dengan pergerakan harga yang ekstrem.
        </div>""", unsafe_allow_html=True)
    else:
        st.info("Pilih minimal satu kolom harga untuk ditampilkan.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 2 — PERBANDINGAN ASET (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 🔄 Visualisasi 2 — Perbandingan Antar Aset")

    with st.expander("⚙️ Pengaturan Perbandingan Aset", expanded=True):
        ac1, ac2 = st.columns([3, 1])
        with ac1:
            asset_options = {
                'BTC Close': 'close',
                'S&P500': 'sp500_close',
                'Gold': 'gold_close',
                'DXY': 'dxy_close',
                'Hash Rate': 'hash_rate',
                'Google Trends': 'google_trends_score',
            }
            selected_assets = st.multiselect(
                "Pilih aset/indikator untuk dibandingkan (min. 1):",
                options=list(asset_options.keys()),
                default=['BTC Close', 'S&P500', 'Gold'],
                key='asset_compare'
            )
        with ac2:
            normalize = st.checkbox("Normalisasi (0–100)", value=True, key='normalize',
                                    help="Normalisasi agar skala semua aset bisa dibandingkan")
            chart_type_asset = st.radio("Tipe Grafik", ["Line", "Area"], key='chart_asset')

    if selected_assets:
        asset_colors = {
            'BTC Close':     '#f7931a',
            'S&P500':        '#3b82f6',
            'Gold':          '#f59e0b',
            'DXY':           '#ef4444',
            'Hash Rate':     '#10b981',
            'Google Trends': '#a855f7',
        }
        fig_asset = go.Figure()
        for asset_name in selected_assets:
            col_key = asset_options[asset_name]
            series = df[col_key].dropna()
            y_vals = series
            if normalize:
                mn, mx = series.min(), series.max()
                y_vals = (series - mn) / (mx - mn) * 100 if mx != mn else series * 0

            color = asset_colors.get(asset_name, '#ffffff')
            if chart_type_asset == "Area":
                fig_asset.add_trace(go.Scatter(
                    x=df.loc[series.index, 'date'], y=y_vals,
                    name=asset_name, mode='lines',
                    line=dict(color=color, width=1.5),
                    fill='tozeroy',
                    fillcolor=color.replace('#', 'rgba(').replace(')', ',0.08)') if color.startswith('#') else color,
                    hovertemplate=f'<b>{asset_name}</b>: %{{y:.2f}}<extra></extra>'
                ))
            else:
                fig_asset.add_trace(go.Scatter(
                    x=df.loc[series.index, 'date'], y=y_vals,
                    name=asset_name, mode='lines',
                    line=dict(color=color, width=1.5),
                    hovertemplate=f'<b>{asset_name}</b>: %{{y:.2f}}<extra></extra>'
                ))

        fig_asset.update_layout(
            **PLOTLY_LAYOUT,
            height=420,
            title=f"Perbandingan Aset {'(Dinormalisasi 0–100)' if normalize else '(Nilai Asli)'}",
        )
        st.plotly_chart(fig_asset, use_container_width=True)
        st.markdown("""
        <div class='info-box'>
        🔍 <b>Insight:</b> Normalisasi memungkinkan perbandingan tren relatif antar aset berbeda skala.
        BTC dan S&P500 menunjukkan korelasi positif yang meningkat sejak 2023, sementara DXY bergerak
        berlawanan arah dengan BTC (korelasi negatif).
        </div>""", unsafe_allow_html=True)
    else:
        st.info("Pilih minimal satu aset untuk ditampilkan.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 3 — DISTRIBUSI & STATISTIK (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 📊 Visualisasi 3 — Distribusi & Statistik")

    with st.expander("⚙️ Pengaturan Distribusi", expanded=True):
        dc1, dc2, dc3 = st.columns([2, 2, 1])
        with dc1:
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c != 'target_direction']
            dist_col = st.selectbox(
                "Pilih kolom untuk distribusi:",
                options=numeric_cols,
                index=numeric_cols.index('fng_score') if 'fng_score' in numeric_cols else 0,
                key='dist_col'
            )
        with dc2:
            bins_count = st.slider("Jumlah Bin", min_value=10, max_value=100, value=30, key='bins')
        with dc3:
            split_by_dir = st.checkbox("Pisahkan\nNaik/Turun", value=False, key='split_dir')
            show_kde = st.checkbox("Tampilkan\nKDE", value=True, key='show_kde')

    fig_dist = go.Figure()

    if split_by_dir:
        for direction, label, color in [(1, 'Naik (1)', '#10b981'), (0, 'Turun (0)', '#ef4444')]:
            subset = df[df['target_direction'] == direction][dist_col].dropna()
            fig_dist.add_trace(go.Histogram(
                x=subset, name=label,
                nbinsx=bins_count,
                marker_color=color,
                opacity=0.7,
                hovertemplate=f'<b>{label}</b><br>Nilai: %{{x}}<br>Count: %{{y}}<extra></extra>'
            ))
        fig_dist.update_layout(barmode='overlay')
        if show_kde:
            for direction, label, color in [(1, 'Naik KDE', '#10b981'), (0, 'Turun KDE', '#ef4444')]:
                subset = df[df['target_direction'] == direction][dist_col].dropna()
                from scipy.stats import gaussian_kde
                kde_x = np.linspace(subset.min(), subset.max(), 300)
                kde_y = gaussian_kde(subset)(kde_x)
                scale = len(subset) * (subset.max() - subset.min()) / bins_count
                fig_dist.add_trace(go.Scatter(
                    x=kde_x, y=kde_y * scale,
                    name=label, mode='lines',
                    line=dict(color=color, width=2, dash='dot'),
                ))
    else:
        subset = df[dist_col].dropna()
        fig_dist.add_trace(go.Histogram(
            x=subset, name=dist_col,
            nbinsx=bins_count,
            marker_color='#f7931a',
            opacity=0.8,
        ))
        if show_kde:
            from scipy.stats import gaussian_kde
            kde_x = np.linspace(subset.min(), subset.max(), 300)
            kde_y = gaussian_kde(subset)(kde_x)
            scale = len(subset) * (subset.max() - subset.min()) / bins_count
            fig_dist.add_trace(go.Scatter(
                x=kde_x, y=kde_y * scale,
                name='KDE', mode='lines',
                line=dict(color='#3b82f6', width=2),
            ))

    # Mean line
    mean_val = df[dist_col].mean()
    fig_dist.add_vline(x=mean_val, line_dash='dash', line_color='#10b981',
                       annotation_text=f'Mean: {mean_val:.2f}',
                       annotation_font_color='#10b981')

    fig_dist.update_layout(
        **PLOTLY_LAYOUT,
        height=380,
        title=f"Distribusi: {dist_col}",
        bargap=0.05,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Stats summary
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    col_data = df[dist_col].dropna()
    sc1.metric("Mean",   f"{col_data.mean():.2f}")
    sc2.metric("Median", f"{col_data.median():.2f}")
    sc3.metric("Std",    f"{col_data.std():.2f}")
    sc4.metric("Min",    f"{col_data.min():.2f}")
    sc5.metric("Max",    f"{col_data.max():.2f}")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 4 — KORELASI HEATMAP (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 🔥 Visualisasi 4 — Korelasi Antar Fitur")

    with st.expander("⚙️ Pengaturan Heatmap Korelasi", expanded=True):
        all_numeric = df.select_dtypes(include=np.number).columns.tolist()
        default_corr = ['close', 'sp500_close', 'gold_close', 'dxy_close',
                        'fng_score', 'hash_rate', 'btc_vol_7d', 'btc_vol_14d',
                        'volume', 'target_direction']
        corr_cols_sel = st.multiselect(
            "Pilih kolom untuk heatmap korelasi:",
            options=all_numeric,
            default=[c for c in default_corr if c in all_numeric],
            key='corr_cols'
        )

    if len(corr_cols_sel) >= 2:
        corr_matrix = df[corr_cols_sel].corr().round(2)
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale=[
                [0.0,  '#ef4444'],
                [0.5,  '#0f1629'],
                [1.0,  '#10b981'],
            ],
            zmid=0, zmin=-1, zmax=1,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont=dict(size=10, color='#e2e8f0'),
            hovertemplate='<b>%{x}</b> vs <b>%{y}</b><br>Korelasi: %{z:.3f}<extra></extra>',
            colorbar=dict(
                tickfont=dict(color='#94a3b8'),
                title=dict(text='r', font=dict(color='#94a3b8')),
                bgcolor='#0f1629',
            )
        ))
        fig_corr.update_layout(
            **PLOTLY_LAYOUT,
            height=520,
            title='Heatmap Korelasi — Hover untuk detail',
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown("""
        <div class='info-box'>
        🔍 <b>Insight:</b> BTC (close) berkorelasi positif kuat dengan S&P500 dan Gold — menandakan BTC
        semakin berperilaku seperti aset risk-on. DXY berkorelasi negatif: Dollar kuat → BTC melemah.
        Volatilitas 7d & 14d berkorelasi negatif dengan <code>target_direction</code>.
        </div>""", unsafe_allow_html=True)
    else:
        st.info("Pilih minimal 2 kolom untuk menampilkan heatmap.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 5 — SCATTER PLOT (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 🔵 Visualisasi 5 — Scatter Plot Antar Variabel")

    with st.expander("⚙️ Pengaturan Scatter Plot", expanded=True):
        sp1, sp2, sp3 = st.columns(3)
        num_cols_scatter = df.select_dtypes(include=np.number).columns.tolist()
        with sp1:
            x_axis = st.selectbox("Sumbu X", num_cols_scatter,
                                   index=num_cols_scatter.index('fng_score'), key='scatter_x')
        with sp2:
            y_axis = st.selectbox("Sumbu Y", num_cols_scatter,
                                   index=num_cols_scatter.index('close'), key='scatter_y')
        with sp3:
            color_by_dir = st.checkbox("Warnai berdasarkan\nNaik/Turun", value=True, key='scatter_color')

    scatter_df = df[[x_axis, y_axis, 'target_direction', 'date']].dropna()
    if color_by_dir:
        fig_scatter = go.Figure()
        for direction, label, color in [(1, 'Naik (1)', '#10b981'), (0, 'Turun (0)', '#ef4444')]:
            mask = scatter_df['target_direction'] == direction
            fig_scatter.add_trace(go.Scatter(
                x=scatter_df.loc[mask, x_axis],
                y=scatter_df.loc[mask, y_axis],
                mode='markers',
                name=label,
                marker=dict(color=color, size=4, opacity=0.5),
                hovertemplate=f'<b>{x_axis}</b>: %{{x:.2f}}<br><b>{y_axis}</b>: %{{y:.2f}}<extra>{label}</extra>'
            ))
    else:
        fig_scatter = go.Figure(go.Scatter(
            x=scatter_df[x_axis], y=scatter_df[y_axis],
            mode='markers',
            marker=dict(color='#f7931a', size=4, opacity=0.5),
            hovertemplate=f'<b>{x_axis}</b>: %{{x:.2f}}<br><b>{y_axis}</b>: %{{y:.2f}}<extra></extra>'
        ))

    fig_scatter.update_layout(
        **PLOTLY_LAYOUT,
        height=420,
        title=f'Scatter: {x_axis} vs {y_axis}',
        xaxis_title=x_axis,
        yaxis_title=y_axis,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # VIZ 6 — FEATURE IMPORTANCE (INTERAKTIF)
    # ══════════════════════════════════════════════════════════
    st.markdown("### 🏆 Visualisasi 6 — Feature Importance (Random Forest Tuned)")

    importances = model.feature_importances_
    fi_df = pd.DataFrame({
        'Fitur': FITUR_KOLOM,
        'Importance': importances,
        'Kategori': ['Top 6 (Input User)' if f in TOP6 else 'Fitur Random' for f in FITUR_KOLOM]
    }).sort_values('Importance', ascending=True)

    with st.expander("⚙️ Pengaturan Feature Importance", expanded=True):
        fi1, fi2 = st.columns([3, 1])
        with fi1:
            show_top = st.slider("Tampilkan N fitur teratas:", 3, len(fi_df), len(fi_df), key='fi_top')
        with fi2:
            fi_type = st.radio("Tampilkan:", ["Semua", "Top 6 Saja", "Random Saja"], key='fi_type')

    fi_filtered = fi_df.tail(show_top)
    if fi_type == "Top 6 Saja":
        fi_filtered = fi_filtered[fi_filtered['Kategori'] == 'Top 6 (Input User)']
    elif fi_type == "Random Saja":
        fi_filtered = fi_filtered[fi_filtered['Kategori'] == 'Fitur Random']

    fi_colors = ['#f7931a' if k == 'Top 6 (Input User)' else '#334155' for k in fi_filtered['Kategori']]

    fig_fi = go.Figure(go.Bar(
        x=fi_filtered['Importance'],
        y=fi_filtered['Fitur'],
        orientation='h',
        marker=dict(color=fi_colors, line=dict(color='#0a0e1a', width=0.5)),
        text=[f"{v:.4f}" for v in fi_filtered['Importance']],
        textposition='outside',
        textfont=dict(color='#94a3b8', size=10),
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>',
        customdata=fi_filtered['Kategori'],
        name=''
    ))

    fig_fi.add_trace(go.Bar(
        x=[None], y=[None], name='Top 6 (Input User)',
        marker_color='#f7931a', showlegend=True
    ))
    fig_fi.add_trace(go.Bar(
        x=[None], y=[None], name='Fitur Random',
        marker_color='#334155', showlegend=True
    ))

    fig_fi.update_layout(
        **PLOTLY_LAYOUT,
        height=max(350, len(fi_filtered) * 38 + 80),
        title='Feature Importance — Hover untuk nilai detail',
        xaxis_title='Importance Score',
        showlegend=True,
        barmode='relative',
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    st.markdown("""
    <div class='info-box'>
    🔍 <b>Insight:</b> Fitur makroekonomi mendominasi — <b>sp500_close</b>, <b>gold_close</b>, dan <b>dxy_close</b>
    adalah tiga terpenting. BTC semakin terintegrasi dengan pasar keuangan global.
    <b>btc_vol_14d</b> dan <b>close</b> juga signifikan sebagai indikator teknikal.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MENU 2 — PREDIKSI
# ══════════════════════════════════════════════════════════════════════════════
elif "Prediksi" in menu:
    st.markdown("""
    <div style='margin-bottom:8px;'>
        <span class='section-header'>Menu 02</span>
        <h1 style='color:#f7931a; margin:0; font-size:2.4rem;'>Prediksi Arah BTC</h1>
        <p style='color:#64748b; font-family:Space Mono,monospace; font-size:0.8rem;'>Isi 6 fitur utama · Sisanya otomatis diisi secara acak</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
    ⚙️ Model yang digunakan adalah <b>Random Forest (Tuned)</b> dengan parameter terbaik:
    <code>n_estimators=100</code>, <code>max_depth=None</code>, <code>min_samples_split=5</code>.
    Anda cukup mengisi <b>6 fitur paling berpengaruh</b> di bawah ini. Fitur lainnya akan diisi
    otomatis menggunakan nilai acak sesuai range dari dataset historis.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎛️ Input Fitur Utama")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-header">🥇 Gold Close (Harga Emas)</p>', unsafe_allow_html=True)
        gold_close = st.number_input(
            "Harga Emas (USD/troy oz)",
            min_value=float(stats['gold_close']['min']),
            max_value=float(stats['gold_close']['max']),
            value=float(stats['gold_close']['mean']),
            step=10.0, key='gold',
            help=f"Range dataset: ${stats['gold_close']['min']:.0f} – ${stats['gold_close']['max']:.0f}"
        )

        st.markdown('<p class="section-header">📈 S&P500 Close</p>', unsafe_allow_html=True)
        sp500_close = st.number_input(
            "Indeks S&P500",
            min_value=float(stats['sp500_close']['min']),
            max_value=float(stats['sp500_close']['max']),
            value=float(stats['sp500_close']['mean']),
            step=10.0, key='sp500',
            help=f"Range dataset: {stats['sp500_close']['min']:.0f} – {stats['sp500_close']['max']:.0f}"
        )

        st.markdown('<p class="section-header">💵 DXY Close (Indeks Dollar)</p>', unsafe_allow_html=True)
        dxy_close = st.number_input(
            "US Dollar Index",
            min_value=float(stats['dxy_close']['min']),
            max_value=float(stats['dxy_close']['max']),
            value=float(stats['dxy_close']['mean']),
            step=0.1, key='dxy',
            help=f"Range dataset: {stats['dxy_close']['min']:.1f} – {stats['dxy_close']['max']:.1f}"
        )

    with col2:
        st.markdown('<p class="section-header">₿ BTC Close Price</p>', unsafe_allow_html=True)
        close = st.number_input(
            "Harga BTC Hari Ini (USD)",
            min_value=float(stats['close']['min']),
            max_value=float(stats['close']['max']),
            value=float(stats['close']['mean']),
            step=100.0, key='close',
            help=f"Range dataset: ${stats['close']['min']:.0f} – ${stats['close']['max']:.0f}"
        )

        st.markdown('<p class="section-header">😱 Fear & Greed Index</p>', unsafe_allow_html=True)
        fng_score = st.slider(
            "Skor (0=Extreme Fear, 100=Extreme Greed)",
            min_value=int(stats['fng_score']['min']),
            max_value=int(stats['fng_score']['max']),
            value=int(stats['fng_score']['mean']),
            key='fng'
        )
        fng_label = "😱 Extreme Fear" if fng_score < 25 else "😟 Fear" if fng_score < 45 else "😐 Neutral" if fng_score < 55 else "😊 Greed" if fng_score < 75 else "🤑 Extreme Greed"
        st.caption(f"Kondisi Sentimen: **{fng_label}**")

        st.markdown('<p class="section-header">📉 BTC Volatilitas 14 Hari</p>', unsafe_allow_html=True)
        btc_vol_14d = st.number_input(
            "Volatilitas 14 Hari (0.00 – 0.10)",
            min_value=float(stats['btc_vol_14d']['min']),
            max_value=float(stats['btc_vol_14d']['max']),
            value=float(stats['btc_vol_14d']['mean']),
            step=0.001, format="%.4f", key='vol14',
            help=f"Range dataset: {stats['btc_vol_14d']['min']:.4f} – {stats['btc_vol_14d']['max']:.4f}"
        )

    st.markdown("---")

    # Random seed info
    rand_seed = np.random.randint(0, 9999)
    with st.expander("🎲 Lihat nilai fitur acak yang akan digunakan"):
        rng = np.random.default_rng(rand_seed)
        rand_vals = {}
        for col in RANDOM_COLS:
            rand_vals[col] = round(float(rng.uniform(stats[col]['min'], stats[col]['max'])), 4)
        rand_df = pd.DataFrame(rand_vals, index=['Nilai']).T
        rand_df.columns = ['Nilai Acak']
        st.dataframe(rand_df, use_container_width=True)

    # ── Tombol Prediksi
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔮  PREDIKSI ARAH BTC ESOK HARI"):
        rng = np.random.default_rng(rand_seed)
        input_dict = {col: rng.uniform(stats[col]['min'], stats[col]['max']) for col in RANDOM_COLS}
        input_dict.update({
            'gold_close': gold_close,
            'sp500_close': sp500_close,
            'dxy_close': dxy_close,
            'close': close,
            'fng_score': fng_score,
            'btc_vol_14d': btc_vol_14d,
        })

        input_df = pd.DataFrame([input_dict])[FITUR_KOLOM]
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        confidence = proba[prediction]

        # ── Tampilkan Hasil
        if prediction == 1:
            st.markdown(f"""
            <div class='pred-naik'>
                <div class='pred-label'>📈 HARGA NAIK</div>
                <div class='pred-sub'>Model memprediksi harga Bitcoin akan <b>NAIK</b> esok hari</div>
                <div style='font-family:Space Mono,monospace; font-size:1.1rem; color:#6ee7b7; margin-top:12px;'>
                    Confidence: {confidence*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='pred-turun'>
                <div class='pred-label'>📉 HARGA TURUN</div>
                <div class='pred-sub'>Model memprediksi harga Bitcoin akan <b>TURUN</b> esok hari</div>
                <div style='font-family:Space Mono,monospace; font-size:1.1rem; color:#fca5a5; margin-top:12px;'>
                    Confidence: {confidence*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Simpan ke riwayat
        st.session_state.history.append({
            'Waktu': datetime.now().strftime('%H:%M:%S'),
            'BTC Close': f"${close:,.0f}",
            'Gold': f"${gold_close:,.0f}",
            'S&P500': f"{sp500_close:,.0f}",
            'DXY': f"{dxy_close:.1f}",
            'FnG': fng_score,
            'Vol14d': f"{btc_vol_14d:.4f}",
            'Prediksi': '📈 NAIK' if prediction == 1 else '📉 TURUN',
            'Confidence': f"{confidence*100:.1f}%",
            '_pred_num': prediction
        })

    # ── Riwayat Prediksi
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 🕐 Riwayat Prediksi")

        hist_df = pd.DataFrame(st.session_state.history)

        # Tabel riwayat
        display_cols = ['Waktu','BTC Close','Gold','S&P500','DXY','FnG','Vol14d','Prediksi','Confidence']
        st.dataframe(
            hist_df[display_cols],
            use_container_width=True,
            hide_index=True
        )

        # Grafik riwayat
        st.markdown("#### 📊 Grafik Riwayat Prediksi")
        fig_h, ax_h = plt.subplots(figsize=(10, 3.5))
        fig_h.patch.set_facecolor('#0a0e1a')
        ax_h.set_facecolor('#0f1629')

        preds = [r['_pred_num'] for r in st.session_state.history]
        times = [r['Waktu'] for r in st.session_state.history]
        colors_h = ['#10b981' if p == 1 else '#ef4444' for p in preds]

        ax_h.bar(range(len(preds)), preds, color=colors_h, edgecolor='#0a0e1a', width=0.6)
        ax_h.set_xticks(range(len(times)))
        ax_h.set_xticklabels(times, rotation=45, ha='right', color='#64748b', fontsize=8)
        ax_h.set_yticks([0, 1])
        ax_h.set_yticklabels(['TURUN', 'NAIK'], color='#94a3b8', fontsize=9)
        ax_h.set_title(f'Riwayat {len(preds)} Prediksi Terakhir',
                       color='#e2e8f0', fontsize=10, fontfamily='monospace')
        ax_h.spines[:].set_color('#1e3a5f')
        ax_h.tick_params(colors='#64748b')
        naik_count = sum(preds)
        turun_count = len(preds) - naik_count
        ax_h.set_xlabel(
            f"Total: {naik_count}x Naik (🟢)  |  {turun_count}x Turun (🔴)",
            color='#64748b', fontsize=9
        )
        plt.tight_layout()
        st.pyplot(fig_h)

        if st.button("🗑️  Hapus Riwayat"):
            st.session_state.history = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# MENU 3 — KESIMPULAN & SARAN
# ══════════════════════════════════════════════════════════════════════════════
elif "Kesimpulan" in menu:
    st.markdown("""
    <div style='margin-bottom:8px;'>
        <span class='section-header'>Menu 03</span>
        <h1 style='color:#f7931a; margin:0; font-size:2.4rem;'>Kesimpulan & Saran</h1>
        <p style='color:#64748b; font-family:Space Mono,monospace; font-size:0.8rem;'>Ringkasan Temuan & Rekomendasi</p>
    </div>
    """, unsafe_allow_html=True)

    # Kesimpulan
    st.markdown("### 📌 Kesimpulan")

    kesimpulan_items = [
        ("🏆 Model Terbaik: Random Forest (Tuned)",
         "Setelah membandingkan 9 skenario eksperimen (Logistic Regression, Random Forest, Decision Tree, XGBoost, dan LightGBM — masing-masing versi default dan tuned), model <b>Random Forest dengan hyperparameter tuning</b> menghasilkan performa terbaik secara keseluruhan berdasarkan F1-Score sebagai metrik utama."),

        ("📊 Fitur Makroekonomi Paling Dominan",
         "Fitur <b>Gold Close</b>, <b>S&P500 Close</b>, dan <b>DXY Close</b> terbukti menjadi prediktor terkuat dalam model. Hal ini mengindikasikan bahwa pergerakan Bitcoin semakin terhubung dengan dinamika pasar keuangan global, bukan semata-mata ditentukan oleh faktor internal kripto."),

        ("⚖️ Dataset Cukup Seimbang",
         "Proporsi label target (52% naik vs 48% turun) tergolong seimbang sehingga model tidak mengalami class imbalance yang signifikan. Teknik stratified split juga diterapkan untuk menjaga konsistensi distribusi pada data latih dan uji."),

        ("📉 Volatilitas sebagai Sinyal Penting",
         "Volatilitas 14 hari (<b>btc_vol_14d</b>) masuk dalam kelompok fitur terpenting. Periode volatilitas tinggi cenderung berkorelasi negatif dengan arah harga esok hari — sinyal bahwa koreksi harga lebih mungkin terjadi setelah periode pergerakan yang ekstrem."),

        ("🎯 Keterbatasan Model",
         "Model ini bersifat klasifikasi arah (naik/turun) dan tidak memprediksi besaran pergerakan harga. Model juga tidak mempertimbangkan faktor berita, regulasi, atau sentimen media sosial secara real-time yang dapat mempengaruhi harga Bitcoin secara signifikan."),
    ]

    for title, desc in kesimpulan_items:
        st.markdown(f"""
        <div class='conclusion-box'>
            <b style='color:#f7931a; font-size:1rem;'>{title}</b>
            <p style='color:#cbd5e1; margin-top:10px; margin-bottom:0; line-height:1.7; font-size:0.9rem;'>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 Saran & Rekomendasi")

    saran_items = [
        ("🔄 Integrasikan Data Sentimen Real-Time",
         "Tambahkan fitur seperti Twitter/X sentiment score, Reddit activity, dan on-chain metrics (SOPR, NVT Ratio) untuk meningkatkan akurasi prediksi, terutama dalam mendeteksi perubahan tren yang didorong sentimen pasar."),

        ("📅 Gunakan Model Time-Series",
         "Pertimbangkan pendekatan <b>LSTM</b> atau <b>Transformer-based model</b> yang dirancang khusus untuk data sekuensial. Model tabular seperti Random Forest mengabaikan urutan temporal yang seringkali krusial dalam prediksi harga aset."),

        ("🔁 Retrain Berkala",
         "Model perlu di-retrain secara berkala (misal: bulanan atau triwulanan) menggunakan data terbaru. Pasar kripto sangat dinamis dan distribusi data dapat berubah secara signifikan (concept drift) dalam waktu singkat."),

        ("⚠️ Jangan Gunakan sebagai Satu-satunya Acuan Trading",
         "Hasil prediksi model ini <b>tidak boleh</b> dijadikan satu-satunya dasar keputusan investasi. Model ini adalah alat bantu analisis — selalu kombinasikan dengan analisis teknikal, fundamental, dan manajemen risiko yang ketat."),

        ("📐 Eksplorasi Feature Engineering Lanjutan",
         "Tambahkan fitur seperti RSI, MACD, Bollinger Bands, dan moving averages sebagai input tambahan. Indikator teknikal ini banyak digunakan trader profesional dan berpotensi meningkatkan kemampuan prediktif model secara signifikan."),
    ]

    for i, (title, desc) in enumerate(saran_items):
        st.markdown(f"""
        <div class='conclusion-box' style='border-left: 3px solid #3b82f6;'>
            <b style='color:#60a5fa; font-size:1rem;'>{title}</b>
            <p style='color:#cbd5e1; margin-top:10px; margin-bottom:0; line-height:1.7; font-size:0.9rem;'>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; padding:32px; background: linear-gradient(135deg, #0f1629, #1a2744);
                border-radius:16px; border:1px solid #1e3a5f; margin-top:16px;'>
        <div style='font-size:2.5rem;'>₿</div>
        <div style='font-family:Space Mono,monospace; color:#f7931a; font-size:1rem; font-weight:700; margin-top:8px;'>
            Bitcoin Direction Predictor
        </div>
        <div style='color:#475569; font-size:0.8rem; margin-top:8px;'>
            Dibuat menggunakan Random Forest · Dataset 2021–2026 · 1.826 Hari Data
        </div>
        <div style='color:#334155; font-size:0.72rem; margin-top:12px; font-family:Space Mono,monospace;'>
            ⚠️ Disclaimer: Aplikasi ini hanya untuk keperluan akademik/riset. Bukan saran investasi.
        </div>
    </div>
    """, unsafe_allow_html=True)
