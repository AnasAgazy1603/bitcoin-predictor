import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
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
# MENU 1 — DATASET & VISUALISASI
# ══════════════════════════════════════════════════════════════════════════════
if "Dataset" in menu:
    st.markdown("""
    <div style='margin-bottom:8px;'>
        <span class='section-header'>Menu 01</span>
        <h1 style='color:#f7931a; margin:0; font-size:2.4rem;'>Dataset & Visualisasi</h1>
        <p style='color:#64748b; font-family:Space Mono,monospace; font-size:0.8rem;'>Bitcoin Market Analysis · 2021–2026</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Overview stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Hari", f"{len(df):,}")
    with col2:
        st.metric("Harga BTC Rata-rata", f"${df['close'].mean():,.0f}")
    with col3:
        st.metric("Harga BTC Tertinggi", f"${df['close'].max():,.0f}")
    with col4:
        naik_pct = df['target_direction'].mean()*100
        st.metric("Frekuensi Naik", f"{naik_pct:.1f}%")

    st.markdown("---")

    # ── Penjelasan Dataset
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

    st.markdown("---")
    st.markdown("### 📈 Visualisasi Data")

    # ── VIZ 1: Harga BTC Historis
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    fig1.patch.set_facecolor('#0a0e1a')
    ax1.set_facecolor('#0f1629')

    df['date'] = pd.to_datetime(df['date'])
    ax1.plot(df['date'], df['close'], color='#f7931a', linewidth=1.5, alpha=0.9)
    ax1.fill_between(df['date'], df['close'], alpha=0.08, color='#f7931a')
    ax1.set_title('Pergerakan Harga Bitcoin (Close Price) 2021–2026',
                  color='#e2e8f0', fontsize=12, pad=12, fontfamily='monospace')
    ax1.tick_params(colors='#64748b', labelsize=8)
    ax1.spines[:].set_color('#1e3a5f')
    ax1.set_ylabel('USD ($)', color='#64748b', fontsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    plt.tight_layout()
    st.pyplot(fig1)
    st.markdown("""
    <div class='info-box'>
    🔍 <b>Insight:</b> Harga Bitcoin menunjukkan volatilitas yang sangat tinggi selama periode 2021–2026.
    Terdapat dua fase bull market yang signifikan (2021 dan 2024–2025) dengan koreksi tajam di antara keduanya.
    Harga tertinggi tercatat di atas $124.000, jauh melampaui ATH sebelumnya.
    </div>
    """, unsafe_allow_html=True)

    # ── VIZ 2: Distribusi Target
    col_v1, col_v2 = st.columns(2)

    with col_v1:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor('#0a0e1a')
        ax2.set_facecolor('#0f1629')
        counts = df['target_direction'].value_counts()
        colors = ['#ef4444', '#10b981']
        wedges, texts, autotexts = ax2.pie(
            counts.values, labels=['Turun (0)', 'Naik (1)'],
            autopct='%1.1f%%', colors=colors,
            textprops={'color': '#e2e8f0', 'fontsize': 9},
            startangle=90, wedgeprops={'edgecolor': '#0a0e1a', 'linewidth': 2}
        )
        for at in autotexts:
            at.set_color('#0a0e1a')
            at.set_fontweight('bold')
        ax2.set_title('Distribusi Target (Naik vs Turun)',
                      color='#e2e8f0', fontsize=10, fontfamily='monospace')
        plt.tight_layout()
        st.pyplot(fig2)

    with col_v2:
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        fig3.patch.set_facecolor('#0a0e1a')
        ax3.set_facecolor('#0f1629')
        ax3.hist(df['fng_score'], bins=30, color='#f7931a', alpha=0.8, edgecolor='#0a0e1a')
        ax3.axvline(df['fng_score'].mean(), color='#10b981', linestyle='--', linewidth=1.5,
                    label=f"Mean: {df['fng_score'].mean():.1f}")
        ax3.set_title('Distribusi Fear & Greed Index',
                      color='#e2e8f0', fontsize=10, fontfamily='monospace')
        ax3.tick_params(colors='#64748b', labelsize=8)
        ax3.spines[:].set_color('#1e3a5f')
        ax3.set_xlabel('Skor FnG (0=Extreme Fear, 100=Extreme Greed)', color='#64748b', fontsize=8)
        ax3.legend(fontsize=8, facecolor='#0f1629', labelcolor='#e2e8f0')
        plt.tight_layout()
        st.pyplot(fig3)

    st.markdown("""
    <div class='info-box'>
    🔍 <b>Insight:</b> Dataset cukup seimbang — 52% hari harga naik vs 48% turun, sehingga model tidak bias.
    Fear & Greed Index rata-rata berada di kisaran 48 (netral), menandakan pasar berada di kondisi
    seimbang antara fear dan greed sepanjang periode analisis.
    </div>
    """, unsafe_allow_html=True)

    # ── VIZ 3: Korelasi Heatmap
    st.markdown("#### 🔥 Korelasi Antar Fitur")
    corr_cols = ['close', 'sp500_close', 'gold_close', 'dxy_close', 'fng_score',
                 'hash_rate', 'btc_vol_7d', 'btc_vol_14d', 'volume', 'target_direction']
    corr = df[corr_cols].corr()

    fig4, ax4 = plt.subplots(figsize=(10, 7))
    fig4.patch.set_facecolor('#0a0e1a')
    ax4.set_facecolor('#0f1629')
    cmap = sns.diverging_palette(10, 133, as_cmap=True)
    sns.heatmap(corr, annot=True, fmt='.2f', cmap=cmap, ax=ax4,
                linewidths=0.5, linecolor='#0a0e1a',
                annot_kws={'size': 8, 'color': '#e2e8f0'},
                cbar_kws={'shrink': 0.8})
    ax4.tick_params(colors='#94a3b8', labelsize=8)
    ax4.set_title('Heatmap Korelasi Fitur', color='#e2e8f0', fontsize=11, fontfamily='monospace', pad=12)
    plt.tight_layout()
    st.pyplot(fig4)
    st.markdown("""
    <div class='info-box'>
    🔍 <b>Insight:</b> Harga BTC (close) berkorelasi positif kuat dengan S&P500 dan Gold, menandakan
    BTC semakin berperilaku seperti aset risk-on. DXY (Dollar Index) berkorelasi negatif dengan BTC —
    saat Dollar menguat, BTC cenderung melemah. Volatilitas 7d dan 14d berkorelasi negatif dengan
    target_direction, artinya periode volatilitas tinggi cenderung diikuti penurunan harga.
    </div>
    """, unsafe_allow_html=True)

    # ── VIZ 4: Feature Importance
    st.markdown("#### 🏆 Feature Importance (Random Forest Tuned)")
    importances = model.feature_importances_
    fi_df = pd.DataFrame({'Fitur': FITUR_KOLOM, 'Importance': importances}).sort_values('Importance', ascending=True)

    fig5, ax5 = plt.subplots(figsize=(9, 5))
    fig5.patch.set_facecolor('#0a0e1a')
    ax5.set_facecolor('#0f1629')
    colors_bar = ['#f7931a' if f in TOP6 else '#334155' for f in fi_df['Fitur']]
    bars = ax5.barh(fi_df['Fitur'], fi_df['Importance'], color=colors_bar, edgecolor='#0a0e1a')
    ax5.tick_params(colors='#94a3b8', labelsize=8)
    ax5.spines[:].set_color('#1e3a5f')
    ax5.set_xlabel('Importance Score', color='#64748b', fontsize=9)
    ax5.set_title('Feature Importance — Top 6 Fitur (Oranye)', color='#e2e8f0', fontsize=10, fontfamily='monospace')
    orange_patch = mpatches.Patch(color='#f7931a', label='Top 6 Fitur (Input User)')
    gray_patch = mpatches.Patch(color='#334155', label='Fitur Random')
    ax5.legend(handles=[orange_patch, gray_patch], fontsize=8,
               facecolor='#0f1629', labelcolor='#e2e8f0')
    plt.tight_layout()
    st.pyplot(fig5)
    st.markdown("""
    <div class='info-box'>
    🔍 <b>Insight:</b> Fitur makroekonomi mendominasi prediksi — <b>Gold Close</b>, <b>S&P500</b>, dan
    <b>DXY</b> adalah tiga fitur terpenting. Ini mengkonfirmasi bahwa pergerakan Bitcoin semakin
    terintegrasi dengan dinamika pasar keuangan global. <b>BTC Vol 14d</b> dan <b>Close price</b>
    juga berperan signifikan sebagai indikator teknikal.
    </div>
    """, unsafe_allow_html=True)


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
