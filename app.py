import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="QNN Customer Segmentation",
    page_icon="🔬",
    layout="wide"
)

# ── CUSTOM CSS (WHITE THEME) ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Cormorant+Garamond:ital,wght@1,400;1,500&family=DM+Mono:ital,wght@0,400;1,300&display=swap');

/* ── BASE ── */
html, body, [class*="css"], .stApp {
    background-color: #f7f5f2 !important;
    color: #1a1a2e !important;
}
.stApp { background-color: #f7f5f2 !important; }
section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid #e0d8d0 !important;
}
section[data-testid="stSidebar"] * { color: #1a1a2e !important; }

/* ── TOP HEADER BAR ── */
header[data-testid="stHeader"] {
    background-color: #ffffff !important;
    border-bottom: 2px solid #e0d8d0 !important;
}
header[data-testid="stHeader"]::before {
    content: '⬡  QNN  ·  Customer Segmentation';
    font-family: 'Syne', sans-serif;
    font-size: 14px;
    font-weight: 800;
    color: #4a7fc1;
    letter-spacing: 0.5px;
    position: absolute;
    left: 24px;
    top: 50%;
    transform: translateY(-50%);
}
header[data-testid="stHeader"] button svg { fill: #1a1a2e !important; }
header[data-testid="stHeader"] button { color: #1a1a2e !important; }

/* ── HERO ── */
.hero {
    background: linear-gradient(135deg, #ffffff 0%, #f0ebe4 100%);
    border: 1px solid #e0d8d0;
    border-radius: 14px;
    padding: 48px 44px;
    margin-bottom: 36px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 20px rgba(0,0,0,0.04);
}
.hero::after {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(91,130,180,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 11px; font-style: italic;
    color: #8a7a6a; letter-spacing: 2.5px; margin-bottom: 12px;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 42px; font-weight: 800;
    color: #1a1a2e; letter-spacing: -1.5px; line-height: 1.05; margin-bottom: 12px;
}
.hero-title span { color: #4a7fc1; }
.hero-desc {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic; font-size: 19px;
    color: #6a5a4a; line-height: 1.75; max-width: 580px;
}

/* ── TAGS ── */
.tag {
    display: inline-block; padding: 4px 14px; border-radius: 3px;
    font-family: 'DM Mono', monospace; font-size: 10px; letter-spacing: 1px;
    margin-right: 7px; margin-top: 14px;
}
.tag-b { color: #4a7fc1; border: 1px solid rgba(74,127,193,0.3); background: rgba(74,127,193,0.07); }
.tag-g { color: #3a8a5a; border: 1px solid rgba(58,138,90,0.3); background: rgba(58,138,90,0.07); }
.tag-y { color: #a07030; border: 1px solid rgba(160,112,48,0.3); background: rgba(160,112,48,0.07); }
.tag-r { color: #b04040; border: 1px solid rgba(176,64,64,0.3); background: rgba(176,64,64,0.07); }

/* ── METRICS ── */
.metric-row { display: flex; gap: 14px; margin: 28px 0; flex-wrap: wrap; }
.metric-card {
    background: #ffffff; border: 1px solid #e8e0d8;
    border-radius: 10px; padding: 20px 24px;
    flex: 1; min-width: 120px; text-align: center;
    box-shadow: 0 1px 8px rgba(0,0,0,0.04);
}
.metric-val {
    font-family: 'Syne', sans-serif; font-size: 30px; font-weight: 800;
    color: #4a7fc1; display: block; margin-bottom: 4px; letter-spacing: -0.5px;
}
.metric-label {
    font-family: 'DM Mono', monospace; font-size: 10px;
    font-style: italic; color: #9a8a7a; letter-spacing: 1.5px;
}

/* ── SECTION HEADS ── */
.sec-head {
    font-family: 'Syne', sans-serif; font-size: 22px; font-weight: 800;
    color: #1a1a2e; letter-spacing: -0.5px; margin-bottom: 4px;
}
.sec-sub {
    font-family: 'DM Mono', monospace; font-size: 11px;
    font-style: italic; color: #9a8a7a; margin-bottom: 24px; letter-spacing: 1px;
}

/* ── CHART CARDS ── */
.chart-card {
    background: #ffffff; border: 1px solid #e8e0d8;
    border-radius: 12px; padding: 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    margin-bottom: 20px;
}
.chart-title {
    font-family: 'Syne', sans-serif; font-size: 14px; font-weight: 700;
    color: #1a1a2e; margin-bottom: 4px; letter-spacing: -0.2px;
}
.chart-sub {
    font-family: 'DM Mono', monospace; font-size: 10px;
    font-style: italic; color: #9a8a7a; margin-bottom: 14px; letter-spacing: 1px;
}

/* ── DIVIDER ── */
.divider { border: none; border-top: 1px solid #e8e0d8; margin: 32px 0; }

/* ── BUTTON ── */
.stButton > button {
    background: #4a7fc1 !important;
    color: #ffffff !important;
    border: 2px solid #4a7fc1 !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    font-size: 14px !important;
    letter-spacing: 0.8px !important;
    padding: 14px 24px !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(74,127,193,0.35) !important;
}
.stButton > button:hover {
    background: #ffffff !important;
    color: #4a7fc1 !important;
    border-color: #4a7fc1 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(74,127,193,0.4) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
    box-shadow: 0 2px 8px rgba(74,127,193,0.3) !important;
}

/* ── DOWNLOAD BUTTON ── */
.stDownloadButton > button {
    background: #ffffff !important;
    color: #4a7fc1 !important;
    border: 2px solid #4a7fc1 !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    font-size: 14px !important;
    letter-spacing: 0.8px !important;
    padding: 14px 24px !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 12px rgba(74,127,193,0.15) !important;
}
.stDownloadButton > button:hover {
    background: #4a7fc1 !important;
    color: #ffffff !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(74,127,193,0.4) !important;
}

/* ── SIDEBAR LABELS ── */
.stSlider label, .stNumberInput label {
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important; color: #6a5a4a !important;
}

/* ── NUMBER INPUT TEXT ── */
.stNumberInput input {
    font-family: 'DM Mono', monospace !important;
    font-size: 15px !important;
    color: #4a7fc1 !important;
    background: #f0f4fa !important;
    border: 1px solid #c8d8f0 !important;
    border-radius: 6px !important;
}
.stNumberInput input:focus {
    border-color: #4a7fc1 !important;
    box-shadow: 0 0 0 2px rgba(74,127,193,0.15) !important;
}

/* ── DATAFRAME ── */
.stDataFrame { border-radius: 8px; overflow: hidden; border: 1px solid #e8e0d8; }

/* ── FOOTER ── */
.footer {
    text-align: center; font-family: 'DM Mono', monospace;
    font-size: 11px; font-style: italic; color: #b0a090; padding: 20px 0;
}
.footer span { color: #4a7fc1; }
</style>
""", unsafe_allow_html=True)


# ── HERO ──
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">// meghana · computer science engineering · quantum-inspired ml</div>
  <div class="hero-title">QNN Customer<br/><span>Segmentation</span></div>
  <div class="hero-desc">
    Quantum-inspired neural network clustering using a custom KMeans algorithm
    with sin/cos feature encoding — no sklearn, built from scratch.
  </div>
  <div>
    <span class="tag tag-b">quantum encoding</span>
    <span class="tag tag-g">custom kmeans</span>
    <span class="tag tag-y">customer segmentation</span>
    <span class="tag tag-r">no sklearn</span>
    <span class="tag tag-b">numpy only</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── SIDEBAR ──
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    n_samples  = st.slider("Number of Customers", 100, 2000, 1000, 100)
    n_clusters = st.slider("Number of Clusters", 2, 6, 3)
    n_iters    = st.slider("KMeans Iterations", 10, 300, 100)
    rand_seed  = st.number_input("Random Seed", value=42)
    st.markdown("---")
    run_btn = st.button("▶  Run Segmentation")
    st.markdown("---")
    st.markdown("""
    <div style='font-family:DM Mono,monospace;font-size:10px;font-style:italic;
    color:#9a8a7a;line-height:1.9'>
    // quantum encoding<br/>
    sin + cos transformation<br/>
    simulates qubit superposition<br/>
    on normalised features.<br/><br/>
    // custom kmeans<br/>
    fully built from scratch<br/>
    using numpy — no sklearn.
    </div>""", unsafe_allow_html=True)


# ── MODEL ──
@st.cache_data
def run_model(n_samples, n_clusters, n_iters, seed):
    np.random.seed(seed)
    data = pd.DataFrame({
        'id': range(1, n_samples + 1),
        'age': np.random.randint(18, 71, n_samples),
        'income': np.random.randint(30000, 150001, n_samples),
        'spending_score': np.random.randint(1, 101, n_samples),
        'purchase_frequency': np.random.randint(1, 51, n_samples)
    })
    features = ['age', 'income', 'spending_score', 'purchase_frequency']
    X = data[features].values
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    encoded = np.hstack([np.sin(X_scaled), np.cos(X_scaled)])

    np.random.seed(seed)
    centroids = encoded[np.random.choice(len(encoded), n_clusters, replace=False)]
    for _ in range(n_iters):
        distances = np.linalg.norm(encoded[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        new_c = np.array([encoded[labels == i].mean(axis=0) for i in range(n_clusters)])
        if np.allclose(centroids, new_c): break
        centroids = new_c

    data['Cluster'] = labels
    return data, features

PALETTE = "Blues_d"

def make_fig():
    fig, ax = plt.subplots(figsize=(6.5, 4))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#fafaf8')
    for spine in ax.spines.values():
        spine.set_edgecolor('#e8e0d8')
    ax.tick_params(colors='#9a8a7a', labelsize=9)
    return fig, ax


# ── MAIN FLOW ──
if run_btn:
    # Run model
    with st.spinner("Running quantum-inspired clustering..."):
        data, features = run_model(n_samples, n_clusters, n_iters, int(rand_seed))
        st.session_state['data'] = data
        st.session_state['features'] = features
    st.success("✓ Segmentation complete!")

# Show everything if data exists
if 'data' in st.session_state:
    data    = st.session_state['data']
    features = st.session_state['features']

    # ── METRICS ──
    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-card"><span class="metric-val">{n_samples}</span><span class="metric-label">customers</span></div>
      <div class="metric-card"><span class="metric-val">{n_clusters}</span><span class="metric-label">clusters</span></div>
      <div class="metric-card"><span class="metric-val">{int(data['income'].mean()):,}</span><span class="metric-label">avg income</span></div>
      <div class="metric-card"><span class="metric-val">{data['spending_score'].mean():.1f}</span><span class="metric-label">avg spending</span></div>
      <div class="metric-card"><span class="metric-val">{int(data['age'].mean())}</span><span class="metric-label">avg age</span></div>
      <div class="metric-card"><span class="metric-val">{data['Cluster'].nunique()}</span><span class="metric-label">segments</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="divider"/>', unsafe_allow_html=True)

    # ── VISUALISATIONS ──
    st.markdown('<div class="sec-head">Visualisations</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">// cluster distributions across feature dimensions — appearing one by one</div>', unsafe_allow_html=True)

    viridis = sns.color_palette("viridis", n_clusters)

    # placeholders for each chart
    ph1a, ph1b = st.columns(2)
    ph2a, ph2b = st.columns(2)
    ph3       = st.container()
    ph4       = st.container()

    # Chart 1 — Income vs Spending
    with ph1a:
        with st.container():
            st.markdown('<div class="chart-card"><div class="chart-title">Income vs Spending Score</div><div class="chart-sub">// cluster spread across economic dimensions</div>', unsafe_allow_html=True)
            p1 = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
    time.sleep(0.3)
    fig, ax = make_fig()
    sns.scatterplot(data=data, x='income', y='spending_score',
                    hue='Cluster', palette='viridis', size='age',
                    sizes=(20, 160), ax=ax, legend='brief')
    ax.set_xlabel('Income', color='#9a8a7a', fontsize=9)
    ax.set_ylabel('Spending Score', color='#9a8a7a', fontsize=9)
    ax.set_title('', fontsize=1)
    leg = ax.get_legend()
    if leg:
        leg.get_frame().set_facecolor('#ffffff')
        leg.get_frame().set_edgecolor('#e8e0d8')
        for t in leg.get_texts(): t.set_color('#6a5a4a')
    p1.pyplot(fig); plt.close()

    # Chart 2 — Age vs Purchase
    with ph1b:
        with st.container():
            st.markdown('<div class="chart-card"><div class="chart-title">Age vs Purchase Frequency</div><div class="chart-sub">// behavioural segmentation by age group</div>', unsafe_allow_html=True)
            p2 = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
    time.sleep(0.4)
    fig, ax = make_fig()
    sns.scatterplot(data=data, x='age', y='purchase_frequency',
                    hue='Cluster', palette='viridis', size='spending_score',
                    sizes=(20, 160), ax=ax, legend='brief')
    ax.set_xlabel('Age', color='#9a8a7a', fontsize=9)
    ax.set_ylabel('Purchase Frequency', color='#9a8a7a', fontsize=9)
    leg = ax.get_legend()
    if leg:
        leg.get_frame().set_facecolor('#ffffff')
        leg.get_frame().set_edgecolor('#e8e0d8')
        for t in leg.get_texts(): t.set_color('#6a5a4a')
    p2.pyplot(fig); plt.close()

    # Chart 3 — Bar
    with ph2a:
        with st.container():
            st.markdown('<div class="chart-card"><div class="chart-title">Avg Spending Score per Cluster</div><div class="chart-sub">// comparative cluster value analysis</div>', unsafe_allow_html=True)
            p3 = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
    time.sleep(0.4)
    fig, ax = make_fig()
    cluster_avg = data.groupby('Cluster')['spending_score'].mean().reset_index()
    sns.barplot(data=cluster_avg, x='Cluster', y='spending_score', palette='viridis', ax=ax)
    ax.set_xlabel('Cluster', color='#9a8a7a', fontsize=9)
    ax.set_ylabel('Avg Spending Score', color='#9a8a7a', fontsize=9)
    p3.pyplot(fig); plt.close()

    # Chart 4 — Histogram
    with ph2b:
        with st.container():
            st.markdown('<div class="chart-card"><div class="chart-title">Spending Score Distribution</div><div class="chart-sub">// stacked frequency distribution by cluster</div>', unsafe_allow_html=True)
            p4 = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
    time.sleep(0.4)
    fig, ax = make_fig()
    sns.histplot(data=data, x='spending_score', hue='Cluster',
                 multiple='stack', palette='viridis', bins=30, ax=ax)
    ax.set_xlabel('Spending Score', color='#9a8a7a', fontsize=9)
    ax.set_ylabel('Count', color='#9a8a7a', fontsize=9)
    leg = ax.get_legend()
    if leg:
        leg.get_frame().set_facecolor('#ffffff')
        leg.get_frame().set_edgecolor('#e8e0d8')
        for t in leg.get_texts(): t.set_color('#6a5a4a')
    p4.pyplot(fig); plt.close()

    # Chart 5 — 3D
    time.sleep(0.4)
    st.markdown('<hr class="divider"/>', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">3D Cluster View</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">// age · income · spending score in three dimensions</div>', unsafe_allow_html=True)
    with st.container():
        st.markdown('<div class="chart-card"><div class="chart-title">3D Customer Segmentation</div><div class="chart-sub">// full dimensional view of cluster separation</div>', unsafe_allow_html=True)
        p5 = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    fig3d = plt.figure(figsize=(10, 6))
    fig3d.patch.set_facecolor('#ffffff')
    ax3d = fig3d.add_subplot(111, projection='3d')
    ax3d.set_facecolor('#fafaf8')
    sc = ax3d.scatter(data['age'], data['income'], data['spending_score'],
                      c=data['Cluster'], cmap='viridis',
                      s=data['purchase_frequency'] * 2, alpha=0.65)
    ax3d.set_xlabel('Age', color='#9a8a7a', fontsize=9)
    ax3d.set_ylabel('Income', color='#9a8a7a', fontsize=9)
    ax3d.set_zlabel('Spending Score', color='#9a8a7a', fontsize=9)
    ax3d.tick_params(colors='#9a8a7a', labelsize=7)
    ax3d.set_title("3D Customer Segmentation", color='#1a1a2e', fontsize=13, pad=14)
    cb = plt.colorbar(sc, ax=ax3d, shrink=0.4)
    cb.ax.tick_params(labelcolor='#9a8a7a')
    p5.pyplot(fig3d); plt.close()

    # ── STATS TABLE ──
    time.sleep(0.3)
    st.markdown('<hr class="divider"/>', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">Cluster Statistics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">// mean feature values per segment</div>', unsafe_allow_html=True)
    stats = data.groupby('Cluster')[features].mean().round(2)
    st.dataframe(stats.style.background_gradient(cmap='Blues', axis=0), use_container_width=True)

    # ── RAW DATA ──
    st.markdown('<hr class="divider"/>', unsafe_allow_html=True)
    with st.expander("📋 View Raw Dataset"):
        st.dataframe(data, use_container_width=True)

    # ── DOWNLOAD ──
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇  Download Segmented CSV",
        data=csv,
        file_name='segmented_customers.csv',
        mime='text/csv',
        use_container_width=True
    )

else:
    # Empty state before running
    st.markdown("""
    <div style='text-align:center;padding:60px 24px;background:#ffffff;
    border:1px solid #e8e0d8;border-radius:14px;margin-top:8px'>
      <div style='font-size:40px;margin-bottom:16px'>🔬</div>
      <div style='font-family:Syne,sans-serif;font-size:20px;font-weight:800;
      color:#1a1a2e;margin-bottom:8px'>Ready to Segment</div>
      <div style='font-family:DM Mono,monospace;font-style:italic;font-size:12px;
      color:#9a8a7a'>Configure parameters in the sidebar and click<br/>
      <strong>▶ Run Segmentation</strong> to begin</div>
    </div>
    """, unsafe_allow_html=True)

# ── FOOTER ──
st.markdown('<hr class="divider"/>', unsafe_allow_html=True)
st.markdown("""
<div class="footer">
  Built by <span>Meghana</span> · QNN Customer Segmentation ·
  Python · Streamlit · NumPy · Seaborn
</div>
""", unsafe_allow_html=True)