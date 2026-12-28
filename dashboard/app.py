from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.stats import binom, poisson, norm, t, chi2_contingency, linregress, ttest_1samp, ttest_ind

# ---------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="StatLab | Statistical Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }
    [data-testid="stSidebar"] * { color: #e5e7eb; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 9px 12px;
        border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #263244;
    }
    .brand {
        font-family: 'Manrope', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.6px;
        margin-bottom: 0;
    }
    .brand-sub { color: #9ca3af; font-size: 0.78rem; margin-top: 2px; }
    .eyebrow {
        color: #64748b; font-size: 0.72rem; font-weight: 700;
        letter-spacing: 1.5px; text-transform: uppercase;
    }
    .page-title {
        font-family: 'Manrope', sans-serif;
        font-size: 2rem; font-weight: 800; color: #111827;
        letter-spacing: -1px; margin: 0 0 4px 0;
    }
    .page-desc { color: #64748b; margin-bottom: 1.3rem; }
    .metric-card {
        background: #ffffff; border: 1px solid #e7ebf2;
        border-radius: 15px; padding: 17px 18px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.035);
        min-height: 112px;
    }
    .metric-label { color: #64748b; font-size: 0.78rem; font-weight: 600; }
    .metric-value {
        color: #111827; font-family: 'Manrope', sans-serif;
        font-size: 1.75rem; font-weight: 800; margin-top: 7px;
        letter-spacing: -0.7px;
    }
    .metric-note { color: #94a3b8; font-size: 0.72rem; margin-top: 2px; }
    .panel {
        background: #ffffff; border: 1px solid #e7ebf2;
        border-radius: 15px; padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.025);
    }
    .panel-title {
        color: #111827; font-family: 'Manrope', sans-serif;
        font-size: 1rem; font-weight: 800; margin-bottom: 3px;
    }
    .panel-sub { color: #94a3b8; font-size: 0.75rem; margin-bottom: 12px; }
    .insight {
        background: #eef5ff; border-left: 4px solid #3977e8;
        border-radius: 8px; padding: 13px 15px; color: #24436f;
        font-size: 0.88rem; margin: 8px 0 14px 0;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e7ebf2;
        padding: 14px 16px; border-radius: 13px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: white; border-radius: 8px 8px 0 0;
        padding: 8px 15px;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR.parent / "data" / "student-mat.csv"
if not DATA_PATH.exists():
    DATA_PATH = APP_DIR / "data" / "student-mat.csv"

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, sep=";")
    return data

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def page_header(section, title, description):
    st.markdown(f'<div class="eyebrow">{section}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-desc">{description}</div>', unsafe_allow_html=True)

def panel_title(title, subtitle=""):
    st.markdown(
        f'<div class="panel-title">{title}</div><div class="panel-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )

def finish_fig(fig):
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

if not DATA_PATH.exists():
    st.error(
        "Dataset not found. Place student-mat.csv inside the project's data/ folder. "
        f"Expected location: {DATA_PATH}"
    )
    st.stop()

df = load_data(str(DATA_PATH))
grades = df["G3"].astype(float)
n = len(grades)
mean_grade = float(grades.mean())
std_sample = float(grades.std(ddof=1))
pass_mask = grades >= 10
pass_count = int(pass_mask.sum())
pass_rate = pass_count / n
fail_count = n - pass_count

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">◈ StatLab</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">STATISTICAL ANALYSIS LABORATORY</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("WORKSPACE")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Descriptive Analytics",
            "Probability Distributions",
            "Sampling & CLT",
            "Correlation & Regression",
            "Hypothesis Testing",
            "Confidence Intervals",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("DATASET")
    st.markdown("**Student Performance**")
    st.caption(f"{n:,} observations · Mathematics")
    st.markdown("---")
    st.caption("PROJECT")
    st.caption("Applied statistics · Python")
    st.caption("UCI Student Performance dataset")

# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page == "Overview":
    page_header("WORKSPACE / OVERVIEW", "Statistical overview", "A consolidated view of student mathematics performance and the analyses in this laboratory.")

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("OBSERVATIONS", f"{n:,}", "Students in mathematics dataset")
    with c2: metric_card("AVERAGE FINAL GRADE", f"{mean_grade:.2f}", "G3 · scale from 0 to 20")
    with c3: metric_card("PASS RATE", f"{pass_rate:.1%}", f"{pass_count} students with G3 ≥ 10")
    with c4: metric_card("GRADE DISPERSION", f"{std_sample:.2f}", "Sample standard deviation")

    st.write("")
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_title("Final grade distribution", "How final mathematics grades are distributed across the cohort")
        fig, ax = plt.subplots(figsize=(8, 3.4))
        sns.histplot(x=grades, bins=20, kde=True, color="#3977e8", edgecolor="white", ax=ax)
        ax.axvline(mean_grade, color="#ef8354", linestyle="--", linewidth=2, label=f"Mean: {mean_grade:.2f}")
        ax.axvline(float(grades.median()), color="#16a085", linestyle=":", linewidth=2, label=f"Median: {grades.median():.0f}")
        ax.set_xlabel("Final grade (G3)")
        ax.set_ylabel("Number of students")
        ax.legend(frameon=False)
        sns.despine()
        finish_fig(fig)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_title("Pass / fail composition", "Pass threshold: final grade ≥ 10")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.pie(
            [pass_count, fail_count],
            labels=["Pass", "Fail"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#3977e8", "#e5eaf2"],
            textprops={"color": "#334155", "fontsize": 10},
            wedgeprops={"width": 0.38, "edgecolor": "white"},
        )
        ax.text(0, 0, f"{pass_rate:.0%}\npass", ha="center", va="center", fontsize=16, fontweight="bold", color="#111827")
        finish_fig(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    panel_title("Analysis modules", "Navigate through the project milestones")
    modules = [
        ("01", "Descriptive analytics", "Central tendency, dispersion and shape"),
        ("02", "Probability distributions", "Normal, binomial and Poisson models"),
        ("03", "Sampling & CLT", "Sampling distributions and probability bounds"),
        ("04", "Correlation & regression", "Relationships, fitted model and residuals"),
        ("05", "Hypothesis testing", "Z-test, t-tests and chi-square test"),
        ("06", "Confidence intervals", "Mean and proportion estimation"),
    ]
    cols = st.columns(3)
    for i, (num, name, desc) in enumerate(modules):
        with cols[i % 3]:
            st.markdown(f"**{num} · {name}**")
            st.caption(desc)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Descriptive analytics
# ---------------------------------------------------------------------
elif page == "Descriptive Analytics":
    page_header("MODULE 01", "Descriptive analytics", "Summarize the center, spread and shape of the final-grade distribution.")
    selected_col = st.selectbox("Choose a numeric variable", df.select_dtypes(include=np.number).columns.tolist(), index=df.select_dtypes(include=np.number).columns.tolist().index("G3"))
    x = df[selected_col].dropna().astype(float)
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("MEAN", f"{x.mean():.2f}", "Arithmetic average")
    with c2: metric_card("MEDIAN", f"{x.median():.2f}", "50th percentile")
    with c3: metric_card("STD. DEVIATION", f"{x.std(ddof=1):.2f}", "Sample standard deviation")
    with c4: metric_card("VARIANCE", f"{x.var(ddof=1):.2f}", "Sample variance")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_title("Distribution", f"Histogram and KDE · {selected_col}")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.histplot(x=grades, kde=True, color="#3977e8", edgecolor="white", ax=ax)
        ax.axvline(x.mean(), color="#ef8354", linestyle="--", label="Mean")
        ax.axvline(x.median(), color="#16a085", linestyle=":", label="Median")
        ax.legend(frameon=False)
        sns.despine()
        finish_fig(fig)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_title("Box plot", "Median, quartiles and potential outliers")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.boxplot(x=x, color="#a9c7ff", ax=ax)
        ax.set_xlabel(selected_col)
        sns.despine()
        finish_fig(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    stats_table = pd.DataFrame({
        "Statistic": ["Count", "Minimum", "Q1", "Median", "Q3", "Maximum", "Range", "Skewness", "Excess kurtosis"],
        "Value": [x.count(), x.min(), x.quantile(.25), x.median(), x.quantile(.75), x.max(), x.max()-x.min(), x.skew(), x.kurt()],
    })
    st.markdown("#### Descriptive summary")
    st.dataframe(stats_table.round(4), hide_index=True, use_container_width=True)
    skew = x.skew()
    shape = "approximately symmetric" if abs(skew) < 0.5 else ("negatively skewed" if skew < 0 else "positively skewed")
    st.markdown(f'<div class="insight">Interpretation: <b>{selected_col}</b> is {shape} (skewness = {skew:.3f}). The mean is {x.mean():.2f} and the median is {x.median():.2f}.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Probability distributions
# ---------------------------------------------------------------------
elif page == "Probability Distributions":
    page_header("MODULE 02", "Probability distributions", "Explore normal, binomial and Poisson models using the student dataset.")
    tab1, tab2, tab3 = st.tabs(["Normal model", "Binomial model", "Poisson model"])

    with tab1:
        mu = float(grades.mean())
        sigma = float(grades.std(ddof=0))
        st.markdown("#### Normal approximation for final grades")
        a, b = st.columns(2)
        with a:
            st.metric("Mean (μ)", f"{mu:.3f}")
            st.metric("Standard deviation (σ)", f"{sigma:.3f}")
        with b:
            z_value = st.number_input("Grade threshold", min_value=0.0, max_value=20.0, value=10.0, step=0.5)
            probability = 1 - norm.cdf(z_value, loc=mu, scale=sigma)
            st.metric(f"Modelled P(G3 > {z_value:g})", f"{probability:.3f}")
        fig, ax = plt.subplots(figsize=(9, 3.5))
        sns.histplot(x=grades, bins=20, stat="density", color="#a9c7ff", edgecolor="white", ax=ax, label="Observed")
        grid = np.linspace(0, 20, 300)
        ax.plot(grid, norm.pdf(grid, mu, sigma), color="#e76f51", linewidth=2.3, label="Fitted normal density")
        ax.legend(frameon=False)
        ax.set_xlabel("Final grade")
        sns.despine()
        finish_fig(fig)
        st.caption("The normal curve is a model approximation; fitting it does not prove that grades are normally distributed.")

    with tab2:
        st.markdown("#### Binomial pass-count model")
        p = pass_rate
        n_trials = st.slider("Number of students (n)", 1, 30, 10)
        k = st.slider("Number of passes (k)", 0, n_trials, min(6, n_trials))
        probability = binom.pmf(k, n_trials, p)
        st.metric(f"P(X = {k})", f"{probability:.4f}")
        st.caption(f"Pass probability estimated from data: p = {p:.4f}")
        xs = np.arange(0, n_trials + 1)
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.bar(xs, binom.pmf(xs, n_trials, p), color="#3977e8", width=.72)
        ax.set_xlabel("Number of passes")
        ax.set_ylabel("Probability")
        ax.set_xticks(xs)
        sns.despine()
        finish_fig(fig)
        st.write(f"Theoretical mean = **{n_trials*p:.3f}** · Theoretical variance = **{n_trials*p*(1-p):.3f}**")

    with tab3:
        st.markdown("#### Poisson model for absences")
        lam = float(df["absences"].mean())
        k_abs = st.slider("Absence count (k)", 0, int(max(20, df["absences"].max())), 5)
        prob_abs = poisson.pmf(k_abs, lam)
        st.metric(f"Modelled P(X = {k_abs})", f"{prob_abs:.4f}")
        st.write(f"Estimated λ (mean absences): **{lam:.3f}**")
        st.write(f"Observed absence variance: **{df['absences'].var():.3f}**")
        st.write(f"Variance-to-mean ratio: **{df['absences'].var()/lam:.2f}**")
        fig, ax = plt.subplots(figsize=(9, 3.5))
        xx = np.arange(0, int(df["absences"].max()) + 1)
        ax.bar(xx, poisson.pmf(xx, lam), color="#3977e8", width=.72, label="Poisson model")
        ax.set_xlabel("Absences")
        ax.set_ylabel("Probability")
        sns.despine()
        finish_fig(fig)
        if df["absences"].var() > lam:
            st.markdown('<div class="insight">The observed variance exceeds the mean, suggesting overdispersion relative to a basic Poisson model. Interpret the Poisson probabilities cautiously.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Sampling & CLT
# ---------------------------------------------------------------------
elif page == "Sampling & CLT":
    page_header("MODULE 03", "Sampling & central limit theorem", "Compare repeated sample means with the theoretical sampling distribution.")
    sample_size = st.slider("Sample size", 5, 100, 30, step=5)
    repetitions = st.slider("Number of simulated samples", 1000, 20000, 10000, step=1000)
    rng_seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42)
    rng = np.random.default_rng(int(rng_seed))
    arr = grades.to_numpy()
    simulated_means = np.array([rng.choice(arr, size=sample_size, replace=True).mean() for _ in range(repetitions)])
    pop_mean = float(grades.mean())
    pop_std = float(grades.std(ddof=0))
    theoretical_se = pop_std / np.sqrt(sample_size)
    empirical_se = float(simulated_means.std(ddof=1))

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("MEAN OF SAMPLE MEANS", f"{simulated_means.mean():.3f}", f"Population mean: {pop_mean:.3f}")
    with c2: metric_card("THEORETICAL SE", f"{theoretical_se:.3f}", "Population SD / √n")
    with c3: metric_card("EMPIRICAL SE", f"{empirical_se:.3f}", "SD of simulated means")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(simulated_means, bins=35, stat="density", color="#a9c7ff", edgecolor="white", ax=ax, label="Simulated sample means")
    xx = np.linspace(simulated_means.min(), simulated_means.max(), 300)
    ax.plot(xx, norm.pdf(xx, pop_mean, theoretical_se), color="#e76f51", linewidth=2.2, label="Theoretical normal curve")
    ax.axvline(pop_mean, color="#16a085", linestyle="--", label="Population mean")
    ax.legend(frameon=False)
    ax.set_xlabel("Sample mean")
    sns.despine()
    finish_fig(fig)
    st.markdown('<div class="insight">As sample size increases, the sampling distribution of the sample mean generally becomes more concentrated around the population mean. The CLT concerns the distribution of sample means, not the shape of the raw data.</div>', unsafe_allow_html=True)

    st.markdown("#### Markov and Chebyshev bounds")
    threshold = st.slider("Threshold a for Markov bound", 1.0, 20.0, 15.0, step=.5)
    k_sigma = st.slider("Distance k for Chebyshev bound", 1.0, 4.0, 2.0, step=.5)
    markov_bound = min(1.0, pop_mean / threshold) if threshold > 0 else 1.0
    actual_markov = float((grades >= threshold).mean())
    cheb_bound = min(1.0, 1 / k_sigma**2)
    actual_cheb = float((np.abs(grades - pop_mean) >= k_sigma * pop_std).mean())
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Markov upper bound", f"{markov_bound:.3f}")
        st.caption(f"Observed P(X ≥ {threshold:g}) = {actual_markov:.3f}")
    with m2:
        st.metric("Chebyshev upper bound", f"{cheb_bound:.3f}")
        st.caption(f"Observed P(|X − μ| ≥ {k_sigma:g}σ) = {actual_cheb:.3f}")

# ---------------------------------------------------------------------
# Correlation & regression
# ---------------------------------------------------------------------
elif page == "Correlation & Regression":
    page_header("MODULE 04", "Correlation & regression", "Measure association between variables and inspect a simple linear regression model.")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    default_x = numeric_cols.index("G1") if "G1" in numeric_cols else 0
    x_col = st.selectbox("Predictor (X)", numeric_cols, index=default_x)
    y_col = st.selectbox("Outcome (Y)", numeric_cols, index=numeric_cols.index("G3") if "G3" in numeric_cols else 0)
    x = df[x_col].astype(float)
    y = df[y_col].astype(float)
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    regression = linregress(x, y)
    pred = regression.intercept + regression.slope * x
    residuals = y - pred

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("PEARSON r", f"{pearson_r:.3f}", f"p = {pearson_p:.3g}")
    with c2: metric_card("SPEARMAN ρ", f"{spearman_r:.3f}", f"p = {spearman_p:.3g}")
    with c3: metric_card("R-SQUARED", f"{regression.rvalue**2:.3f}", "Explained variation")
    with c4: metric_card("RMSE", f"{np.sqrt(np.mean(residuals**2)):.3f}", "In-sample prediction error")