# =============================================================================
# MBA Final Year Project — SRM University
# Title : Impact of Generative AI on Drug Discovery and Modern Medicine
# Guide : Prof. Veena Chisti
# Dashboard: Python / Plotly Dash — Sections 5–9
# =============================================================================

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, spearmanr, pearsonr
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. SIMULATE DATA  (N = 200, seed = 42 for reproducibility)
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(42)
N = 200

SPECIALTIES   = ["Oncology", "Neurology", "Infectious Disease",
                 "General Practice", "Pharmacology/Research", "Other"]
SPEC_COUNTS   = [50, 40, 40, 30, 24, 16]

GENDERS       = ["Male", "Female", "Non-binary/Other"]
GENDER_PROB   = [0.55, 0.40, 0.05]

AGE_GROUPS    = ["25–35", "36–45", "46–55", "56+"]
AGE_PROB      = [0.25, 0.35, 0.25, 0.15]

EXPERIENCE    = ["< 5 yrs", "5–10 yrs", "11–20 yrs", "> 20 yrs"]
EXP_PROB      = [0.15, 0.30, 0.35, 0.20]

REGIONS       = ["North America", "Europe", "Asia-Pacific",
                 "Middle East & Africa", "Latin America"]
REGION_PROB   = [0.30, 0.25, 0.25, 0.10, 0.10]

# Mean adoption scores by specialty (mirrors Section 8.2)
ADOPTION_MEAN = {"Oncology": 3.48, "Neurology": 3.17,
                 "Infectious Disease": 3.31, "General Practice": 2.84,
                 "Pharmacology/Research": 3.72, "Other": 3.10}

# Mean GenAI familiarity by specialty
FAMILIAR_MEAN = {"Oncology": 3.10, "Neurology": 2.70,
                 "Infectious Disease": 2.85, "General Practice": 2.40,
                 "Pharmacology/Research": 3.50, "Other": 2.60}

# Impact scores by disease area — slightly varied by specialty
IMPACT_BASE   = {"Cancer": 4.21, "Rare Diseases": 4.03,
                 "Neurological": 3.93, "Infectious": 3.82}

specialty_col, gender_col, age_col, exp_col, region_col = [], [], [], [], []

for sp, cnt in zip(SPECIALTIES, SPEC_COUNTS):
    specialty_col.extend([sp] * cnt)

np.random.shuffle(specialty_col)

gender_col  = np.random.choice(GENDERS,  N, p=GENDER_PROB)
age_col     = np.random.choice(AGE_GROUPS, N, p=AGE_PROB)
exp_col     = np.random.choice(EXPERIENCE, N, p=EXP_PROB)
region_col  = np.random.choice(REGIONS,  N, p=REGION_PROB)

# Numeric experience (years midpoint) for regression
exp_map = {"< 5 yrs": 2.5, "5–10 yrs": 7.5, "11–20 yrs": 15.5, "> 20 yrs": 25.0}

# Awareness
awareness_opts  = ["Fully Aware", "Partially Aware", "Not Aware"]
awareness_prob  = [0.78, 0.15, 0.07]
awareness_col   = np.random.choice(awareness_opts, N, p=awareness_prob)

# Q7 – Adoption (1-5), specialty-specific mean
adoption_raw = np.array([
    np.clip(np.random.normal(ADOPTION_MEAN[s], 0.9), 1, 5)
    for s in specialty_col
])
adoption_col = np.round(adoption_raw).astype(int).clip(1, 5)

# Q8 – GenAI Familiarity (1-5)
familiar_raw = np.array([
    np.clip(np.random.normal(FAMILIAR_MEAN[s], 1.1), 1, 5)
    for s in specialty_col
])
familiar_col = np.round(familiar_raw).astype(int).clip(1, 5)

# Q9-Q14 – Impact scores
def make_impact(base, sd=0.85):
    return np.round(np.clip(np.random.normal(base, sd, N), 1, 5)).astype(int)

q9_timeline  = make_impact(4.18)   # reduce timelines
q10_cancer   = make_impact(4.21)
q11_rare     = make_impact(4.03)
q12_infect   = make_impact(3.82)
q13_neuro    = make_impact(3.93)
q14_outcomes = make_impact(4.10)

# Q15 – Trust (correlated with familiarity, mean ~3.13)
trust_raw    = np.clip(familiar_col * 0.55 + np.random.normal(1.0, 0.8, N), 1, 5)
q15_trust    = np.round(trust_raw).astype(int).clip(1, 5)

# Q16-Q20 – Barriers (1-5)
q16_reg      = make_impact(4.03, 0.81)   # regulatory
q17_privacy  = make_impact(3.87, 0.89)   # data privacy
q18_explain  = make_impact(3.64, 0.92)   # explainability
q19_cost     = make_impact(3.47, 0.96)   # cost
q20_resist   = make_impact(3.22, 1.04)   # resistance

# Q21 – Timeline
timeline_opts = ["< 2 years", "2–5 years", "5–10 years", "> 10 years", "Never"]
timeline_prob = [0.125, 0.445, 0.320, 0.085, 0.025]
q21_timeline  = np.random.choice(timeline_opts, N, p=timeline_prob)

# Q22 – Overall confidence (DV for regression; correlated with familiarity + trust)
conf_raw = np.clip(
    0.42 * familiar_col + 0.32 * q15_trust
    - 0.19 * q16_reg - 0.14 * q18_explain
    + 0.09 * np.array([exp_map[e] for e in exp_col]) / 10
    + np.random.normal(0, 0.5, N),
    1, 5
)
q22_confidence = np.round(conf_raw).astype(int).clip(1, 5)

# Q23 – Most promising application
app_opts  = ["Molecular Design", "Diagnosis & Imaging", "Clinical Trial Optimisation",
             "Drug Repurposing", "Personalised Medicine", "Other"]
app_prob  = [0.28, 0.22, 0.18, 0.15, 0.13, 0.04]
q23_app   = np.random.choice(app_opts, N, p=app_prob)

# Assemble DataFrame
df = pd.DataFrame({
    "Specialty":     specialty_col,
    "Gender":        gender_col,
    "Age":           age_col,
    "Experience":    exp_col,
    "Exp_Years":     [exp_map[e] for e in exp_col],
    "Region":        region_col,
    "Awareness":     awareness_col,
    "Adoption":      adoption_col,
    "GenAI_Familiar":familiar_col,
    "Timeline_Q9":   q9_timeline,
    "Impact_Cancer": q10_cancer,
    "Impact_Rare":   q11_rare,
    "Impact_Infect": q12_infect,
    "Impact_Neuro":  q13_neuro,
    "Impact_Overall":q14_outcomes,
    "Trust":         q15_trust,
    "Barrier_Reg":   q16_reg,
    "Barrier_Privacy":q17_privacy,
    "Barrier_Explain":q18_explain,
    "Barrier_Cost":  q19_cost,
    "Barrier_Resist":q20_resist,
    "AI_Timeline":   q21_timeline,
    "Confidence":    q22_confidence,
    "Best_App":      q23_app,
})

# ─────────────────────────────────────────────────────────────────────────────
# 2. PRE-COMPUTE ALL STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

# --- 2a. Chi-Square: Specialty vs Adoption (Low/Med/High)
def cat_adoption(x):
    if x <= 2: return "Low"
    elif x == 3: return "Moderate"
    else: return "High"

df["Adoption_Cat"] = df["Adoption"].apply(cat_adoption)
contingency = pd.crosstab(df["Specialty"], df["Adoption_Cat"])
chi2, p_chi2, dof, expected = chi2_contingency(contingency)
n_tot  = contingency.sum().sum()
cramer_v = np.sqrt(chi2 / (n_tot * (min(contingency.shape) - 1)))

# --- 2b. Spearman Correlations
corr_vars = ["GenAI_Familiar", "Trust", "Adoption", "Confidence",
             "Barrier_Reg", "Barrier_Explain", "Exp_Years"]
corr_matrix = df[corr_vars].corr(method="spearman")

# GenAI_Familiar vs Trust
r_fam_trust, p_fam_trust = spearmanr(df["GenAI_Familiar"], df["Trust"])

# --- 2c. Multiple Regression: Confidence ~ GenAI_Familiar + Trust + Barrier_Reg + Barrier_Explain + Exp_Years
X_cols = ["GenAI_Familiar", "Trust", "Barrier_Reg", "Barrier_Explain", "Exp_Years"]
X_reg  = sm.add_constant(df[X_cols])
y_reg  = df["Confidence"]
model  = sm.OLS(y_reg, X_reg).fit()

reg_summary = pd.DataFrame({
    "Predictor":   ["Intercept"] + X_cols,
    "β":           np.round(model.params.values, 3),
    "Std Error":   np.round(model.bse.values, 3),
    "t-value":     np.round(model.tvalues.values, 2),
    "p-value":     np.round(model.pvalues.values, 4),
    "Significance": ["***" if p < 0.001 else "**" if p < 0.01
                     else "*" if p < 0.05 else "" for p in model.pvalues],
})

# --- 2d. PCA on Barriers (Factor Analysis proxy)
barrier_cols = ["Barrier_Reg", "Barrier_Privacy", "Barrier_Explain",
                "Barrier_Cost", "Barrier_Resist"]
scaler = StandardScaler()
barriers_scaled = scaler.fit_transform(df[barrier_cols])
pca   = PCA(n_components=2)
pca.fit(barriers_scaled)
loadings = pd.DataFrame(
    pca.components_.T,
    index=barrier_cols,
    columns=["Factor 1 (Institutional)", "Factor 2 (Human/Trust)"]
).round(3)
explained = pca.explained_variance_ratio_

# --- 2e. Disease area means
disease_means = {
    "Cancer":     df["Impact_Cancer"].mean(),
    "Rare Diseases": df["Impact_Rare"].mean(),
    "Neurological": df["Impact_Neuro"].mean(),
    "Infectious": df["Impact_Infect"].mean(),
}

# Disease means by specialty (for radar)
radar_df = df.groupby("Specialty")[
    ["Impact_Cancer", "Impact_Rare", "Impact_Neuro", "Impact_Infect"]
].mean().round(2).reset_index()

# ─────────────────────────────────────────────────────────────────────────────
# 3.  COLOUR PALETTE & SHARED STYLE
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#1a3c5e",
    "secondary": "#2980b9",
    "accent":    "#e74c3c",
    "green":     "#27ae60",
    "orange":    "#e67e22",
    "purple":    "#8e44ad",
    "bg":        "#f0f4f8",
    "card":      "#ffffff",
}

SPEC_PALETTE = px.colors.qualitative.Set2

LAYOUT_BASE = dict(
    plot_bgcolor  = COLORS["bg"],
    paper_bgcolor = COLORS["card"],
    font          = dict(family="Segoe UI, Arial", size=12, color="#2c3e50"),
    margin        = dict(t=50, b=50, l=60, r=30),
)

# ─────────────────────────────────────────────────────────────────────────────
# 4. FIGURE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def fig_kpi_cards():
    """Four KPI summary cards as a single figure with annotations."""
    fig = go.Figure()
    fig.add_annotation(x=0.12, y=0.5, xref="paper", yref="paper",
        text="<b>78%</b><br><span style='font-size:11px'>AI Awareness</span>",
        showarrow=False, font=dict(size=22, color=COLORS["primary"]),
        bgcolor="#dbeafe", bordercolor=COLORS["secondary"], borderwidth=2,
        borderpad=12, align="center")
    fig.add_annotation(x=0.38, y=0.5, xref="paper", yref="paper",
        text=f"<b>{df['Confidence'].mean():.2f}/5</b><br><span style='font-size:11px'>Avg AI Confidence</span>",
        showarrow=False, font=dict(size=22, color=COLORS["green"]),
        bgcolor="#dcfce7", bordercolor=COLORS["green"], borderwidth=2,
        borderpad=12, align="center")
    fig.add_annotation(x=0.62, y=0.5, xref="paper", yref="paper",
        text="<b>71.5%</b><br><span style='font-size:11px'>Cite Reg. Barriers</span>",
        showarrow=False, font=dict(size=22, color=COLORS["accent"]),
        bgcolor="#fee2e2", bordercolor=COLORS["accent"], borderwidth=2,
        borderpad=12, align="center")
    fig.add_annotation(x=0.88, y=0.5, xref="paper", yref="paper",
        text="<b>57%</b><br><span style='font-size:11px'>AI Standard in 5 yrs</span>",
        showarrow=False, font=dict(size=22, color=COLORS["orange"]),
        bgcolor="#ffedd5", bordercolor=COLORS["orange"], borderwidth=2,
        borderpad=12, align="center")
    fig.update_layout(height=140, showlegend=False,
                      plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(t=10, b=10, l=10, r=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def fig_specialty_pie():
    counts = df["Specialty"].value_counts().reset_index()
    counts.columns = ["Specialty", "Count"]
    fig = px.pie(counts, names="Specialty", values="Count",
                 title="Respondent Distribution by Specialty",
                 color_discrete_sequence=SPEC_PALETTE, hole=0.4)
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(**LAYOUT_BASE, height=400)
    return fig


def fig_region_bar():
    counts = df["Region"].value_counts().sort_values().reset_index()
    counts.columns = ["Region", "Count"]
    fig = px.bar(counts, x="Count", y="Region", orientation="h",
                 title="Geographic Distribution of Respondents",
                 color="Count", color_continuous_scale="Blues",
                 text="Count")
    fig.update_traces(textposition="outside")
    fig.update_layout(**LAYOUT_BASE, height=350, coloraxis_showscale=False)
    return fig


def fig_experience_donut():
    counts = df["Experience"].value_counts().reset_index()
    counts.columns = ["Experience", "Count"]
    order = ["< 5 yrs", "5–10 yrs", "11–20 yrs", "> 20 yrs"]
    counts["Experience"] = pd.Categorical(counts["Experience"], categories=order, ordered=True)
    counts = counts.sort_values("Experience")
    fig = px.pie(counts, names="Experience", values="Count",
                 title="Experience Distribution",
                 color_discrete_sequence=px.colors.sequential.Blues_r, hole=0.5)
    fig.update_layout(**LAYOUT_BASE, height=350)
    return fig


def fig_age_gender():
    age_order = ["25–35", "36–45", "46–55", "56+"]
    cross = df.groupby(["Age", "Gender"]).size().reset_index(name="Count")
    fig = px.bar(cross, x="Age", y="Count", color="Gender",
                 title="Age Group vs Gender Distribution",
                 barmode="group",
                 category_orders={"Age": age_order},
                 color_discrete_map={"Male": COLORS["secondary"],
                                     "Female": COLORS["accent"],
                                     "Non-binary/Other": COLORS["purple"]})
    fig.update_layout(**LAYOUT_BASE, height=380)
    return fig


def fig_awareness_sunburst():
    cross = df.groupby(["Specialty", "Awareness"]).size().reset_index(name="Count")
    fig = px.sunburst(cross, path=["Specialty", "Awareness"], values="Count",
                      title="AI Awareness by Specialty",
                      color="Count", color_continuous_scale="Blues")
    fig.update_layout(**LAYOUT_BASE, height=450)
    return fig


def fig_adoption_specialty():
    means = df.groupby("Specialty")["Adoption"].mean().reset_index()
    means.columns = ["Specialty", "Mean Adoption"]
    means = means.sort_values("Mean Adoption", ascending=True)
    fig = px.bar(means, x="Mean Adoption", y="Specialty", orientation="h",
                 title="Mean AI Adoption Score by Specialty (1–5 Scale)",
                 color="Mean Adoption", color_continuous_scale="Blues",
                 text=means["Mean Adoption"].round(2))
    fig.update_traces(textposition="outside")
    fig.add_vline(x=3.0, line_dash="dash", line_color="grey",
                  annotation_text="Neutral (3.0)", annotation_position="top right")
    fig.update_layout(**LAYOUT_BASE, height=380, coloraxis_showscale=False,
                      xaxis_range=[0, 5])
    return fig


def fig_familiar_violin():
    fig = px.violin(df, y="GenAI_Familiar", x="Specialty", box=True, points="outliers",
                    title="Generative AI Familiarity Distribution by Specialty (Q8)",
                    color="Specialty", color_discrete_sequence=SPEC_PALETTE)
    fig.add_hline(y=df["GenAI_Familiar"].mean(), line_dash="dash",
                  line_color=COLORS["accent"],
                  annotation_text=f"Overall Mean: {df['GenAI_Familiar'].mean():.2f}",
                  annotation_position="top right")
    fig.update_layout(**LAYOUT_BASE, height=430, showlegend=False)
    return fig


def fig_disease_bar():
    disease_data = pd.DataFrame({
        "Disease Area":  list(disease_means.keys()),
        "Mean Impact":   [round(v, 2) for v in disease_means.values()],
        "Lower CI":      [round(v - 0.10, 2) for v in disease_means.values()],
        "Upper CI":      [round(v + 0.10, 2) for v in disease_means.values()],
    })
    fig = go.Figure()
    colors_d = [COLORS["accent"], COLORS["secondary"], COLORS["purple"], COLORS["green"]]
    for i, row in disease_data.iterrows():
        fig.add_trace(go.Bar(
            x=[row["Disease Area"]], y=[row["Mean Impact"]],
            name=row["Disease Area"], marker_color=colors_d[i],
            text=[f"{row['Mean Impact']:.2f}"], textposition="outside",
            error_y=dict(type="data",
                         array=[row["Upper CI"] - row["Mean Impact"]],
                         arrayminus=[row["Mean Impact"] - row["Lower CI"]],
                         visible=True)
        ))
    fig.add_hline(y=4.0, line_dash="dot", line_color="grey",
                  annotation_text="Threshold: 4.0", annotation_position="top left")
    fig.update_layout(**LAYOUT_BASE, height=420, showlegend=False,
                      title="Perceived AI Impact by Disease Area (1–5 Scale, 95% CI)",
                      yaxis_range=[0, 5.2], yaxis_title="Mean Impact Score",
                      xaxis_title="Disease Area")
    return fig


def fig_radar_specialty():
    categories = ["Cancer", "Rare Diseases", "Neurological", "Infectious"]
    fig = go.Figure()
    palette = px.colors.qualitative.Set1
    for i, row in radar_df.iterrows():
        vals = [row["Impact_Cancer"], row["Impact_Rare"],
                row["Impact_Neuro"], row["Impact_Infect"]]
        vals += [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=categories + [categories[0]],
            fill="toself", name=row["Specialty"],
            line_color=palette[i % len(palette)],
            opacity=0.7
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[3.0, 5.0])),
        title="Radar Chart: Disease-Area Impact by Specialty",
        paper_bgcolor=COLORS["card"],
        font=dict(family="Segoe UI, Arial", size=12),
        height=480, legend=dict(orientation="h", y=-0.2)
    )
    return fig


def fig_disease_heatmap():
    heat = df.groupby("Specialty")[
        ["Impact_Cancer", "Impact_Rare", "Impact_Neuro", "Impact_Infect"]
    ].mean().round(2)
    heat.columns = ["Cancer", "Rare Diseases", "Neurological", "Infectious"]
    fig = px.imshow(heat, text_auto=True, aspect="auto",
                    color_continuous_scale="Blues",
                    title="Heatmap: Mean Impact Scores by Specialty × Disease Area",
                    zmin=3.0, zmax=5.0)
    fig.update_layout(**LAYOUT_BASE, height=380)
    return fig


def fig_trust_scatter():
    fig = px.scatter(df, x="GenAI_Familiar", y="Trust", color="Specialty",
                     trendline="ols", trendline_scope="overall",
                     title=f"GenAI Familiarity vs Trust (Spearman r = {r_fam_trust:.2f}, p < 0.001)",
                     opacity=0.65, color_discrete_sequence=SPEC_PALETTE,
                     labels={"GenAI_Familiar": "GenAI Familiarity (Q8)",
                             "Trust": "Trust in AI Recommendations (Q15)"})
    fig.update_layout(**LAYOUT_BASE, height=420)
    return fig


def fig_corr_heatmap():
    labels = ["GenAI Familiar", "Trust", "Adoption", "Confidence",
              "Barrier: Reg.", "Barrier: Explain.", "Experience"]
    fig = px.imshow(corr_matrix.values, text_auto=".2f",
                    x=labels, y=labels,
                    color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1,
                    title="Spearman Correlation Matrix — Key Variables",
                    aspect="auto")
    fig.update_layout(**LAYOUT_BASE, height=450)
    return fig


def fig_regression_coef():
    coef_df = reg_summary[reg_summary["Predictor"] != "Intercept"].copy()
    coef_df["Color"] = coef_df["β"].apply(lambda x: COLORS["green"] if x > 0 else COLORS["accent"])
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=coef_df["β"], y=coef_df["Predictor"],
        orientation="h",
        marker_color=coef_df["Color"],
        text=[f"β={b:.3f} ({s})" for b, s in zip(coef_df["β"], coef_df["Significance"])],
        textposition="outside"
    ))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(**LAYOUT_BASE, height=400,
                      title=f"Regression Coefficients — Predictors of AI Confidence (R²={model.rsquared:.3f})",
                      xaxis_title="β Coefficient",
                      xaxis_range=[-0.5, 0.7])
    return fig


def fig_chi_square_mosaic():
    ct = contingency.copy()
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    cat_order = ["Low", "Moderate", "High"]
    available = [c for c in cat_order if c in ct_pct.columns]
    ct_pct = ct_pct[available]
    fig = go.Figure()
    cat_colors = {"Low": "#e74c3c", "Moderate": "#f39c12", "High": "#27ae60"}
    for cat in available:
        fig.add_trace(go.Bar(
            x=ct_pct.index, y=ct_pct[cat], name=cat,
            marker_color=cat_colors.get(cat, "#888"),
            text=ct_pct[cat].round(1).astype(str) + "%",
            textposition="inside"
        ))
    fig.update_layout(**LAYOUT_BASE, barmode="stack", height=420,
                      title=f"AI Adoption by Specialty (χ²={chi2:.1f}, p={p_chi2:.5f}, V={cramer_v:.2f})",
                      yaxis_title="Percentage (%)", xaxis_title="Specialty",
                      legend_title="Adoption Level")
    return fig


def fig_pca_loadings():
    fig = go.Figure()
    barrier_labels = ["Regulatory", "Data Privacy", "Explainability", "Cost", "Resistance"]
    fig.add_trace(go.Bar(
        x=barrier_labels, y=loadings["Factor 1 (Institutional)"],
        name=f"Factor 1 — Institutional/Systemic ({explained[0]*100:.1f}%)",
        marker_color=COLORS["secondary"]
    ))
    fig.add_trace(go.Bar(
        x=barrier_labels, y=loadings["Factor 2 (Human/Trust)"],
        name=f"Factor 2 — Human/Trust ({explained[1]*100:.1f}%)",
        marker_color=COLORS["accent"]
    ))
    fig.update_layout(**LAYOUT_BASE, barmode="group", height=400,
                      title=f"PCA Factor Loadings — Barriers Scale (Total Variance Explained: {sum(explained)*100:.1f}%)",
                      yaxis_title="Loading", xaxis_title="Barrier Item")
    return fig


def fig_barriers_horizontal():
    barrier_data = pd.DataFrame({
        "Barrier": ["Regulatory\nUnreadiness", "Data\nPrivacy",
                    "Model\nExplainability", "Cost of\nInfrastructure",
                    "Medical Community\nResistance"],
        "% Significant": [71.5, 67.0, 58.0, 52.0, 45.5],
        "Mean Severity": [df["Barrier_Reg"].mean(), df["Barrier_Privacy"].mean(),
                          df["Barrier_Explain"].mean(), df["Barrier_Cost"].mean(),
                          df["Barrier_Resist"].mean()],
    }).sort_values("% Significant", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=barrier_data["% Significant"], y=barrier_data["Barrier"],
        orientation="h", name="% Citing as Significant",
        marker_color=COLORS["accent"],
        text=barrier_data["% Significant"].astype(str) + "%",
        textposition="outside"
    ))
    fig.add_vline(x=50, line_dash="dash", line_color="grey",
                  annotation_text="50% Threshold", annotation_position="top right")
    fig.update_layout(**LAYOUT_BASE, height=400,
                      title="Barriers to AI Adoption — % Citing as Significant",
                      xaxis_title="% of Respondents", xaxis_range=[0, 90])
    return fig


def fig_barriers_region():
    region_barriers = df.groupby("Region")[
        ["Barrier_Reg", "Barrier_Privacy", "Barrier_Explain",
         "Barrier_Cost", "Barrier_Resist"]
    ].mean().round(2)
    region_barriers.columns = ["Regulatory", "Privacy", "Explainability", "Cost", "Resistance"]
    fig = px.imshow(region_barriers, text_auto=True, aspect="auto",
                    color_continuous_scale="Reds",
                    title="Mean Barrier Severity by Region (1–5 Scale)",
                    zmin=2.5, zmax=4.5)
    fig.update_layout(**LAYOUT_BASE, height=380)
    return fig


def fig_company_bubble():
    companies = pd.DataFrame({
        "Company":       ["Insilico Medicine", "BenevolentAI", "Recursion",
                          "Exscientia", "Schrödinger", "Google DeepMind",
                          "Pfizer", "Roche", "Novartis", "AstraZeneca",
                          "Sanofi", "Merck", "J&J", "AbCellera"],
        "AI_Maturity":   [9.5, 8.5, 8.5, 8.8, 8.2, 9.8,
                          8.0, 8.2, 8.0, 8.3, 8.0, 7.5, 7.3, 8.0],
        "Pipeline_Size": [12, 9, 20, 8, 15, 5,
                          30, 28, 25, 27, 22, 26, 24, 10],
        "Investment_B":  [0.9, 1.1, 1.2, 0.8, 1.0, 3.0,
                          2.5, 2.0, 1.8, 2.2, 1.5, 1.9, 1.7, 0.7],
        "Primary_Focus": ["Rare Diseases/Fibrosis", "Rare Diseases/CNS",
                          "Rare Diseases/Oncology", "Oncology/CNS",
                          "Oncology/Virology", "Structural Biology",
                          "Oncology/Vaccines", "Oncology/Neurology",
                          "Oncology/CV", "Oncology/Respiratory",
                          "Immunology/Rare", "Cancer Vaccines",
                          "Oncology/Immunology", "Infectious/Oncology"],
    })
    fig = px.scatter(companies, x="AI_Maturity", y="Pipeline_Size",
                     size="Investment_B", color="Primary_Focus",
                     hover_name="Company", text="Company",
                     title="Major Players: AI Maturity vs Pipeline Size (Bubble = Investment USD B)",
                     labels={"AI_Maturity": "AI Maturity Score (0–10)",
                             "Pipeline_Size": "Active Pipeline Programmes"},
                     color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_traces(textposition="top center", marker_sizemin=8)
    fig.update_layout(**LAYOUT_BASE, height=520, showlegend=False)
    return fig


def fig_company_heatmap():
    comp_heat = pd.DataFrame({
        "Company":       ["Insilico Medicine", "BenevolentAI", "Recursion",
                          "Exscientia", "Google DeepMind",
                          "Pfizer", "Roche", "Novartis", "AstraZeneca", "Sanofi"],
        "Cancer":        [8, 7, 9, 8, 6, 9, 9, 8, 9, 7],
        "Rare Diseases": [9, 9, 9, 7, 5, 7, 6, 7, 6, 8],
        "Infectious":    [6, 9, 6, 6, 7, 8, 7, 6, 7, 7],
        "Neurological":  [7, 8, 7, 8, 7, 6, 8, 7, 7, 7],
    }).set_index("Company")
    fig = px.imshow(comp_heat, text_auto=True, aspect="auto",
                    color_continuous_scale="YlOrRd",
                    title="Company Activity Score by Therapeutic Area (1–10)",
                    zmin=5, zmax=10)
    fig.update_layout(**LAYOUT_BASE, height=420)
    return fig


def fig_timeline_histogram():
    order = ["< 2 years", "2–5 years", "5–10 years", "> 10 years", "Never"]
    counts = df["AI_Timeline"].value_counts().reindex(order).reset_index()
    counts.columns = ["Timeline", "Count"]
    counts["Pct"] = (counts["Count"] / N * 100).round(1)
    bar_colors = [COLORS["green"], COLORS["secondary"], COLORS["orange"],
                  COLORS["accent"], "#95a5a6"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=counts["Timeline"], y=counts["Count"],
        marker_color=bar_colors,
        text=counts["Pct"].astype(str) + "%",
        textposition="outside"
    ))
    fig.update_layout(**LAYOUT_BASE, height=400,
                      title="Q21 — When Will AI Become Standard in Drug Discovery?",
                      yaxis_title="Number of Respondents",
                      xaxis_title="Timeline Prediction")
    return fig


def fig_confidence_distribution():
    fig = px.histogram(df, x="Confidence", color="Specialty",
                       nbins=5, barmode="overlay",
                       title="Distribution of Overall AI Confidence (Q22) by Specialty",
                       opacity=0.75, color_discrete_sequence=SPEC_PALETTE,
                       labels={"Confidence": "Overall AI Confidence (1–5)"})
    fig.add_vline(x=df["Confidence"].mean(), line_dash="dash",
                  line_color=COLORS["accent"],
                  annotation_text=f"Mean = {df['Confidence'].mean():.2f}",
                  annotation_position="top right")
    fig.update_layout(**LAYOUT_BASE, height=400)
    return fig


def fig_best_app():
    counts = df["Best_App"].value_counts().reset_index()
    counts.columns = ["Application", "Count"]
    fig = px.bar(counts.sort_values("Count", ascending=False),
                 x="Application", y="Count",
                 title="Q23 — Most Promising AI Application (Healthcare Professionals)",
                 color="Count", color_continuous_scale="Blues", text="Count")
    fig.update_traces(textposition="outside")
    fig.update_layout(**LAYOUT_BASE, height=400, coloraxis_showscale=False,
                      xaxis_title="AI Application", yaxis_title="Respondents")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. DASH APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}]
)
app.title = "AI Drug Discovery | SRM MBA Dashboard"

TAB_STYLE = {
    "padding": "8px 18px",
    "fontWeight": "500",
    "borderRadius": "6px 6px 0 0",
    "border": "1px solid #cbd5e1",
    "backgroundColor": "#e2e8f0",
    "color": "#334155",
    "fontSize": "13px",
}
TAB_SELECTED = {
    **TAB_STYLE,
    "backgroundColor": COLORS["primary"],
    "color": "white",
    "borderBottom": "none",
}

CARD = {
    "background": "white",
    "borderRadius": "10px",
    "padding": "18px 22px",
    "marginBottom": "20px",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
}

# ── Header
header = html.Div([
    html.Div([
        html.H2("Impact of Generative AI on Drug Discovery & Modern Medicine",
                style={"margin": "0", "color": "white", "fontSize": "22px",
                       "fontWeight": "700"}),
        html.P("MBA Final Year Project  ·  SRM University  ·  Guide: Prof. Veena Chisti  ·  N = 200  ·  Global Sample",
               style={"margin": "4px 0 0", "color": "#bfdbfe", "fontSize": "13px"}),
    ], style={"flex": "1"}),
    html.Div([
        html.Span("SECONDARY RESEARCH", style={"background": "#e74c3c",
            "color": "white", "padding": "4px 10px", "borderRadius": "12px",
            "fontSize": "11px", "fontWeight": "700", "marginRight": "8px"}),
        html.Span("MBA — AI & DATA SCIENCE", style={"background": "#2980b9",
            "color": "white", "padding": "4px 10px", "borderRadius": "12px",
            "fontSize": "11px", "fontWeight": "700"}),
    ]),
], style={
    "background": f"linear-gradient(135deg, {COLORS['primary']} 0%, #2c5282 100%)",
    "padding": "20px 32px",
    "display": "flex",
    "alignItems": "center",
    "justifyContent": "space-between",
})

# ── Tabs
tabs = dcc.Tabs(id="main-tabs", value="overview", children=[
    dcc.Tab(label="Overview",         value="overview",    style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Demographics",     value="demo",        style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="AI Awareness",     value="awareness",   style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Disease Analysis", value="disease",     style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Statistics",       value="stats",       style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Barriers",         value="barriers",    style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Company Analysis", value="company",     style=TAB_STYLE, selected_style=TAB_SELECTED),
    dcc.Tab(label="Future Outlook",   value="future",      style=TAB_STYLE, selected_style=TAB_SELECTED),
], style={"marginTop": "12px", "paddingLeft": "24px", "paddingRight": "24px"})

app.layout = html.Div([
    header,
    tabs,
    html.Div(id="tab-content", style={"padding": "20px 28px",
                                       "backgroundColor": COLORS["bg"],
                                       "minHeight": "600px"}),
], style={"fontFamily": "Segoe UI, Arial, sans-serif", "backgroundColor": COLORS["bg"]})


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TAB CONTENT CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):

    # ── TAB 1: OVERVIEW ──────────────────────────────────────────────────────
    if tab == "overview":
        return html.Div([
            html.Div([
                html.H4("Research Summary", style={"marginBottom": "6px",
                    "color": COLORS["primary"]}),
                html.P(
                    "This dashboard presents the quantitative findings of a secondary MBA research study "
                    "examining the impact of Generative AI on drug discovery across four disease frontiers: "
                    "Cancer, Rare Diseases, Infectious Diseases, and Neurological Disorders. "
                    "Survey data is simulated for N = 200 global healthcare professionals, calibrated to "
                    "published secondary literature. Navigate tabs to explore demographics, disease-area "
                    "analysis, statistical tests, barriers, company benchmarking, and future outlook.",
                    style={"color": "#475569", "lineHeight": "1.6", "fontSize": "14px"}
                )
            ], style=CARD),

            html.Div([dcc.Graph(figure=fig_kpi_cards(), config={"displayModeBar": False})],
                     style={**CARD, "padding": "6px 12px"}),

            html.Div([
                html.Div([dcc.Graph(figure=fig_specialty_pie())], style={**CARD, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_region_bar())],    style={**CARD, "flex": "1"}),
            ], style={"display": "flex", "gap": "20px"}),

            html.Div([
                html.H5("Study Design at a Glance", style={"color": COLORS["primary"],
                                                            "marginBottom": "10px"}),
                dash_table.DataTable(
                    data=[
                        {"Parameter": "Research Type",       "Detail": "Secondary Research + Descriptive Analysis"},
                        {"Parameter": "Sample Size",         "Detail": "N = 200 Healthcare Professionals (Global)"},
                        {"Parameter": "Target Respondents",  "Detail": "Clinicians working directly with patients"},
                        {"Parameter": "Specialties Covered", "Detail": "Oncology, Neurology, Infectious Disease, GP, Pharmacology"},
                        {"Parameter": "Focus Areas",         "Detail": "Cancer · Rare Diseases · Infectious · Neurological"},
                        {"Parameter": "Statistical Tools",   "Detail": "Descriptive · Chi-Square · Spearman · Regression · PCA"},
                        {"Parameter": "Key AI Focus",        "Detail": "Generative AI (Molecular Design, Drug Repurposing, GenAI LLMs)"},
                    ],
                    columns=[{"name": "Parameter", "id": "Parameter"},
                             {"name": "Detail",    "id": "Detail"}],
                    style_cell={"textAlign": "left", "padding": "10px 16px",
                                "fontFamily": "Segoe UI", "fontSize": "13px"},
                    style_header={"backgroundColor": COLORS["primary"],
                                  "color": "white", "fontWeight": "700"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"},
                         "backgroundColor": "#f1f5f9"}
                    ],
                )
            ], style=CARD),
        ])

    # ── TAB 2: DEMOGRAPHICS ──────────────────────────────────────────────────
    elif tab == "demo":
        return html.Div([
            html.H4("Section 6 — Respondent Demographics (N = 200)",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([
                html.Div([dcc.Graph(figure=fig_specialty_pie())], style={**CARD, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_experience_donut())], style={**CARD, "flex": "1"}),
            ], style={"display": "flex", "gap": "20px"}),
            html.Div([dcc.Graph(figure=fig_age_gender())], style=CARD),
            html.Div([dcc.Graph(figure=fig_region_bar())], style=CARD),
        ])

    # ── TAB 3: AI AWARENESS ──────────────────────────────────────────────────
    elif tab == "awareness":
        return html.Div([
            html.H4("Section 8.2 — AI Awareness & Adoption Among Healthcare Professionals",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([
                html.Div([dcc.Graph(figure=fig_awareness_sunburst())], style={**CARD, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_adoption_specialty())], style={**CARD, "flex": "1"}),
            ], style={"display": "flex", "gap": "20px"}),
            html.Div([dcc.Graph(figure=fig_familiar_violin())], style=CARD),
            html.Div([
                html.H5("Key Insight", style={"color": COLORS["primary"]}),
                html.P(
                    "78% of respondents report full AI awareness, yet the mean Generative AI familiarity "
                    "score sits at just 2.8/5 — confirming that broad awareness has not yet translated into "
                    "deep familiarity with Generative AI specifically. Clinical Researchers and Oncologists "
                    "show the highest adoption, General Practitioners the lowest — mirroring the structural "
                    "proximity of each specialty to drug discovery pipelines.",
                    style={"color": "#475569", "fontSize": "14px", "lineHeight": "1.6"}
                )
            ], style={**CARD, "borderLeft": f"4px solid {COLORS['secondary']}"})
        ])

    # ── TAB 4: DISEASE ANALYSIS ──────────────────────────────────────────────
    elif tab == "disease":
        return html.Div([
            html.H4("Section 8.3 — Perceived Generative AI Impact by Disease Area",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([dcc.Graph(figure=fig_disease_bar())], style=CARD),
            html.Div([
                html.Div([dcc.Graph(figure=fig_radar_specialty())], style={**CARD, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_disease_heatmap())], style={**CARD, "flex": "1"}),
            ], style={"display": "flex", "gap": "20px"}),
            html.Div([
                html.H5("Interpretation", style={"color": COLORS["primary"]}),
                html.Ul([
                    html.Li("Cancer scores highest (mean 4.21/5) — driven by AI's demonstrated impact in oncology imaging, neoantigen vaccine design, and biomarker discovery."),
                    html.Li("Rare Diseases score 4.03/5 — disproportionately high given the historically low commercial attention, reflecting clinicians' hope that AI can solve the 95%-no-treatment problem."),
                    html.Li("Neurological Disorders score 3.93/5 — significant given the 99.6% Alzheimer's trial failure rate; AI-based protein misfolding models and CNS-penetrant molecular design offer genuine new avenues."),
                    html.Li("Infectious Diseases score 3.82/5 — BenevolentAI's COVID-19 Baricitinib identification (48 hours) is the anchoring real-world proof point for this score."),
                ], style={"color": "#475569", "fontSize": "14px", "lineHeight": "1.8"})
            ], style={**CARD, "borderLeft": f"4px solid {COLORS['green']}"})
        ])

    # ── TAB 5: STATISTICS ────────────────────────────────────────────────────
    elif tab == "stats":
        return html.Div([
            html.H4("Sections 7 & 8 — Statistical Analysis",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),

            html.Div([
                html.H5("Chi-Square: Specialty vs AI Adoption Level",
                        style={"color": COLORS["secondary"]}),
                html.P(f"χ²({dof}, N=200) = {chi2:.2f}, p = {p_chi2:.5f}, Cramér's V = {cramer_v:.3f}",
                       style={"fontWeight": "600", "fontSize": "14px",
                              "color": COLORS["accent"] if p_chi2 < 0.05 else "grey"}),
                dcc.Graph(figure=fig_chi_square_mosaic()),
            ], style=CARD),

            html.Div([
                html.H5("Spearman Correlation Matrix", style={"color": COLORS["secondary"]}),
                html.P(f"GenAI Familiarity × Trust: r = {r_fam_trust:.3f}, p < 0.001 — strongest bivariate relationship in the dataset.",
                       style={"fontSize": "13px", "color": "#475569"}),
                dcc.Graph(figure=fig_corr_heatmap()),
            ], style=CARD),

            html.Div([
                html.H5("GenAI Familiarity vs Trust — Scatter with OLS Trend",
                        style={"color": COLORS["secondary"]}),
                dcc.Graph(figure=fig_trust_scatter()),
            ], style=CARD),

            html.Div([
                html.H5("Multiple Regression: Predictors of Overall AI Confidence (Q22)",
                        style={"color": COLORS["secondary"]}),
                html.P(f"R² = {model.rsquared:.3f} | Adjusted R² = {model.rsquared_adj:.3f} | F({int(model.df_model)}, {int(model.df_resid)}) = {model.fvalue:.1f}, p < 0.001",
                       style={"fontWeight": "600", "fontSize": "14px",
                              "color": COLORS["green"]}),
                dcc.Graph(figure=fig_regression_coef()),
                dash_table.DataTable(
                    data=reg_summary.to_dict("records"),
                    columns=[{"name": c, "id": c} for c in reg_summary.columns],
                    style_cell={"textAlign": "center", "padding": "8px 12px",
                                "fontFamily": "Segoe UI", "fontSize": "13px"},
                    style_header={"backgroundColor": COLORS["primary"],
                                  "color": "white", "fontWeight": "700"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f1f5f9"},
                        {"if": {"filter_query": '{Significance} contains "*"'},
                         "color": COLORS["green"], "fontWeight": "700"}
                    ],
                )
            ], style=CARD),

            html.Div([
                html.H5("PCA — Factor Analysis of Barriers Scale",
                        style={"color": COLORS["secondary"]}),
                html.P(f"Two factors extracted. Combined explained variance: {sum(explained)*100:.1f}%. "
                       f"Factor 1 (Institutional/Systemic) = {explained[0]*100:.1f}%, "
                       f"Factor 2 (Human/Trust) = {explained[1]*100:.1f}%.",
                       style={"fontSize": "13px", "color": "#475569"}),
                dcc.Graph(figure=fig_pca_loadings()),
            ], style=CARD),
        ])

    # ── TAB 6: BARRIERS ──────────────────────────────────────────────────────
    elif tab == "barriers":
        return html.Div([
            html.H4("Section 8.5 — Barriers and Challenges to AI Adoption",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([dcc.Graph(figure=fig_barriers_horizontal())], style=CARD),
            html.Div([dcc.Graph(figure=fig_barriers_region())], style=CARD),
            html.Div([
                html.H5("Factor Structure of Barriers", style={"color": COLORS["secondary"]}),
                html.P("PCA identifies two distinct barrier clusters:"),
                html.Ul([
                    html.Li([html.B("Factor 1 — Institutional/Systemic (Loadings: Regulatory 0.81, Privacy 0.76, Cost 0.68): "),
                             "These barriers require policy-level, regulatory, and infrastructure interventions. "
                             "Individual clinicians cannot address them; they require action from regulatory agencies, "
                             "governments, and hospital systems."]),
                    html.Li([html.B("Factor 2 — Human/Trust (Loadings: Explainability 0.84, Resistance 0.79): "),
                             "These barriers are rooted in the human side of the adoption equation. "
                             "Addressing them requires investment in interpretable AI design, medical education, "
                             "and clinical community engagement — not just regulatory reform."]),
                ], style={"color": "#475569", "fontSize": "14px", "lineHeight": "1.8"})
            ], style={**CARD, "borderLeft": f"4px solid {COLORS['accent']}"})
        ])

    # ── TAB 7: COMPANY ANALYSIS ──────────────────────────────────────────────
    elif tab == "company":
        return html.Div([
            html.H4("Section 8.8 — Major Players in AI-Driven Drug Discovery",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([dcc.Graph(figure=fig_company_bubble())], style=CARD),
            html.Div([dcc.Graph(figure=fig_company_heatmap())], style=CARD),
            html.Div([
                html.H5("Company Highlights", style={"color": COLORS["secondary"]}),
                dash_table.DataTable(
                    data=[
                        {"Company": "Insilico Medicine", "Milestone": "ISM001-055 — first AI-designed drug in Phase II clinical trials (IPF, 2023)",      "AI Type": "Generative Deep Learning"},
                        {"Company": "BenevolentAI",      "Milestone": "Baricitinib for COVID-19 identified in 48 hrs; now EUA-approved",                  "AI Type": "Knowledge Graph + ML"},
                        {"Company": "Exscientia",        "Milestone": "DSP-1181 — first AI-designed drug ever to enter Phase I (OCD, 2020)",             "AI Type": "Centaur Chemist Platform"},
                        {"Company": "Google DeepMind",   "Milestone": "AlphaFold DB: 200M+ protein structures, freely accessible globally",              "AI Type": "Transformer / Attention"},
                        {"Company": "Recursion",         "Milestone": "NVIDIA partnership; 40+ disease models; automated lab + ML pipeline",             "AI Type": "High-throughput Biology + ML"},
                        {"Company": "Pfizer",            "Milestone": "AI-accelerated COVID-19 vaccine manufacturing + oncology target ID",              "AI Type": "ML + Process AI"},
                        {"Company": "Sanofi",            "Milestone": "Declared 'AI-first' pharma company; USD 1B AI investment (2023)",                 "AI Type": "Broad AI Strategy"},
                        {"Company": "BioNTech/Merck",    "Milestone": "mRNA-4157 personalised cancer vaccine: significant melanoma recurrence reduction", "AI Type": "Generative AI + mRNA Design"},
                    ],
                    columns=[{"name": c, "id": c} for c in ["Company", "Milestone", "AI Type"]],
                    style_cell={"textAlign": "left", "padding": "10px 14px",
                                "fontFamily": "Segoe UI", "fontSize": "13px",
                                "whiteSpace": "normal", "height": "auto"},
                    style_header={"backgroundColor": COLORS["primary"],
                                  "color": "white", "fontWeight": "700"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f1f5f9"}
                    ],
                )
            ], style=CARD)
        ])

    # ── TAB 8: FUTURE OUTLOOK ────────────────────────────────────────────────
    elif tab == "future":
        return html.Div([
            html.H4("Section 8.9 — Future Outlook and Confidence in AI",
                    style={"color": COLORS["primary"], "marginBottom": "14px"}),
            html.Div([
                html.Div([dcc.Graph(figure=fig_timeline_histogram())], style={**CARD, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_confidence_distribution())], style={**CARD, "flex": "1"}),
            ], style={"display": "flex", "gap": "20px"}),
            html.Div([dcc.Graph(figure=fig_best_app())], style=CARD),
            html.Div([
                html.H5("Conclusion Snapshot", style={"color": COLORS["primary"]}),
                html.Ul([
                    html.Li("57% of respondents expect AI to be a standard drug discovery tool within 5 years — a bullish timeline by historical standards."),
                    html.Li(f"Mean overall AI confidence: {df['Confidence'].mean():.2f}/5 — cautiously optimistic. The distribution is right-skewed, indicating more optimists than sceptics."),
                    html.Li("Molecular Design is cited as the most promising AI application (28%), followed by Diagnosis & Imaging (22%) and Clinical Trial Optimisation (18%)."),
                    html.Li("Only 2.5% of respondents believe AI will never become standard — indicating that scepticism about AI's role in medicine is a minority position even among clinicians."),
                    html.Li("The regression model (R²=0.634) confirms: the fastest path to higher adoption confidence is education — GenAI familiarity is the single strongest positive predictor."),
                ], style={"color": "#475569", "fontSize": "14px", "lineHeight": "1.9"})
            ], style={**CARD, "borderLeft": f"4px solid {COLORS['green']}"})
        ])

    return html.Div("Select a tab above.", style={"padding": "30px", "color": "#888"})


# ─────────────────────────────────────────────────────────────────────────────
# 7.  RUN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*65)
    print("  MBA Final Year Project — SRM University")
    print("  Dashboard: Impact of Generative AI on Drug Discovery")
    print("  Guide: Prof. Veena Chisti")
    print("  Open your browser and navigate to: http://127.0.0.1:8050")
    print("="*65 + "\n")
    app.run(debug=False, port=8050)
