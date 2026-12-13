"""Hospital Readmission & Bed Bottleneck Dashboard  -  run with:  streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import queries as Q
from src import simulation as S
from src.db import build_connection, load_dataset, query
from src.modeling import fit_odds_ratios

st.set_page_config(page_title="Readmission & Bed Capacity Dashboard", page_icon="🏥", layout="wide")

BLUE, RED, GREY = "#2b6cb0", "#c53030", "#718096"


# --------------------------------------------------------------------------- data (cached)
@st.cache_resource(show_spinner="Loading data into DuckDB...")
def get_con():
    patients, admissions, meta = load_dataset()
    return build_connection(patients, admissions), meta


con, meta = get_con()


@st.cache_data(show_spinner=False)
def kpis() -> pd.Series:
    return query(con, Q.KPI_SQL).iloc[0]


@st.cache_data(show_spinner=False)
def monthly() -> pd.DataFrame:
    return query(con, Q.MONTHLY_SQL)


@st.cache_data(show_spinner=False)
def rate_by(dim: str) -> pd.DataFrame:
    return Q.readmit_by(con, dim)


@st.cache_data(show_spinner=False)
def drivers() -> pd.DataFrame:
    return Q.driver_ranking(con)


@st.cache_data(show_spinner="Fitting logistic regression...")
def odds():
    return fit_odds_ratios(con)


@st.cache_data(show_spinner=False)
def heatmap() -> pd.DataFrame:
    return query(con, Q.HEATMAP_SQL)


@st.cache_data(show_spinner=False)
def delay_tables():
    return (query(con, Q.DELAY_BY_DISPOSITION_SQL), query(con, Q.DELAY_BY_DOW_SQL),
            query(con, Q.DISCHARGE_HOUR_SQL))


@st.cache_data(show_spinner="Simulating daily census...")
def census(reduction: float, scope: str) -> pd.DataFrame:
    return S.daily_census(con, reduction, scope)


@st.cache_data(show_spinner="Running sensitivity sweep...")
def sweep(capacity: int, avg_los: float, scope: str, threshold: float) -> pd.DataFrame:
    return S.sweep(con, capacity, avg_los, scope, threshold)


k = kpis()

# --------------------------------------------------------------------------- header
st.title("🏥 Hospital Readmission & Bed Bottleneck Dashboard")
if meta["source"] == "synthetic":
    st.warning(
        "**Demo data:** this dashboard runs on *synthetic* admissions in a MIMIC-III-like schema. "
        "Patterns shown are built into the generator and demonstrate the method, not clinical findings. "
        "See the **Methods** tab to swap in real MIMIC data.", icon="⚠️")
elif meta["delay_source"] == "assumed":
    st.info("Real MIMIC admissions. Discharge delay is an **assumption** (MIMIC has no discharge-ready timestamp).")

tab_over, tab_drv, tab_bn, tab_sim, tab_meth = st.tabs(
    ["📊 Overview", "🎯 Readmission drivers", "🚧 Discharge bottlenecks", "🛏️ Bed-capacity simulation", "📘 Methods"])

# =========================================================================== OVERVIEW
with tab_over:
    c = st.columns(5)
    c[0].metric("Admissions", f"{int(k.admissions):,}")
    c[1].metric("Unique patients", f"{int(k.patients):,}")
    c[2].metric("30-day readmission rate", f"{k.readmit_rate:.1%}", help="Unplanned, among eligible index discharges")
    c[3].metric("Avg length of stay", f"{k.avg_los:.1f} days")
    c[4].metric("Avg discharge delay", f"{k.avg_delay_hrs:.1f} hrs",
                help="Time between 'clinically ready' and actually leaving")
    m = monthly()
    fig = go.Figure()
    fig.add_bar(x=m["month"], y=m["discharges"], name="Discharges", marker_color="#bee3f8", yaxis="y2")
    fig.add_scatter(x=m["month"], y=m["readmit_rate"] * 100, name="30-day readmit rate (%)",
                    mode="lines+markers", line=dict(color=RED, width=3))
    fig.update_layout(title="Monthly discharges and 30-day readmission rate", height=400,
                      yaxis=dict(title="Readmission rate (%)", rangemode="tozero"),
                      yaxis2=dict(title="Discharges", overlaying="y", side="right", showgrid=False),
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")
    st.caption("Index cohort excludes in-hospital deaths, AMA discharges, and the final 30 days of data "
               "(readmission window not yet observed). Readmission = unplanned (non-elective) return within 30 days.")

# =========================================================================== DRIVERS
with tab_drv:
    st.subheader("Which factors separate high- from low-readmission groups?")
    d = drivers()
    fig = px.bar(d.sort_values("spread_pts"), x="spread_pts", y="factor", orientation="h",
                 color_discrete_sequence=[BLUE],
                 labels={"spread_pts": "Gap between highest- and lowest-risk subgroup (percentage points)", "factor": ""},
                 hover_data={"highest_group": True, "lowest_group": True})
    fig.update_layout(height=430, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("Univariate view: subgroups with n ≥ 100. Factors are correlated (e.g. age and comorbidities) - "
               "the regression below separates their independent effects.")

    st.markdown("#### Drill into one factor")
    dim = st.selectbox("Factor", list(Q.DIMENSIONS), index=list(Q.DIMENSIONS).index(d.iloc[0]["factor"]))
    r = rate_by(dim)
    overall = k.readmit_rate * 100
    fig = go.Figure(go.Bar(
        x=r["grp"].astype(str), y=r["rate"] * 100, marker_color=BLUE,
        error_y=dict(type="data", symmetric=False, array=(r["hi"] - r["rate"]) * 100, arrayminus=(r["rate"] - r["lo"]) * 100),
        customdata=np.stack([r["n"], r["readmits"]], axis=-1),
        hovertemplate="%{x}<br>Rate: %{y:.1f}%<br>Discharges: %{customdata[0]:,}<br>Readmits: %{customdata[1]:,}<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dash", line_color=GREY, annotation_text=f"Overall {overall:.1f}%")
    fig.update_layout(yaxis_title="30-day readmission rate (%)", height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("Error bars: 95% Wilson confidence intervals.")

    st.markdown("#### Diagnosis × discharge destination")
    h = heatmap()
    piv = h.pivot(index="dx", columns="dispo", values="rate") * 100
    fig = px.imshow(piv, text_auto=".0f", aspect="auto", color_continuous_scale="Reds",
                    labels=dict(color="Readmit %", x="Discharged to", y="Diagnosis"))
    fig.update_layout(height=420, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Independent effects (multivariable logistic regression)")
    or_df, auc, n = odds()
    or_df = or_df.sort_values("odds_ratio")
    fig = go.Figure(go.Scatter(
        x=or_df["odds_ratio"], y=or_df["term"], mode="markers",
        marker=dict(color=np.where(or_df["significant"], RED, GREY), size=9),
        error_x=dict(type="data", symmetric=False, array=or_df["ci_high"] - or_df["odds_ratio"],
                     arrayminus=or_df["odds_ratio"] - or_df["ci_low"], color="#a0aec0")))
    fig.add_vline(x=1, line_dash="dash", line_color="black")
    fig.update_layout(height=max(450, 24 * len(or_df)), xaxis_title="Odds ratio (log scale; >1 = higher readmission odds)",
                      xaxis_type="log", margin=dict(t=20, l=300))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"n = {n:,} index discharges · hold-out AUC (split by patient) = {auc:.2f} · "
               "red = statistically significant (p < 0.05). Associations, not causal effects.")

# =========================================================================== BOTTLENECKS
with tab_bn:
    st.subheader("Where do discharge delays burn bed-days?")
    by_dispo, by_dow, by_hour = delay_tables()
    cl, cr = st.columns(2)
    fig = px.bar(by_dispo, x="discharge_location", y="bed_days_lost", color_discrete_sequence=[RED],
                 labels={"discharge_location": "", "bed_days_lost": "Bed-days lost to delay"},
                 hover_data={"avg_delay_hrs": ":.1f", "p90_delay_hrs": ":.0f", "discharges": True},
                 title="Total bed-days lost, by discharge destination")
    cl.plotly_chart(fig, width="stretch")
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig = px.bar(by_dow.set_index("day_ready").loc[dow_order].reset_index(), x="day_ready", y="avg_delay_hrs",
                 color_discrete_sequence=[BLUE], labels={"day_ready": "Day patient became ready", "avg_delay_hrs": "Avg delay (hrs)"},
                 title="Average delay by day the patient was ready")
    cr.plotly_chart(fig, width="stretch")
    fig = px.bar(by_hour, x="hour_of_day", y="discharges", color_discrete_sequence=["#63b3ed"],
                 labels={"hour_of_day": "Hour of discharge", "discharges": "Discharges"},
                 title="When do patients actually leave?")
    st.plotly_chart(fig, width="stretch")

    top = by_dispo.iloc[0]
    share = top["bed_days_lost"] / by_dispo["bed_days_lost"].sum()
    st.info(f"**Takeaway:** {top['discharge_location']} placements account for {share:.0%} of all bed-days lost to discharge delay. "
            "That is where a placement-coordination or weekend-discharge program would pay off first.")
    st.dataframe(by_dispo.round(1), hide_index=True, width="stretch")

# =========================================================================== SIMULATION
with tab_sim:
    st.subheader("What if we cut discharge delays?")
    base0 = census(0.0, "All discharges")
    default_cap = int(round(base0["census"].mean() / 0.85 / 5) * 5)

    c1, c2, c3, c4 = st.columns(4)
    pct = c1.slider("Reduction in discharge delay", 0, 50, 10, 1, format="%d%%") / 100
    scope = c2.selectbox("Apply to", list(S.SCOPES))
    capacity = c3.number_input("Staffed beds", 50, 2000, default_cap, 5,
                               help=f"Default sized so baseline average occupancy ≈ 85% ({default_cap} beds)")
    threshold = c4.slider("'Bottleneck day' occupancy", 85, 100, 95, 1, format="%d%%") / 100
    value = st.number_input("Assumed value of one freed bed-day ($)", 0, 10000, 2000, 100,
                            help="ASSUMPTION - replace with your hospital's marginal contribution per bed-day.")

    base = census(0.0, scope)
    scen = census(pct, scope)
    res = S.compare(base, scen, capacity, k.avg_los, threshold, value)

    m = st.columns(4)
    m[0].metric("Beds freed (avg)", f"{res['avg_beds_freed']:.1f}")
    m[1].metric("Avg occupancy", f"{res['occ_scen']:.1%}", f"{(res['occ_scen'] - res['occ_base']) * 100:.1f} pts", delta_color="inverse")
    m[2].metric(f"Days ≥ {threshold:.0%} full", f"{res['days_over_scen']}", f"{res['days_over_scen'] - res['days_over_base']} days", delta_color="inverse")
    m[3].metric("Extra admissions / year", f"{res['extra_admissions_per_year']:,.0f}",
                help="Freed bed-days ÷ average length of stay")
    st.caption(f"≈ **{res['annual_bed_days_freed']:,.0f} bed-days/year** freed · "
               f"≈ **${res['annual_value']:,.0f}/year** at your assumed value · "
               f"{res['n_days']} simulated days.")

    cdf = base.merge(scen, on="day", suffixes=("_base", "_scen"))
    fig = go.Figure()
    fig.add_scatter(x=cdf["day"], y=cdf["census_base"], name="Baseline", line=dict(color=GREY, width=1.5))
    fig.add_scatter(x=cdf["day"], y=cdf["census_scen"], name=f"{pct:.0%} faster discharge", line=dict(color=BLUE, width=1.5))
    fig.add_hline(y=capacity, line_color=RED, annotation_text="Staffed beds")
    fig.add_hline(y=capacity * threshold, line_dash="dot", line_color=RED, annotation_text=f"{threshold:.0%} threshold")
    fig.update_layout(title="Daily average census", yaxis_title="Occupied beds", height=400,
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")

    sw = sweep(int(capacity), float(k.avg_los), scope, float(threshold))
    cl, cr = st.columns(2)
    cl.plotly_chart(px.line(sw, x="reduction_pct", y="avg_beds_freed", markers=True, title="Beds freed vs. size of improvement",
                            labels={"reduction_pct": "Delay reduction (%)", "avg_beds_freed": "Avg beds freed"}), width="stretch")
    cr.plotly_chart(px.line(sw, x="reduction_pct", y="days_over_threshold", markers=True,
                            title=f"Days at ≥{threshold:.0%} occupancy", color_discrete_sequence=[RED],
                            labels={"reduction_pct": "Delay reduction (%)", "days_over_threshold": "Bottleneck days"}), width="stretch")
    st.caption("Method: each stay's discharge time is moved earlier by the chosen % of its delay; census is recomputed from "
               "bed-hours occupied each day (DuckDB). Admissions are held constant - this models freed *capacity*, "
               "not changes in demand or readmission behaviour.")
    with st.expander("SQL used for the census"):
        st.code((S.SQL_DIR / "daily_census.sql").read_text(), language="sql")

# =========================================================================== METHODS
with tab_meth:
    st.markdown(f"""
### Data
Source: **{meta['source']}** · discharge-delay field: **{meta['delay_source']}**.
{meta['note']}

### Definitions
- **Index stay:** survivor, non-AMA discharge with ≥30 days of follow-up in the data.
- **30-day readmission:** the patient's *next* admission starts ≤30 days after discharge and is non-elective (planned returns are excluded).
- **Discharge delay:** `dischtime − ready_time`, i.e. time from clinically ready to leaving.
- **Census:** average occupied beds per calendar day = bed-hours used ÷ 24.

### Pipeline
`CSV → pandas → DuckDB (SQL views with window functions) → pandas → Plotly/Streamlit`

### Limitations
- Associations are not causal. Discharge delay is *not* modeled as a cause of readmission here.
- Simulation holds demand constant and applies a uniform percentage cut; real improvements vary by service line.
- Synthetic data: relationships are by design. With real MIMIC, discharge delay is assumed, and comorbidities are unavailable.

### Use real MIMIC-III data
Place `ADMISSIONS.csv`, `PATIENTS.csv` (and optionally `ICUSTAYS.csv`) in `data/mimic/` and restart. See `src/load_mimic.py`.
""")
    with st.expander("Core SQL: index cohort & readmission flag"):
        st.code((S.SQL_DIR / "views.sql").read_text(), language="sql")
