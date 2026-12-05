
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UAC Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "UAC_KPI_Dataset.csv"
FORECAST_FILE = BASE_DIR / "UAC_Six_Month_Forecast.csv"

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data(file_path):
    data = pd.read_csv(file_path)

    if "Date" not in data.columns:
        raise ValueError("The dataset must contain a Date column.")

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    data = data.dropna(subset=["Date"])

    numeric_columns = [
        "Children apprehended and placed in CBP custody*",
        "Children in CBP custody",
        "Children transferred out of CBP custody",
        "Children in HHS Care",
        "Children discharged from HHS Care"
    ]

    for col in numeric_columns:
        if col not in data.columns:
            raise ValueError(f"Missing required column: {col}")

        data[col] = pd.to_numeric(
            data[col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

    data = data.dropna(subset=numeric_columns)
    data = data.sort_values("Date").reset_index(drop=True)

    return data


try:
    df = load_data(DATA_FILE)
except Exception as e:
    st.error(f"Could not load the main dataset: {e}")
    st.info(
        "Check that UAC_KPI_Dataset.csv is in the same folder as app.py."
    )
    st.stop()


# --------------------------------------------------
# 4. CALCULATE KPIs
# --------------------------------------------------

df["Total Children Under Care"] = (
    df["Children in CBP custody"] +
    df["Children in HHS Care"]
)

df["Net Intake Pressure"] = (
    df["Children transferred out of CBP custody"] -
    df["Children discharged from HHS Care"]
)

df["Year"] = df["Date"].dt.year

df["Month"] = df["Date"].dt.month

df["Month Name"] = df["Date"].dt.month_name()

df["Days Between Reports"] = df["Date"].diff().dt.days

df["Daily Load Change (%)"] = (
    df["Total Children Under Care"].pct_change() * 100 /
    df["Days Between Reports"]
)

indexed_data = df.set_index("Date")

df["Care Load Volatility Index"] = (
    indexed_data["Daily Load Change (%)"]
    .rolling("14D", min_periods=2)
    .std()
    .to_numpy()
)

df["Backlog Accumulation Rate"] = (
    indexed_data["Net Intake Pressure"]
    .rolling("7D", min_periods=1)
    .sum()
    .to_numpy()
)

df["Discharge Offset Ratio (%)"] = (
    df["Children discharged from HHS Care"] /
    df["Children transferred out of CBP custody"].replace(0, np.nan)
) * 100


# --------------------------------------------------
# 5. LOAD FORECAST DATA
# --------------------------------------------------

forecast = None
forecast_error = None

if FORECAST_FILE.exists():
    try:
        forecast = pd.read_csv(FORECAST_FILE)

        # Identify the forecast value column
        forecast_col = "Forecasted_System_Load"

        if forecast_col not in forecast.columns:
            raise ValueError(
                "Forecasted_System_Load column was not found."
            )

        # The forecast CSV may contain an unnamed date index
        date_col = None

        for col in forecast.columns:
            if col != forecast_col and (
                "date" in col.lower() or
                "unnamed" in col.lower()
            ):
                date_col = col
                break

        if date_col is not None:
            forecast["Date"] = pd.to_datetime(
                forecast[date_col], errors="coerce"
            )
        else:
            raise ValueError(
                "A forecast date column was not found."
            )

        forecast[forecast_col] = pd.to_numeric(
            forecast[forecast_col], errors="coerce"
        )

        forecast = forecast.dropna(
            subset=["Date", forecast_col]
        ).sort_values("Date")

    except Exception as e:
        forecast_error = str(e)
        forecast = None
else:
    forecast_error = "Forecast CSV file was not found."


# --------------------------------------------------
# 6. DASHBOARD HEADER
# --------------------------------------------------

st.title("📊 UAC System Capacity & Care Load Analytics")

st.markdown(
    """
    ### Unaccompanied Children Program

    An interactive analytics dashboard for monitoring child care
    workload, CBP custody, HHS care, intake, discharges and
    projected system load.
    """
)

st.caption(
    "Data source: HHS Unaccompanied Alien Children Program dataset"
)

st.divider()


# --------------------------------------------------
# 7. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("Dashboard Filters")

years = sorted(df["Year"].dropna().unique().tolist())

selected_years = st.sidebar.multiselect(
    "Select Year",
    options=years,
    default=years
)

if not selected_years:
    st.warning("Please select at least one year.")
    st.stop()

year_data = df[df["Year"].isin(selected_years)]

min_date = year_data["Date"].min().date()
max_date = year_data["Date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = min_date
    end_date = max_date

filtered_df = year_data[
    (year_data["Date"].dt.date >= start_date) &
    (year_data["Date"].dt.date <= end_date)
].copy()

if filtered_df.empty:
    st.warning("No data is available for the selected filters.")
    st.stop()

st.sidebar.divider()

granularity = st.sidebar.selectbox(
    "Trend Granularity",
    ["Daily", "Weekly", "Monthly"]
)

metric_choice = st.sidebar.selectbox(
    "Select Workload Metric",
    [
        "Total Children Under Care",
        "Children in CBP custody",
        "Children in HHS Care"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Filters apply to historical data and KPI calculations. "
    "The forecast displays the saved future predictions."
)


# --------------------------------------------------
# 8. KPI CARDS
# --------------------------------------------------

latest_row = filtered_df.iloc[-1]

total_under_care = latest_row["Total Children Under Care"]

cbp_count = latest_row["Children in CBP custody"]

hhs_count = latest_row["Children in HHS Care"]

average_net_intake = filtered_df["Net Intake Pressure"].mean()

total_transfers = filtered_df[
    "Children transferred out of CBP custody"
].sum()

total_discharges = filtered_df[
    "Children discharged from HHS Care"
].sum()

if total_transfers > 0:
    discharge_offset = (
        total_discharges / total_transfers
    ) * 100
else:
    discharge_offset = np.nan

average_volatility = filtered_df[
    "Care Load Volatility Index"
].mean()

latest_backlog = filtered_df[
    "Backlog Accumulation Rate"
].iloc[-1]

st.subheader("Key Performance Indicators")

st.caption(
    f"Latest reported observation in selected period: "
    f"{latest_row['Date'].strftime('%d %B %Y')}"
)

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Total Children Under Care",
    f"{total_under_care:,.0f}"
)

k2.metric(
    "CBP Custody",
    f"{cbp_count:,.0f}"
)

k3.metric(
    "HHS Care",
    f"{hhs_count:,.0f}"
)

k4.metric(
    "Average Net Intake",
    f"{average_net_intake:,.1f}"
)

k5, k6, k7 = st.columns(3)

k5.metric(
    "Discharge Offset Ratio",
    f"{discharge_offset:.2f}%"
    if pd.notna(discharge_offset) else "N/A"
)

k6.metric(
    "Average Care Load Volatility",
    f"{average_volatility:.2f}"
    if pd.notna(average_volatility) else "N/A"
)

k7.metric(
    "Latest 7-Day Observed Backlog",
    f"{latest_backlog:,.0f}"
    if pd.notna(latest_backlog) else "N/A"
)

st.caption(
    "KPIs use the latest reported observation or selected-period "
    "aggregates as indicated. Rolling backlog sums use available "
    "reported observations, not necessarily seven complete days."
)

st.divider()


# --------------------------------------------------
# 9. OVERVIEW SECTION
# --------------------------------------------------

st.subheader("System Workload Overview")

overview_data = filtered_df[
    ["Date", "Children in CBP custody", "Children in HHS Care"]
].melt(
    id_vars="Date",
    var_name="Care Category",
    value_name="Number of Children"
)

overview_data["Care Category"] = overview_data[
    "Care Category"
].replace({
    "Children in CBP custody": "CBP Custody",
    "Children in HHS Care": "HHS Care"
})

fig_overview = px.line(
    overview_data,
    x="Date",
    y="Number of Children",
    color="Care Category",
    markers=True,
    title="CBP Custody vs HHS Care Over Time"
)

fig_overview.update_layout(
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Number of Children"
)

st.plotly_chart(fig_overview, use_container_width=True)


# --------------------------------------------------
# 10. WORKLOAD TREND ANALYSIS
# --------------------------------------------------

st.subheader("Workload Trend Analysis")

if granularity == "Daily":
    trend_data = filtered_df.copy()

elif granularity == "Weekly":
    trend_data = (
        filtered_df.set_index("Date")
        .resample("W")
        .agg({
            "Total Children Under Care": "mean",
            "Children in CBP custody": "mean",
            "Children in HHS Care": "mean"
        })
        .dropna()
        .reset_index()
    )

else:
    trend_data = (
        filtered_df.set_index("Date")
        .resample("MS")
        .agg({
            "Total Children Under Care": "mean",
            "Children in CBP custody": "mean",
            "Children in HHS Care": "mean"
        })
        .dropna()
        .reset_index()
    )

fig_trend = px.line(
    trend_data,
    x="Date",
    y=metric_choice,
    markers=True,
    title=f"{granularity} Trend: {metric_choice}"
)

fig_trend.update_layout(
    xaxis_title="Date",
    yaxis_title="Number of Children"
)

st.plotly_chart(fig_trend, use_container_width=True)


# --------------------------------------------------
# 11. INTAKE AND DISCHARGE ANALYSIS
# --------------------------------------------------

st.subheader("Intake and Discharge Analysis")

flow_col1, flow_col2 = st.columns(2)

with flow_col1:
    flow_data = filtered_df[
        [
            "Date",
            "Children transferred out of CBP custody",
            "Children discharged from HHS Care"
        ]
    ].melt(
        id_vars="Date",
        var_name="Flow Type",
        value_name="Number of Children"
    )

    flow_data["Flow Type"] = flow_data["Flow Type"].replace({
        "Children transferred out of CBP custody": "HHS Transfers",
        "Children discharged from HHS Care": "HHS Discharges"
    })

    fig_flow = px.bar(
        flow_data,
        x="Date",
        y="Number of Children",
        color="Flow Type",
        barmode="group",
        title="HHS Transfers vs Discharges"
    )

    st.plotly_chart(fig_flow, use_container_width=True)

with flow_col2:
    fig_net = px.bar(
        filtered_df,
        x="Date",
        y="Net Intake Pressure",
        title="Net HHS Intake Pressure",
        color="Net Intake Pressure",
        color_continuous_scale="RdYlGn"
    )

    fig_net.add_hline(
        y=0,
        line_dash="dash",
        line_color="black"
    )

    st.plotly_chart(fig_net, use_container_width=True)


# --------------------------------------------------
# 12. BACKLOG AND VOLATILITY ANALYSIS
# --------------------------------------------------

st.subheader("Backlog and Care Load Volatility")

backlog_col1, backlog_col2 = st.columns(2)

with backlog_col1:
    fig_backlog = px.line(
        filtered_df,
        x="Date",
        y="Backlog Accumulation Rate",
        markers=True,
        title="7-Day Observed Backlog Accumulation"
    )

    fig_backlog.add_hline(
        y=0,
        line_dash="dash",
        line_color="black"
    )

    st.plotly_chart(fig_backlog, use_container_width=True)

with backlog_col2:
    fig_volatility = px.line(
        filtered_df,
        x="Date",
        y="Care Load Volatility Index",
        markers=True,
        title="Care Load Volatility Index"
    )

    st.plotly_chart(fig_volatility, use_container_width=True)


# --------------------------------------------------
# 13. HIGH WORKLOAD PERIODS
# --------------------------------------------------

st.subheader("High Workload Period Identification")

threshold = filtered_df[
    "Total Children Under Care"
].quantile(0.90)

high_load = filtered_df[
    filtered_df["Total Children Under Care"] >= threshold
].sort_values(
    "Total Children Under Care",
    ascending=False
)

st.write(
    f"90th percentile workload threshold: **{threshold:,.0f} children**"
)

st.write(
    f"Number of observations at or above this threshold: "
    f"**{len(high_load)}**"
)

st.dataframe(
    high_load[
        [
            "Date",
            "Children in CBP custody",
            "Children in HHS Care",
            "Total Children Under Care"
        ]
    ].head(15),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "The 90th percentile identifies unusually high observed workload. "
    "It is not an official facility capacity or overcrowding threshold."
)


# --------------------------------------------------
# 14. FORECASTING SECTION
# --------------------------------------------------

st.divider()

st.subheader("🔮 Future System Load Forecast")

if forecast is not None and not forecast.empty:

    st.markdown(
        "The following chart displays the six-month forecast "
        "generated by the forecasting model."
    )

    historical_monthly = (
        df.set_index("Date")["Total Children Under Care"]
        .resample("MS")
        .mean()
        .dropna()
        .reset_index()
    )

    fig_forecast = go.Figure()

    fig_forecast.add_trace(
        go.Scatter(
            x=historical_monthly["Date"],
            y=historical_monthly["Total Children Under Care"],
            mode="lines+markers",
            name="Historical Workload"
        )
    )

    fig_forecast.add_trace(
        go.Scatter(
            x=forecast["Date"],
            y=forecast["Forecasted_System_Load"],
            mode="lines+markers",
            name="Forecasted Workload",
            line=dict(dash="dash")
        )
    )

    fig_forecast.update_layout(
        title="Historical vs Six-Month Forecast",
        xaxis_title="Month",
        yaxis_title="Average Number of Children",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_forecast,
        use_container_width=True
    )

    st.write("Forecast Results")

    st.dataframe(
        forecast[["Date", "Forecasted_System_Load"]],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Forecast CSV",
        data=forecast.to_csv(index=False).encode("utf-8"),
        file_name="UAC_Forecast_Results.csv",
        mime="text/csv"
    )

else:
    st.warning(
        "Forecast data is unavailable. "
        "Check that UAC_Six_Month_Forecast.csv exists and "
        "contains Date and Forecasted_System_Load columns."
    )

    if forecast_error:
        st.caption(f"Details: {forecast_error}")


# --------------------------------------------------
# 15. DOWNLOAD FILTERED DATA
# --------------------------------------------------

st.divider()

st.subheader("Download Analytical Data")

download_columns = [
    "Date",
    "Children apprehended and placed in CBP custody*",
    "Children in CBP custody",
    "Children transferred out of CBP custody",
    "Children in HHS Care",
    "Children discharged from HHS Care",
    "Total Children Under Care",
    "Net Intake Pressure",
    "Care Load Volatility Index",
    "Backlog Accumulation Rate",
    "Discharge Offset Ratio (%)"
]

csv_data = filtered_df[download_columns].to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Dataset",
    data=csv_data,
    file_name="UAC_Filtered_Analytics.csv",
    mime="text/csv"
)


# --------------------------------------------------
# 16. DATA SUMMARY
# --------------------------------------------------

with st.expander("View Dataset Summary"):

    st.write("Filtered Dataset")
    st.dataframe(
        filtered_df[download_columns],
        use_container_width=True,
        hide_index=True
    )

    st.write("Descriptive Statistics")
    st.dataframe(
        filtered_df[
            [
                "Children in CBP custody",
                "Children in HHS Care",
                "Total Children Under Care",
                "Net Intake Pressure"
            ]
        ].describe(),
        use_container_width=True
    )


# --------------------------------------------------
# 17. PROJECT INSIGHTS AND LIMITATIONS
# --------------------------------------------------

st.divider()

st.subheader("Project Insights and Interpretation")

st.markdown(
    """
    - Total system load combines children in CBP custody and HHS care.
    - Positive net HHS intake means transfers exceeded discharges
      in the reported observations.
    - Negative net HHS intake means discharges exceeded transfers.
    - The 90th percentile is used to identify unusually high
      observed workload.
    - Forecast values are estimates based on historical observations.
    """
)

st.warning(
    """
    **Important analytical limitations**

    1. Missing reporting dates are not treated as zero.
    2. High workload does not automatically indicate overcrowding.
       Official facility capacity data is needed to calculate occupancy.
    3. Transfers and discharges are flows, while CBP custody and
       HHS care are point-in-time counts.
    4. The substantial decline in recorded workload in 2025 requires
       further investigation before it can be interpreted as an
       operational improvement.
    5. Forecasts are exploratory and should not be used alone for
       operational or resource-allocation decisions.
    """
)

# --------------------------------------------------
# 18. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "UAC System Capacity & Care Load Analytics | "
    "Data Analytics Project | Unified Mentor"
)

st.caption(
    "Developed using Python, Pandas, Plotly and Streamlit."
)

