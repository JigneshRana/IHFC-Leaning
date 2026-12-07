"""Capstone 3: Restaurant Sales Forecasting — interactive dashboard (Streamlit)."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="Restaurant Sales Forecasting", page_icon="📈", layout="wide")


@st.cache_data
def load():
    items = pd.read_csv(ASSETS / "items.csv")
    sales = pd.read_csv(ASSETS / "sales_nonzero.csv.gz", parse_dates=["date"]).merge(items, on="item_id")
    fc = pd.read_csv(ASSETS / "forecast_next_year.csv", parse_dates=["date"])
    fc_rev = pd.read_csv(ASSETS / "forecast_next_year_revenue.csv", index_col=0, parse_dates=True)
    rmse = pd.read_csv(ASSETS / "rmse_comparison.csv", index_col=0)
    return items, sales, fc, fc_rev, rmse


items, sales, fc, fc_rev, rmse = load()
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.title("📈 Restaurant Sales Forecasting")
st.caption("IHFC AIML Capstone 3 · 6 restaurants · 100 menu items · 2019-01-01 → 2021-12-31 · "
           "forecast for 2022 with a Random Forest + linear trend model")

# ---------------- sidebar filters ----------------
with st.sidebar:
    st.header("Filters")
    stores = sorted(items.store_name.unique())
    chosen = st.multiselect("Restaurants", stores, default=stores)
    d0, d1 = sales.date.min().date(), sales.date.max().date()
    rng = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    st.markdown("---")
    st.markdown("[Source code & notebooks](https://github.com/JigneshRana/IHFC-Leaning/tree/Master/Capstone/"
                "Capstone3_Sales_Forecasting)")

if not chosen:
    st.warning("Pick at least one restaurant.")
    st.stop()
start, end = (rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (d0, d1))
f = sales[sales.store_name.isin(chosen) & sales.date.between(pd.Timestamp(start), pd.Timestamp(end))]
if f.empty:
    st.warning("No sales for this selection.")
    st.stop()
days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1

k1, k2, k3, k4 = st.columns(4)
k1.metric("Items sold", f"{f.item_count.sum():,.0f}")
k2.metric("Revenue", f"{f.sales_amount.sum():,.0f}")
k3.metric("Items per day", f"{f.item_count.sum() / days:,.0f}")
k4.metric("Revenue per day", f"{f.sales_amount.sum() / days:,.0f}")

tab_trend, tab_pat, tab_store, tab_item, tab_fc = st.tabs(
    ["Trend", "Weekday / month / quarter", "Restaurants", "Items", "2022 forecast"])

with tab_trend:
    metric = st.radio("Measure", ["item_count", "sales_amount"], horizontal=True,
                      format_func=lambda m: "Items sold" if m == "item_count" else "Revenue")
    daily = f.groupby("date")[metric].sum().asfreq("D", fill_value=0).to_frame("daily")
    daily["28-day average"] = daily["daily"].rolling(28, min_periods=1).mean()
    fig = px.line(daily, y=["daily", "28-day average"], labels={"value": "", "date": ""})
    fig.update_traces(selector=dict(name="daily"), line=dict(width=0.8), opacity=0.5)
    st.plotly_chart(fig, width="stretch")
    yearly = f.groupby(f.date.dt.year)[["item_count", "sales_amount"]].sum()
    yearly["items growth %"] = (yearly.item_count.pct_change() * 100).round(1)
    yearly["revenue growth %"] = (yearly.sales_amount.pct_change() * 100).round(1)
    st.dataframe(yearly.rename_axis("year").style.format({"item_count": "{:,.0f}", "sales_amount": "{:,.0f}",
                                                          "items growth %": "{:+.1f}", "revenue growth %": "{:+.1f}"},
                                                         na_rep="–"), width="stretch")
    st.info("Sales follow a strong **weekly rhythm** on top of a **yearly season**, and grow every year "
            "(+9.0% items in 2020, +7.0% in 2021).")

with tab_pat:
    per_day = f.groupby("date").item_count.sum().asfreq("D", fill_value=0)
    c1, c2, c3 = st.columns(3)
    wd = per_day.groupby(per_day.index.day_name()).mean().reindex(WEEKDAYS)
    c1.plotly_chart(px.bar(wd, title="Average items per day, by weekday", labels={"value": "", "index": ""})
                    .update_layout(showlegend=False), width="stretch")
    mo = per_day.groupby(per_day.index.month).mean()
    mo.index = [MONTHS[m - 1] for m in mo.index]
    c2.plotly_chart(px.bar(mo, title="Average items per day, by month", labels={"value": "", "index": ""})
                    .update_layout(showlegend=False), width="stretch")
    q = f.groupby([f.date.dt.year.rename("year"), f.date.dt.quarter.rename("quarter")]).item_count.sum().reset_index()
    q["quarter"] = "Q" + q.quarter.astype(str)
    c3.plotly_chart(px.bar(q, x="quarter", y="item_count", color=q.year.astype(str), barmode="group",
                           title="Items per quarter", labels={"item_count": "", "color": "year"}),
                    width="stretch")
    st.info("Friday–Saturday are the busiest days and **Sunday is the weakest** (about half the peak). "
            "Sales peak in **July**, dip in **December**; **Q2** is the strongest quarter every year.")

with tab_store:
    by_store = f.groupby("store_name").agg(items=("item_count", "sum"), revenue=("sales_amount", "sum"))
    by_store["revenue per day"] = by_store.revenue / days
    by_store["share of items %"] = by_store["items"] / by_store["items"].sum() * 100
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(by_store.sort_values("items"), x="items", orientation="h", title="Items sold",
                           labels={"store_name": ""}, log_x=st.toggle("Log scale", True)), width="stretch")
    c2.plotly_chart(px.bar(by_store.sort_values("revenue per day"), x="revenue per day", orientation="h",
                           title="Revenue per day", labels={"store_name": ""}), width="stretch")
    st.dataframe(by_store.sort_values("items", ascending=False).style.format("{:,.1f}"), width="stretch")
    st.info("**Bob's Diner** sells ≈99% of all items and revenue. Among the five small restaurants the volume "
            "leader is *not* the money leader: Fou Cher sells the fewest items but earns the most per day.")

with tab_item:
    top_n = st.slider("Top N items", 5, 30, 10)
    top = (f.groupby(["item_name", "store_name"]).item_count.sum().nlargest(top_n).reset_index())
    st.plotly_chart(px.bar(top.iloc[::-1], x="item_count", y="item_name", color="store_name", orientation="h",
                           title=f"Top {top_n} items by quantity", labels={"item_name": "", "item_count": "items"}),
                    width="stretch")
    st.subheader("Most expensive item per restaurant")
    pricey = items.loc[items.groupby("store_name").price.idxmax(), ["store_name", "item_name", "price", "kcal"]]
    st.dataframe(pricey.sort_values("price", ascending=False), hide_index=True, width="stretch")
    with st.expander("Full menu"):
        st.dataframe(items.drop(columns="store_id"), hide_index=True, width="stretch")

with tab_fc:
    st.subheader("Model comparison (test set = last 6 months of 2021)")
    st.dataframe(rmse.rename_axis("model").style.format("{:.2f}").highlight_min(subset=["RMSE"], color="#c7f0d0"),
                 width="stretch")
    st.caption("Plain trees cannot extrapolate growth, so they forecast 2022 flat. The chosen model fits a "
               "log-linear trend and lets a Random Forest model the weekly/seasonal shape around it.")
    hist = sales.groupby("date").item_count.sum().asfreq("D", fill_value=0)
    # 7-day averages; the forecast's average continues from the last 6 days of history (no edge spike)
    tail = hist.iloc[-6:]
    smooth = lambda s: pd.concat([tail, s.set_axis(fc.date)]).rolling(7).mean().iloc[6:]
    width = (fc.upper_95 - fc.lower_95).mean() / 2
    fc_s = smooth(fc.forecast_items)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.rolling(7).mean(), name="actual (7-day avg)", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=fc_s.index, y=fc_s + width, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc_s.index, y=fc_s - width, fill="tonexty", line=dict(width=0),
                             name="± daily 95% interval", fillcolor="rgba(255,127,14,0.2)"))
    fig.add_trace(go.Scatter(x=fc_s.index, y=fc_s, name="2022 forecast (7-day avg)", line=dict(color="#ff7f0e", width=2)))
    fig.update_layout(title="Daily items sold (all restaurants): history and 2022 forecast", height=450)
    st.plotly_chart(fig, width="stretch")
    last = hist[hist.index.year == 2021].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("2022 forecast: items", f"{fc.forecast_items.sum():,.0f}", f"{fc.forecast_items.sum() / last - 1:+.1%} vs 2021")
    rev21 = sales[sales.date.dt.year == 2021].sales_amount.sum()
    c2.metric("2022 forecast: revenue", f"{fc_rev.forecast_revenue.sum():,.0f}",
              f"{fc_rev.forecast_revenue.sum() / rev21 - 1:+.1%} vs 2021")
    c3.metric("Test RMSE (chosen model)", f"{rmse.RMSE.min():.1f} items/day", f"{rmse.iloc[0, 2]:.1f}% of daily avg",
              delta_color="off")
    month = st.selectbox("Look at one month of 2022", MONTHS, index=6)
    m = fc[fc.date.dt.month == MONTHS.index(month) + 1]
    st.dataframe(m.assign(date=m.date.dt.date), hide_index=True, width="stretch")
    st.download_button("Download the full 2022 forecast (CSV)", fc.to_csv(index=False), "forecast_2022.csv")
