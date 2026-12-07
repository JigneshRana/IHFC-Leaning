"""Capstone 1: Autonomous Driving — YOLO vehicle detector + Tesla fatal-crash / Autopilot dashboard (Streamlit)."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
A_OUT = HERE.parent / "part_a_vehicle_detection" / "outputs"
st.set_page_config(page_title="Autonomous Driving Capstone", page_icon="🚗", layout="wide")

st.title("🚗 Autonomous Driving: Vehicle Detection & Tesla Autopilot Safety")
st.caption("IHFC AIML Capstone 1 · Part 1: a YOLOv8s detector that classifies and localises 11 vehicle types · "
           "Part 2: analysis of 294 fatal Tesla crashes (2013–2023) and the role of Autopilot")
with st.sidebar:
    st.markdown("**Part 1** – YOLOv8s, 5,626 images, test **mAP@0.5 0.655**, ≈18 ms/image on a T4\n\n"
                "**Part 2** – 294 fatal events, 353 deaths; Autopilot verified in 16 events")
    st.markdown("[Source code & notebooks](https://github.com/JigneshRana/IHFC-Leaning/tree/Master/Capstone/"
                "Capstone1_Autonomous_Driving)")

tab_det, tab_tesla = st.tabs(["🚙 Vehicle detector", "⚠️ Tesla deaths & Autopilot"])

# ====================================================================== Part 1
@st.cache_resource(show_spinner="Loading YOLOv8s weights…")
def load_model():
    from ultralytics import YOLO
    return YOLO(str(ASSETS / "yolov8s_vehicles_best.pt"))


with tab_det:
    left, right = st.columns([1, 1.6])
    with left:
        src = st.radio("Image source", ["Sample road image", "Upload your own"], horizontal=True)
        img = None
        if src.startswith("Sample"):
            samples = sorted(p.name for p in (ASSETS / "samples").glob("*.jpg"))
            img = Image.open(ASSETS / "samples" / st.selectbox("Sample", samples)).convert("RGB")
        else:
            up = st.file_uploader("Road / traffic photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
            if up:
                img = Image.open(up).convert("RGB")
        conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
        iou = st.slider("NMS IoU threshold", 0.3, 0.9, 0.7, 0.05)
    with right:
        if img is not None:
            model = load_model()
            res = model.predict(img, conf=conf, iou=iou, imgsz=640, device="cpu", verbose=False)[0]
            st.image(res.plot()[:, :, ::-1], caption=f"{len(res.boxes)} vehicles detected "
                     f"({sum(res.speed.values()):.0f} ms on this CPU)", width="stretch")
            if len(res.boxes):
                det = pd.DataFrame({"class": [res.names[int(c)] for c in res.boxes.cls],
                                    "confidence": res.boxes.conf.numpy().round(3)})
                xyxy = res.boxes.xyxy.numpy().round(0).astype(int)
                det[["x1", "y1", "x2", "y2"]] = xyxy
                with left:
                    st.dataframe(det["class"].value_counts().rename("count"), width="stretch")
                with st.expander("All detections (boxes in pixels)"):
                    st.dataframe(det.sort_values("confidence", ascending=False), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Model selection and test results")
    c1, c2 = st.columns(2)
    if (A_OUT / "architecture_comparison.csv").exists():
        c1.markdown("**Architecture comparison** (5 epochs each, validation set)")
        c1.dataframe(pd.read_csv(A_OUT / "architecture_comparison.csv"), hide_index=True, width="stretch")
    if (A_OUT / "test_metrics.json").exists():
        tm = json.loads((A_OUT / "test_metrics.json").read_text())
        flat = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
        c1.markdown("**Test set (563 images)**")
        c1.dataframe(pd.Series(flat, name="value").round(3), width="stretch")
    if (A_OUT / "test_metrics_per_class.csv").exists():
        pc = pd.read_csv(A_OUT / "test_metrics_per_class.csv")
        c2.plotly_chart(px.bar(pc.sort_values("AP@0.5"), x="AP@0.5", y="class", orientation="h",
                               hover_data=["precision", "recall", "test boxes", "train boxes"],
                               title="Average precision per class (test)"), width="stretch")
    with st.expander("Training curves and confusion matrix"):
        a, b = st.columns(2)
        for name, col in [("training_curves.png", a), ("confusion_matrix_test.png", b)]:
            if (A_OUT / name).exists():
                col.image(str(A_OUT / name), width="stretch")
    st.caption("Large, common vehicles (articulated trucks, buses, cars, pickups) are detected very well. "
               "Rare or vague classes (non-motorized vehicle, the catch-all 'motorized vehicle') are weak: "
               "few training boxes, and many vehicles are tiny.")

# ====================================================================== Part 2
@st.cache_data
def load_tesla():
    df = pd.read_csv(ASSETS / "tesla_deaths_clean.csv", parse_dates=["Date"])
    df["Weekday"] = df.Date.dt.day_name()
    return df


with tab_tesla:
    df = load_tesla()
    f1, f2, f3 = st.columns(3)
    y0, y1 = int(df.Year.min()), int(df.Year.max())
    years = f1.slider("Years", y0, y1, (y0, y1))
    countries = sorted(df.Country.dropna().unique())
    sel_c = f2.multiselect("Countries (empty = all)", countries)
    ap = f3.selectbox("Autopilot", ["All events", "Autopilot claimed", "Autopilot verified"])
    d = df[df.Year.between(*years)]
    if sel_c:
        d = d[d.Country.isin(sel_c)]
    if ap == "Autopilot claimed":
        d = d[d["Autopilot claimed"] > 0]
    elif ap == "Autopilot verified":
        d = d[d["Verified AP deaths"] > 0]
    if d.empty:
        st.warning("No events for this selection.")
        st.stop()

    k = st.columns(5)
    k[0].metric("Fatal events", len(d))
    k[1].metric("Deaths", int(d.Deaths.sum()))
    k[2].metric("Tesla driver died", f"{(d['Tesla driver'] > 0).mean():.0%}")
    k[3].metric("Cyclist / pedestrian died", f"{(d['Cyclists/ Peds'] > 0).mean():.0%}")
    k[4].metric("Autopilot claimed / verified", f"{(d['Autopilot claimed'] > 0).sum()} / {(d['Verified AP deaths'] > 0).sum()}")

    a, b = st.columns(2)
    a.plotly_chart(px.bar(d.groupby("Year").size().rename("events"), title="Fatal events per year",
                          labels={"value": "events"}).update_layout(showlegend=False), width="stretch")
    groups = d.groupby("Year")[["Tesla driver", "Tesla occupant", "Other vehicle", "Cyclists/ Peds"]].sum()
    b.plotly_chart(px.bar(groups, title="Who died, per year", labels={"value": "deaths", "variable": ""}),
                   width="stretch")
    wd = d.Weekday.value_counts().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    a.plotly_chart(px.bar(wd, title="Events by day of week", labels={"value": "events", "Weekday": ""})
                   .update_layout(showlegend=False), width="stretch")
    top = d.Country.value_counts().head(10).iloc[::-1]
    b.plotly_chart(px.bar(top, orientation="h", title="Events by country (top 10)", labels={"value": "events", "Country": ""})
                   .update_layout(showlegend=False), width="stretch")
    us = d[d.Country == "USA"].State.value_counts().head(10).iloc[::-1]
    if len(us):
        a.plotly_chart(px.bar(us, orientation="h", title="US events by state (top 10)", labels={"value": "events", "State": ""})
                       .update_layout(showlegend=False), width="stretch")
    models = d.Model.fillna("Unknown").value_counts()
    b.plotly_chart(px.pie(values=models.values, names=models.index, title="Tesla model involved", hole=0.4), width="stretch")

    st.subheader("Events where Autopilot use was verified")
    v = d[d["Verified AP deaths"] > 0][["Date", "Country", "State", "Model", "Deaths", "Description"]]
    if len(v):
        st.dataframe(v.assign(Date=v.Date.dt.date).sort_values("Date"), hide_index=True, width="stretch")
    else:
        st.caption("None in this selection.")
    with st.expander("All events in the selection"):
        st.dataframe(d.assign(Date=d.Date.dt.date).drop(columns="Weekday"), hide_index=True, width="stretch")
    st.info("Fatal events rise with fleet growth (5 in 2015 → 93 in 2022). 73 % are in the USA, and 42 % of US events "
            "in California. Autopilot was **claimed in 35 events (12 %)** but **verified in only 16 (19 of 353 deaths)**. "
            "Verified cases often involve hitting stationary trucks/barriers or motorcyclists/pedestrians. "
            "This is a crowd-sourced list with no miles-driven data, so it cannot show whether Autopilot is safer or "
            "riskier than human driving.")
