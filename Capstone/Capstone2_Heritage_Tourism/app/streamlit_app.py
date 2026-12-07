"""Capstone 2: Preserving Heritage — structure classifier + Indonesian tourism explorer & recommender (Streamlit)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
P1_OUT = HERE.parent / "part1_structure_classification" / "outputs"
P2_OUT = HERE.parent / "part2_tourism_recommender" / "outputs"
st.set_page_config(page_title="Preserving Heritage with AI", page_icon="🏛️", layout="wide")

st.title("🏛️ Preserving Heritage: Enhancing Tourism with AI")
st.caption("IHFC AIML Capstone 2 · Part 1: what type of historical structure is in this photo? · "
           "Part 2: who are Indonesia's tourists, and which places should they visit next?")

with st.sidebar:
    st.markdown("**Part 1** – ResNet50 transfer learning, 10 structure types, **92.9 %** test accuracy\n\n"
                "**Part 2** – 300 tourists, 437 places, ~10 k ratings in 5 cities; item-based collaborative filtering")
    st.markdown("[Source code & notebooks](https://github.com/JigneshRana/IHFC-Leaning/tree/Master/Capstone/"
                "Capstone2_Heritage_Tourism)")

tab_cls, tab_eda, tab_rec = st.tabs(["🔍 Structure classifier", "📊 Tourism explorer", "🧭 Place recommender"])

# ====================================================================== Part 1
@st.cache_resource(show_spinner="Loading ResNet50 (first run downloads ~95 MB of ImageNet weights)…")
def load_model():
    import tensorflow as tf
    info = json.loads((ASSETS / "model_info.json").read_text())
    base = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", pooling="avg",
                                          input_shape=tuple(info["img_size"]) + (3,))
    head = tf.keras.models.load_model(ASSETS / "resnet50_head.keras")
    return tf, base, head, info


def predict(img: Image.Image):
    tf, base, head, info = load_model()
    x = np.asarray(img.convert("RGB").resize(tuple(info["img_size"]), Image.BILINEAR), dtype="float32")[None]
    feats = base(tf.keras.applications.resnet50.preprocess_input(x), training=False)
    probs = head(feats, training=False).numpy()[0]
    return pd.Series(probs, index=info["class_names"]).sort_values(ascending=False)


with tab_cls:
    left, right = st.columns([1, 1.3])
    with left:
        src = st.radio("Image source", ["Sample from the test set", "Upload your own"], horizontal=True)
        img = None
        if src.startswith("Sample"):
            samples = sorted(p.stem for p in (ASSETS / "samples").glob("*.jpg"))
            pick = st.selectbox("Sample (true class)", samples, index=samples.index("gargoyle") if "gargoyle" in samples else 0)
            img = Image.open(ASSETS / "samples" / f"{pick}.jpg")
        else:
            up = st.file_uploader("Photo of a historical structure", type=["jpg", "jpeg", "png", "webp", "bmp"])
            if up:
                img = Image.open(up)
        if img is not None:
            st.image(img, width="stretch")
    with right:
        if img is not None:
            probs = predict(img)
            st.success(f"Prediction: **{probs.index[0]}** ({probs.iloc[0]:.1%})")
            fig = px.bar(probs.iloc[::-1] * 100, orientation="h", labels={"value": "probability %", "index": ""})
            fig.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig, width="stretch")
        st.caption("Classes: altar, apse, bell tower, column, dome (inner), dome (outer), flying buttress, "
                   "gargoyle, stained glass, vault. Pictures of anything else are still forced into one of them.")

    st.divider()
    st.subheader("How the model was built and how well it does")
    c1, c2 = st.columns(2)
    c1.markdown("""
| Step | Result |
|---|---|
| Data | 10 classes, 10,235 training (80/20 train/val) + 1,473 test images |
| Backbones (3 epochs) | **ResNet50 95.2 %**, MobileNetV2 93.2 %, VGG16 93.0 % |
| Head | GAP → Dense 256 → Dropout 0.4 → Dense 128 → Dropout 0.2 → softmax |
| Callbacks | custom `StopAtValAccuracy` + EarlyStopping |
| Test accuracy | **92.9 %** (no aug.) / **92.8 %** (with aug.) · macro F1 0.91 |
| Hardest class | apse (recall 0.70), confused with bell tower / dome (outer) |
""")
    for name, col in [("accuracy_loss_curves.png", c2)]:
        if (P1_OUT / name).exists():
            col.image(str(P1_OUT / name), width="stretch")
    with st.expander("Confusion matrix and classification report"):
        a, b = st.columns(2)
        if (P1_OUT / "confusion_matrix.png").exists():
            a.image(str(P1_OUT / "confusion_matrix.png"), width="stretch")
        if (P1_OUT / "classification_report.txt").exists():
            b.code((P1_OUT / "classification_report.txt").read_text())
    _info = json.loads((ASSETS / "model_info.json").read_text())
    st.caption(f"The notebook results above come from the Colab run. This app loads a frozen ImageNet ResNet50 plus a "
               f"classification head retrained the same way (no augmentation) on CPU: "
               f"{_info['val_accuracy']:.1%} validation / {_info['test_accuracy']:.1%} test accuracy.")

# ====================================================================== Part 2
@st.cache_data
def load_tourism():
    places = pd.read_csv(ASSETS / "places_clean.csv")
    users = pd.read_csv(ASSETS / "users_clean.csv")
    ratings = pd.read_csv(ASSETS / "ratings_clean.csv")
    master = ratings.merge(places, on="Place_Id").merge(users, on="User_Id")
    return places, users, ratings, master


places, users, ratings, master = load_tourism()

with tab_eda:
    cities = sorted(places.City.unique())
    cats = sorted(places.Category.unique())
    f1, f2 = st.columns(2)
    sel_city = f1.multiselect("Cities", cities, default=cities)
    sel_cat = f2.multiselect("Categories", cats, default=cats)
    p = places[places.City.isin(sel_city) & places.Category.isin(sel_cat)]
    m = master[master.City.isin(sel_city) & master.Category.isin(sel_cat)]
    k = st.columns(4)
    k[0].metric("Places", len(p))
    k[1].metric("Ratings", f"{len(m):,}")
    k[2].metric("Avg user rating", f"{m.Place_Ratings.mean():.2f}" if len(m) else "–")
    k[3].metric("Free entry", f"{(p.Price == 0).mean():.0%}" if len(p) else "–")

    a, b = st.columns(2)
    a.plotly_chart(px.histogram(users, x="Age", nbins=23, title="Tourist age (all 300 users)"), width="stretch")
    origin = users.Province.value_counts().head(10).iloc[::-1]
    b.plotly_chart(px.bar(origin, orientation="h", title="Where tourists come from (province)",
                          labels={"value": "users", "Province": ""}).update_layout(showlegend=False), width="stretch")
    heat = p.pivot_table(index="City", columns="Category", values="Place_Id", aggfunc="count", fill_value=0)
    a.plotly_chart(px.imshow(heat, text_auto=True, color_continuous_scale="Blues",
                             title="Places per city and category"), width="stretch")
    by_cat = m.groupby("Category").agg(avg_rating=("Place_Ratings", "mean"), n_ratings=("Place_Ratings", "count"))
    b.plotly_chart(px.scatter(by_cat.reset_index(), x="n_ratings", y="avg_rating", text="Category", size="n_ratings",
                              title="Which categories users like (avg rating vs. number of ratings)"),
                   width="stretch")

    st.subheader("Most loved places")
    min_n = st.slider("Minimum number of ratings", 1, 40, 19)
    loved = (m.groupby(["Place_Name", "City", "Category"]).Place_Ratings.agg(avg_rating="mean", n_ratings="count")
             .query("n_ratings >= @min_n").sort_values("avg_rating", ascending=False).head(15).round(2).reset_index())
    st.dataframe(loved, hide_index=True, width="stretch")
    if len(p):
        st.map(p.rename(columns={"Lat": "lat", "Long": "lon"})[["lat", "lon"]], size=40)
    st.info("Tourists are 18–40 (median 29), mostly from West Java. Bandung and Semarang lean to nature, "
            "Jakarta and Surabaya to culture/history, Yogyakarta to parks and beaches. **Yogyakarta** suits nature "
            "lovers best; **Taman Hiburan** (recreation parks) is the best-liked category.")


@st.cache_data
def similarity(master: pd.DataFrame):
    from sklearn.metrics.pairwise import cosine_similarity
    matrix = master.pivot_table(index="User_Id", columns="Place_Name", values="Place_Ratings")
    centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0)
    sim = pd.DataFrame(cosine_similarity(centered.T), index=matrix.columns, columns=matrix.columns)
    return sim, matrix.notna().sum()


with tab_rec:
    sim, n_raters = similarity(master)
    info = places.drop_duplicates("Place_Name").set_index("Place_Name")[["City", "Category", "Price", "Rating"]]
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    names = sorted(sim.index)
    place = c1.selectbox("I liked…", names, index=names.index("Monumen Nasional") if "Monumen Nasional" in names else 0)
    n = c2.slider("How many", 3, 15, 5)
    min_r = c3.slider("Min. raters", 1, 40, 5)
    same_city = c4.toggle("Same city only", False)
    s = info.loc[place]
    st.caption(f"**{place}** · {s.City} · {s.Category} · entry {s.Price:,.0f} IDR · listed rating {s.Rating}")
    scores = sim[place].drop(place)
    scores = scores[n_raters[scores.index] >= min_r]
    if same_city:
        scores = scores[info.loc[scores.index, "City"] == s.City]
    rec = (scores.sort_values(ascending=False).head(n).rename("similarity").to_frame()
           .join(info).join(n_raters.rename("raters")).round(3).rename_axis("Recommended place").reset_index())
    st.dataframe(rec, hide_index=True, width="stretch")
    st.markdown("**How it works:** user × place rating matrix → subtract each user's mean rating → cosine similarity "
                "between places → places rated alike by the same tourists are recommended together.")
    st.warning("Honest note: in a leak-free hold-out test the recommender finds a hidden liked place in its top 20 only "
               "slightly more often than random (0.06 vs 0.04). The ratings look synthetic, so there is little taste "
               "signal; the method itself is correct and would improve with real visit data.")
