import ast
import re
import sqlite3
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Zomato Restaurant Discovery & Growth",
    page_icon="🍽️",
    layout="wide",
)

st.title("🍽️ Zomato Restaurant Discovery & Growth Analysis")
st.caption(
    "End-to-end analysis of restaurant listings, online-order adoption, "
    "customer reviews, sentiment and potential outlet churn."
)

# ---------------------------- Data preparation ---------------------------- #

RENAME_MAP = {
    "approx_cost(for two people)": "approx_cost",
    "listed_in(type)": "listed_in_type",
    "listed_in(city)": "listed_in_city",
}

TEXT_FILL = {
    "phone": "Not Available",
    "location": "Unknown",
    "rest_type": "Unknown",
    "dish_liked": "Not Available",
    "cuisines": "Unknown",
}


def clean_review_list(value):
    """Parse the notebook's nested review tuples into plain review strings."""
    try:
        items = ast.literal_eval(value) if isinstance(value, str) else value
    except (ValueError, SyntaxError, TypeError):
        return None

    if not isinstance(items, (list, tuple)):
        return None

    texts = []
    for item in items:
        if isinstance(item, (list, tuple)):
            review_text = item[1] if len(item) > 1 else ""
        else:
            review_text = str(item)

        review_text = re.sub(r"^\s*RATED\s*", "", str(review_text), flags=re.I)
        review_text = re.sub(r"\s+", " ", review_text).strip()
        if review_text:
            texts.append(review_text)

    return texts if texts else None


def read_csv_with_fallback(csv_bytes):
    """Read CSV bytes while handling common UTF-8 and Windows encodings."""
    from io import BytesIO

    last_error = None
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(BytesIO(csv_bytes), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc

    # latin1 maps every byte, so this is only a defensive fallback.
    raise ValueError(f"Could not decode the CSV file: {last_error}")


@st.cache_data(show_spinner="Cleaning and preparing restaurant data...")
def prepare_data(file_bytes):
    from io import BytesIO
    import zipfile

    # ZIP files start with the four-byte signature PK\x03\x04.
    if file_bytes[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(BytesIO(file_bytes)) as archive:
                csv_files = [
                    name for name in archive.namelist()
                    if name.lower().endswith(".csv")
                    and not name.startswith("__MACOSX/")
                ]
                if not csv_files:
                    raise ValueError("No CSV file was found inside the uploaded ZIP.")

                # Prefer the largest CSV if the ZIP contains multiple CSV files.
                selected_csv = max(
                    csv_files,
                    key=lambda name: archive.getinfo(name).file_size,
                )
                with archive.open(selected_csv) as csv_file:
                    csv_bytes = csv_file.read()
        except zipfile.BadZipFile as exc:
            raise ValueError("The uploaded ZIP file is invalid or corrupted.") from exc

        raw = read_csv_with_fallback(csv_bytes)
    else:
        raw = read_csv_with_fallback(file_bytes)
    raw.columns = raw.columns.str.strip()
    original_rows = len(raw)

    required = {"name", "address", "votes", "online_order", "reviews_list"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(
            "The uploaded CSV is missing required columns: " + ", ".join(sorted(missing))
        )

    # Capture conflicting listing statuses before deduplication.
    raw["online_order_conflict"] = (
        raw.groupby(["name", "address"], dropna=False)["online_order"]
        .transform("nunique")
        .gt(1)
    )

    raw["votes"] = pd.to_numeric(raw["votes"], errors="coerce").fillna(0)
    repeated_entries = raw.duplicated(subset=["name", "address"]).sum()

    df = (
        raw.sort_values("votes", ascending=False)
        .drop_duplicates(subset=["name", "address"], keep="first")
        .reset_index(drop=True)
        .copy()
    )

    df = df.rename(columns=RENAME_MAP)

    if "rate" not in df:
        df["rate"] = np.nan
    df["rate_missing"] = (
        df["rate"].isna()
        | df["rate"].astype(str).str.strip().isin(["NEW", "-", "nan", ""])
    ).astype(int)
    df["rate"] = (
        df["rate"].astype(str)
        .str.replace("/5", "", regex=False)
        .str.strip()
    )
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

    if "approx_cost" in df:
        df["approx_cost"] = pd.to_numeric(
            df["approx_cost"].astype(str)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce",
        )
    else:
        df["approx_cost"] = np.nan

    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0)

    for col in ["online_order", "book_table"]:
        if col not in df:
            df[col] = "No"
        df[col] = df[col].fillna("No").astype(str).str.strip().str.title()
        df[col] = df[col].replace({"Nan": "No", "": "No"})

    # Preserve the notebook's median imputation approach.
    rate_median = df["rate"].median()
    cost_median = df["approx_cost"].median()
    df["rate"] = df["rate"].fillna(rate_median if pd.notna(rate_median) else 0)
    df["approx_cost"] = df["approx_cost"].fillna(
        cost_median if pd.notna(cost_median) else 0
    )

    for col, default in TEXT_FILL.items():
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)

    for col in ["reviews_list", "menu_item"]:
        if col not in df:
            df[col] = "[]"
        df[col] = df[col].fillna("[]").astype(str)

    df["rest_type"] = df["rest_type"].apply(
        lambda x: ", ".join(sorted(part.strip() for part in x.split(",")))
        if x != "Unknown" else "Unknown"
    )

    df_rev = df[
        ~df["reviews_list"].astype(str).str.strip().isin(["[]", "", "nan", "None"])
    ].copy()
    df_rev["reviews_list"] = df_rev["reviews_list"].apply(clean_review_list)
    df_rev = df_rev.dropna(subset=["reviews_list"]).reset_index(drop=True)

    # Review-level table used by word frequency, bigrams, LDA and VADER.
    reviews = (
        df_rev[
            ["name", "address", "location", "rate", "votes", "rate_missing", "reviews_list"]
        ]
        .explode("reviews_list")
        .rename(columns={"reviews_list": "review"})
        .dropna(subset=["review"])
        .reset_index(drop=True)
    )
    reviews["clean"] = (
        reviews["review"].astype(str).str.lower()
        .str.replace(r"[^a-z\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    reviews = reviews[reviews["clean"].str.len() > 0].reset_index(drop=True)

    meta = {
        "original_rows": original_rows,
        "repeated_entries": int(repeated_entries),
        "unique_restaurants": len(df),
        "conflict_rows": int(df["online_order_conflict"].sum()),
    }
    return df, df_rev, reviews, meta


def run_sql(df, query):
    connection = sqlite3.connect(":memory:")
    try:
        df.to_sql("zomato", connection, index=False, if_exists="replace")
        return pd.read_sql_query(query, connection)
    finally:
        connection.close()


def make_reviews_only(df_rev):
    output = df_rev.copy()
    output["reviews_list"] = output["reviews_list"].apply(
        lambda items: str(items) if isinstance(items, list) else "[]"
    )
    return output


# ------------------------------- Sidebar ---------------------------------- #

with st.sidebar:
    st.header("📂 Dataset")
    uploaded = st.file_uploader(
        "Upload the original Zomato CSV or ZIP",
        type=["csv", "zip"],
        help="Upload the original Zomato CSV or a ZIP containing the CSV.",
    )
    st.markdown("---")
    st.markdown("**Expected input:** original Zomato restaurant CSV with columns such as `name`, `address`, `rate`, `votes`, `online_order`, `book_table`, `cuisines` and `reviews_list`.")
    st.caption("The app performs the notebook's cleaning and analysis after upload.")

if uploaded is None:
    st.info("Upload your original Zomato CSV in the sidebar to start the dashboard.")
    st.stop()

try:
    df, df_rev, reviews, meta = prepare_data(uploaded.getvalue())
except Exception as exc:
    st.error(f"Could not process this file: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset contains no restaurant records.")
    st.stop()

# Common data exports for users.
clean_csv = df.to_csv(index=False).encode("utf-8")
reviews_export = make_reviews_only(df_rev).to_csv(index=False).encode("utf-8")

with st.sidebar:
    st.download_button(
        "⬇️ Download cleaned dataset",
        data=clean_csv,
        file_name="zomato_cleaned.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download reviews-only dataset",
        data=reviews_export,
        file_name="zomato_reviews_only.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ------------------------------ KPI overview ------------------------------ #

total = len(df)
yes_count = int((df["online_order"] == "Yes").sum())
no_count = int((df["online_order"] == "No").sum())
yes_pct = yes_count / total * 100 if total else 0
no_pct = no_count / total * 100 if total else 0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Unique outlets", f"{total:,}")
k2.metric("Online ordering: Yes", f"{yes_count:,}", f"{yes_pct:.2f}%")
k3.metric("Online ordering: No", f"{no_count:,}", f"{no_pct:.2f}%")
k4.metric("Restaurants with reviews", f"{len(df_rev):,}")
k5.metric("Individual reviews", f"{len(reviews):,}")

st.caption(
    f"Raw rows: {meta['original_rows']:,} · Repeated name-address entries removed: "
    f"{meta['repeated_entries']:,} · Status-conflict rows after deduplication: "
    f"{meta['conflict_rows']:,}"
)

tab_overview, tab_sql, tab_reviews, tab_churn, tab_data = st.tabs(
    ["📊 Overview", "🧮 SQL Analysis", "💬 Review Analysis", "🚩 Churn Analysis", "🗃️ Data Explorer"]
)

# -------------------------------- Overview --------------------------------- #

with tab_overview:
    st.subheader("Online-order adoption")
    adoption = (
        df["online_order"].value_counts()
        .reindex(["Yes", "No"], fill_value=0)
        .rename_axis("Online ordering")
        .reset_index(name="Outlets")
    )
    adoption["Percentage"] = (adoption["Outlets"] / total * 100).round(2)
    left, right = st.columns([1, 1])
    with left:
        fig = px.pie(
            adoption, names="Online ordering", values="Outlets", hole=0.48,
            title="Online-order availability"
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.dataframe(adoption, use_container_width=True, hide_index=True)
        st.markdown(
            f"**Key observation:** {no_pct:.2f}% of unique outlets have "
            "`online_order = No` in this dataset."
        )

    st.subheader("Restaurant distribution")
    c1, c2 = st.columns(2)
    with c1:
        loc_counts = (
            df[df["location"] != "Unknown"]["location"]
            .value_counts().head(12).rename_axis("Location")
            .reset_index(name="Outlets")
        )
        st.plotly_chart(
            px.bar(loc_counts, x="Outlets", y="Location", orientation="h",
                   title="Top locations by outlet count"),
            use_container_width=True,
        )
    with c2:
        type_counts = (
            df[df["rest_type"] != "Unknown"]["rest_type"]
            .value_counts().head(12).rename_axis("Restaurant type")
            .reset_index(name="Outlets")
        )
        st.plotly_chart(
            px.bar(type_counts, x="Outlets", y="Restaurant type", orientation="h",
                   title="Most common restaurant types"),
            use_container_width=True,
        )

    st.subheader("Rating and cost snapshot")
    c1, c2 = st.columns(2)
    with c1:
        rating_data = df[df["rate_missing"] == 0]
        st.metric("Average listed rating", f"{rating_data['rate'].mean():.2f}/5")
        st.metric("Outlets with missing original ratings", f"{int(df['rate_missing'].sum()):,}")
    with c2:
        st.metric("Median approximate cost for two", f"₹{df['approx_cost'].median():,.0f}")
        st.metric("Total votes", f"{int(df['votes'].sum()):,}")


    st.divider()
    st.subheader("Advanced restaurant insights")

    # Correlation heatmap: use actual observed numerical values.
    heatmap_cols = ["rate", "votes", "approx_cost", "rate_missing"]
    corr_data = df[heatmap_cols].copy()
    corr_matrix = corr_data.corr(numeric_only=True)
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("**Correlation heatmap**")
        fig_corr = px.imshow(
            corr_matrix.round(2),
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation between ratings, votes and cost",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.caption("Correlation indicates association, not causation. Imputed ratings/costs are included; interpret carefully.")

    # Scatter plot: cap points for browser performance while retaining a reproducible sample.
    with h2:
        st.markdown("**Rating vs. votes**")
        scatter_df = df[["rate", "votes", "online_order", "name"]].copy()
        if len(scatter_df) > 10000:
            scatter_df = scatter_df.sample(10000, random_state=42)
        fig_scatter = px.scatter(
            scatter_df,
            x="votes",
            y="rate",
            color="online_order",
            hover_name="name",
            opacity=0.55,
            title="Restaurant ratings vs. customer votes",
            labels={"votes": "Customer votes", "rate": "Rating (out of 5)", "online_order": "Online ordering"},
        )
        fig_scatter.update_xaxes(type="log")
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption("For readability, the scatter plot uses up to 10,000 sampled outlets; the x-axis is logarithmic.")

    # Box plot by common restaurant type.
    st.markdown("**Cost distribution by restaurant type**")
    box_df = df[(df["rest_type"] != "Unknown") & (df["approx_cost"] > 0)].copy()
    common_types = box_df["rest_type"].value_counts().head(10).index
    box_df = box_df[box_df["rest_type"].isin(common_types)]
    fig_box = px.box(
        box_df,
        x="rest_type",
        y="approx_cost",
        points=False,
        title="Approximate cost for two across the 10 most common restaurant types",
        labels={"rest_type": "Restaurant type", "approx_cost": "Approximate cost for two (₹)"},
    )
    fig_box.update_xaxes(tickangle=-35)
    st.plotly_chart(fig_box, use_container_width=True)

    # Location-by-online-order heatmap, using percentage within each location.
    st.markdown("**Location-wise online-order adoption heatmap**")
    location_heat = df[df["location"] != "Unknown"].pivot_table(
        index="location",
        columns="online_order",
        values="name",
        aggfunc="count",
        fill_value=0,
    )
    for status in ["No", "Yes"]:
        if status not in location_heat.columns:
            location_heat[status] = 0
    location_heat["total"] = location_heat["No"] + location_heat["Yes"]
    location_heat = location_heat[location_heat["total"] >= 20].copy()
    location_heat["Online adoption (%)"] = (
        location_heat["Yes"] / location_heat["total"] * 100
    )
    location_heat = location_heat.sort_values("Online adoption (%)")
    if not location_heat.empty:
        heat_values = location_heat[["No", "Yes"]].div(location_heat["total"], axis=0) * 100
        heat_values = heat_values.rename(columns={"No": "No online order (%)", "Yes": "Yes online order (%)"})
        fig_location_heat = px.imshow(
            heat_values.round(1),
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="YlOrRd",
            title="Share of outlets by online-order status in each location",
            labels={"x": "Online-order status", "y": "Location", "color": "Outlets (%)"},
        )
        st.plotly_chart(fig_location_heat, use_container_width=True)
        st.caption("Locations with fewer than 20 outlets are excluded to avoid unstable percentages.")
    else:
        st.info("Not enough location-level records to build this heatmap.")

# ------------------------------- SQL analysis ----------------------------- #

with tab_sql:
    st.subheader("Lowest online-order adoption")
    st.write("The following SQL queries reproduce the notebook's location, restaurant-type and combined breakdowns.")

    q_location = """
    SELECT location, COUNT(*) AS total_outlets,
           SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) AS online_yes,
           ROUND(100.0 * SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS online_pct
    FROM zomato
    WHERE location <> 'Unknown'
    GROUP BY location
    HAVING COUNT(*) >= 20
    ORDER BY online_pct ASC
    LIMIT 10;
    """
    q_type = """
    SELECT rest_type, COUNT(*) AS total_outlets,
           SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) AS online_yes,
           ROUND(100.0 * SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS online_pct
    FROM zomato
    WHERE rest_type <> 'Unknown'
    GROUP BY rest_type
    HAVING COUNT(*) >= 20
    ORDER BY online_pct ASC
    LIMIT 10;
    """
    q_both = """
    SELECT location, rest_type, COUNT(*) AS total_outlets,
           SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) AS online_yes,
           ROUND(100.0 * SUM(CASE WHEN online_order='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS online_pct
    FROM zomato
    WHERE location <> 'Unknown' AND rest_type <> 'Unknown'
    GROUP BY location, rest_type
    HAVING COUNT(*) >= 10
    ORDER BY online_pct ASC
    LIMIT 15;
    """
    sql1, sql2, sql3 = st.tabs(["By location", "By restaurant type", "Location + type"])
    with sql1:
        result = run_sql(df, q_location)
        st.dataframe(result, use_container_width=True, hide_index=True)
        if not result.empty:
            st.plotly_chart(
                px.bar(result, x="online_pct", y="location", orientation="h",
                       title="Lowest online-order adoption by location",
                       labels={"online_pct": "Online adoption (%)", "location": "Location"}),
                use_container_width=True,
            )
    with sql2:
        result = run_sql(df, q_type)
        st.dataframe(result, use_container_width=True, hide_index=True)
        if not result.empty:
            st.plotly_chart(
                px.bar(result, x="online_pct", y="rest_type", orientation="h",
                       title="Lowest online-order adoption by restaurant type",
                       labels={"online_pct": "Online adoption (%)", "rest_type": "Restaurant type"}),
                use_container_width=True,
            )
    with sql3:
        result = run_sql(df, q_both)
        st.dataframe(result, use_container_width=True, hide_index=True)

    st.subheader("Top-rated restaurants (at least 100 votes)")
    q_top = """
    SELECT name, location, rest_type, rate, votes
    FROM zomato
    WHERE votes >= 100 AND rate_missing = 0
    ORDER BY rate DESC, votes DESC
    LIMIT 10;
    """
    top_rated = run_sql(df, q_top)
    st.dataframe(top_rated, use_container_width=True, hide_index=True)

    st.subheader("Most popular cuisines")
    q_cuisine = """
    WITH RECURSIVE split(name, address, cuisine, rest) AS (
        SELECT name, address, '', cuisines || ',' FROM zomato
        UNION ALL
        SELECT name, address,
               TRIM(SUBSTR(rest, 1, INSTR(rest, ',') - 1)),
               SUBSTR(rest, INSTR(rest, ',') + 1)
        FROM split WHERE rest <> ''
    )
    SELECT cuisine, COUNT(DISTINCT name || '|' || address) AS restaurants
    FROM split
    WHERE cuisine <> '' AND cuisine <> 'Unknown'
    GROUP BY cuisine
    ORDER BY restaurants DESC
    LIMIT 10;
    """
    cuisine = run_sql(df, q_cuisine)
    st.dataframe(cuisine, use_container_width=True, hide_index=True)
    if not cuisine.empty:
        st.plotly_chart(
            px.bar(cuisine, x="restaurants", y="cuisine", orientation="h",
                   title="Top cuisines by number of restaurants"),
            use_container_width=True,
        )

# ------------------------------ Review analysis --------------------------- #

with tab_reviews:
    st.subheader("Customer review text analysis")
    st.write(
        "Reviews are extracted from the nested `reviews_list` field, cleaned, "
        "and analyzed using word frequency, bigrams, LDA topic modelling and VADER sentiment."
    )

    if reviews.empty:
        st.warning("No readable written reviews were found in this dataset.")
    else:
        with st.expander("Review analysis settings", expanded=False):
            sample_n = st.slider(
                "Maximum reviews used for bigrams and LDA",
                min_value=1000,
                max_value=min(30000, max(1000, len(reviews))),
                value=min(30000, max(1000, len(reviews))),
                step=1000,
            )
            max_features = st.slider("Maximum vocabulary size", 500, 8000, 5000, 500)

        extra_stop = {
            "rated", "just", "really", "like", "also", "got", "get", "one", "would",
            "even", "much", "will", "can", "could", "went", "came", "had", "im",
            "ive", "dont", "didnt", "nan",
        }
        stop_words = list(ENGLISH_STOP_WORDS.union(extra_stop))

        if st.button("▶ Run review text analysis", type="primary"):
            try:
                with st.spinner("Analyzing review text. This may take a few minutes..."):
                    cv = CountVectorizer(stop_words=stop_words, max_features=max_features)
                    X = cv.fit_transform(reviews["clean"])
                    freq = (
                        pd.DataFrame({
                            "Word": cv.get_feature_names_out(),
                            "Count": np.asarray(X.sum(axis=0)).ravel(),
                        })
                        .sort_values("Count", ascending=False)
                        .head(20)
                    )

                    sample = reviews.sample(
                        n=min(sample_n, len(reviews)), random_state=42
                    )
                    cv2 = CountVectorizer(
                        stop_words=stop_words, ngram_range=(2, 2), min_df=5
                    )
                    X2 = cv2.fit_transform(sample["clean"])
                    bigrams = (
                        pd.DataFrame({
                            "Phrase": cv2.get_feature_names_out(),
                            "Count": np.asarray(X2.sum(axis=0)).ravel(),
                        })
                        .sort_values("Count", ascending=False)
                        .head(15)
                    )

                    cv_lda = CountVectorizer(
                        stop_words=stop_words, max_df=0.5, min_df=10
                    )
                    X_lda = cv_lda.fit_transform(sample["clean"])
                    lda = LatentDirichletAllocation(
                        n_components=5, random_state=42,
                        learning_method="online", max_iter=10,
                    )
                    lda.fit(X_lda)
                    vocab = cv_lda.get_feature_names_out()
                    topics = []
                    for topic_no, component in enumerate(lda.components_, start=1):
                        words = [
                            vocab[j] for j in component.argsort()[-10:][::-1]
                        ]
                        topics.append({
                            "Topic": f"Topic {topic_no}",
                            "Top words": ", ".join(words),
                        })

                st.session_state["review_freq"] = freq
                st.session_state["review_bigrams"] = bigrams
                st.session_state["review_topics"] = pd.DataFrame(topics)
                st.success("Review text analysis completed.")
            except ValueError as exc:
                st.error(f"Not enough usable review text for this analysis: {exc}")

        if "review_freq" in st.session_state:
            st.markdown("**Top 20 most frequent words**")
            freq = st.session_state["review_freq"]
            st.plotly_chart(
                px.bar(freq.sort_values("Count"), x="Count", y="Word",
                       orientation="h", title="Most frequent words in customer reviews"),
                use_container_width=True,
            )
            st.markdown("**Top bigrams**")
            st.dataframe(st.session_state["review_bigrams"], use_container_width=True, hide_index=True)
            st.markdown("**Five LDA topics**")
            st.dataframe(st.session_state["review_topics"], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Overall customer sentiment distribution")
        st.write(
            "This classifies individual written reviews with VADER compound scores. "
            "To keep the dashboard responsive, you can analyze a reproducible sample."
        )
        sentiment_sample_n = st.select_slider(
            "Number of reviews to score",
            options=[5000, 10000, 25000, 50000, 100000],
            value=25000,
        )
        if st.button("▶ Analyze overall review sentiment"):
            try:
                with st.spinner("Scoring customer reviews with VADER..."):
                    sentiment_input = reviews
                    if len(sentiment_input) > sentiment_sample_n:
                        sentiment_input = sentiment_input.sample(
                            sentiment_sample_n, random_state=42
                        )
                    vader = SentimentIntensityAnalyzer()
                    compounds = sentiment_input["review"].astype(str).map(
                        lambda review: vader.polarity_scores(review)["compound"]
                    )
                    sentiment_labels = np.select(
                        [compounds >= 0.05, compounds <= -0.05],
                        ["Positive", "Negative"],
                        default="Neutral",
                    )
                    sentiment_counts = (
                        pd.Series(sentiment_labels, name="Sentiment")
                        .value_counts()
                        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
                        .rename_axis("Sentiment")
                        .reset_index(name="Reviews")
                    )
                    sentiment_counts["Percentage"] = (
                        sentiment_counts["Reviews"] / sentiment_counts["Reviews"].sum() * 100
                    ).round(2)
                    st.session_state["overall_sentiment"] = sentiment_counts
                    st.session_state["overall_sentiment_n"] = len(sentiment_input)
            except Exception as exc:
                st.error(f"Could not calculate review sentiment: {exc}")

        if "overall_sentiment" in st.session_state:
            sentiment_counts = st.session_state["overall_sentiment"]
            st.caption(
                f"Based on {st.session_state.get('overall_sentiment_n', 0):,} reviews. "
                "VADER labels are automated estimates, not verified customer classifications."
            )
            s1, s2 = st.columns([1, 1])
            with s1:
                fig_sent = px.pie(
                    sentiment_counts,
                    names="Sentiment",
                    values="Reviews",
                    hole=0.45,
                    title="Positive / neutral / negative review share",
                )
                st.plotly_chart(fig_sent, use_container_width=True)
            with s2:
                st.dataframe(sentiment_counts, use_container_width=True, hide_index=True)
                st.plotly_chart(
                    px.bar(
                        sentiment_counts,
                        x="Sentiment",
                        y="Percentage",
                        text="Percentage",
                        title="Sentiment percentage",
                    ),
                    use_container_width=True,
                )
            st.download_button(
                "⬇️ Download sentiment distribution",
                sentiment_counts.to_csv(index=False).encode("utf-8"),
                "zomato_sentiment_distribution.csv",
                "text/csv",
            )

        st.divider()
        st.subheader("VADER sentiment of top-rated restaurant in each location")
        if st.button("▶ Calculate location-wise VADER sentiment"):
            try:
                analyzer = SentimentIntensityAnalyzer()
                candidates = df_rev[
                    (df_rev["rate_missing"] == 0) & (df_rev["location"] != "Unknown")
                ].copy()
                top_rest = (
                    candidates.sort_values(["rate", "votes"], ascending=[False, False])
                    .drop_duplicates(subset="location", keep="first")
                    [["location", "name", "address", "rate", "votes", "reviews_list"]]
                    .reset_index(drop=True)
                )

                def sentiment_summary(texts):
                    scores = [
                        analyzer.polarity_scores(str(text))["compound"]
                        for text in texts
                    ]
                    return pd.Series({
                        "avg_compound": float(np.mean(scores)) if scores else 0.0,
                        "n_reviews": len(scores),
                    })

                sentiment = pd.concat(
                    [top_rest, top_rest["reviews_list"].apply(sentiment_summary)],
                    axis=1,
                )
                sentiment["sentiment"] = np.select(
                    [
                        sentiment["avg_compound"] >= 0.05,
                        sentiment["avg_compound"] <= -0.05,
                    ],
                    ["Positive", "Negative"],
                    default="Neutral",
                )
                sentiment = (
                    sentiment.drop(columns="reviews_list")
                    .sort_values("avg_compound", ascending=False)
                    .reset_index(drop=True)
                )
                st.session_state["location_sentiment"] = sentiment
            except Exception as exc:
                st.error(f"Sentiment analysis could not be completed: {exc}")

        if "location_sentiment" in st.session_state:
            sentiment = st.session_state["location_sentiment"]
            st.metric("Locations analyzed", f"{len(sentiment):,}")
            st.dataframe(sentiment, use_container_width=True, hide_index=True)
            st.plotly_chart(
                px.bar(
                    sentiment.sort_values("avg_compound"),
                    x="avg_compound", y="location", orientation="h",
                    color="sentiment",
                    title="Average VADER compound score by location",
                    labels={"avg_compound": "Average compound score"},
                ),
                use_container_width=True,
            )
            st.download_button(
                "⬇️ Download sentiment results",
                sentiment.to_csv(index=False).encode("utf-8"),
                "zomato_location_sentiment.csv",
                "text/csv",
            )

# -------------------------------- Churn analysis --------------------------- #

with tab_churn:
    st.subheader("Online-order status and outlet engagement")
    st.write(
        "This section compares outlets with `online_order = Yes` and `No`. "
        "The churn categories below are practical estimates from the project report, "
        "not labels directly observed in the dataset."
    )

    product = df.copy()
    keys_all = pd.MultiIndex.from_frame(product[["name", "address"]])
    keys_reviews = pd.MultiIndex.from_frame(df_rev[["name", "address"]])
    product["has_reviews"] = keys_all.isin(keys_reviews)
    product["actual_rate"] = product["rate"].where(product["rate_missing"] == 0)

    comparison = (
        product.groupby("online_order")
        .agg(
            total_outlets=("name", "size"),
            average_rating=("actual_rate", "mean"),
            average_votes=("votes", "mean"),
            median_votes=("votes", "median"),
            outlets_with_reviews=("has_reviews", "sum"),
            missing_ratings=("rate_missing", "sum"),
            table_booking=("book_table", lambda x: (x == "Yes").sum()),
        )
        .reindex(["No", "Yes"])
        .reset_index()
        .rename(columns={"online_order": "Online order"})
    )
    st.dataframe(comparison.round(2), use_container_width=True, hide_index=True)

    no_df = product[product["online_order"] == "No"].copy()
    no_total = len(no_df)
    if no_total:
        indicators = pd.DataFrame({
            "Indicator": [
                "Zero votes",
                "Votes ≤ 5",
                "Votes ≥ 100",
                "Missing rating",
                "No written reviews",
                "Conflicting online-order status",
                "Table booking available",
                "Low engagement + missing rating + no reviews",
            ],
            "Outlets": [
                int((no_df["votes"] == 0).sum()),
                int((no_df["votes"] <= 5).sum()),
                int((no_df["votes"] >= 100).sum()),
                int((no_df["rate_missing"] == 1).sum()),
                int((~no_df["has_reviews"]).sum()),
                int(no_df["online_order_conflict"].sum()),
                int((no_df["book_table"] == "Yes").sum()),
                int((
                    (no_df["votes"] <= 5)
                    & (no_df["rate_missing"] == 1)
                    & (~no_df["has_reviews"])
                ).sum()),
            ],
        })
        indicators["Percentage"] = (indicators["Outlets"] / no_total * 100).round(2)
        st.subheader(f"Signals among {no_total:,} non-online-order outlets")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.dataframe(indicators, use_container_width=True, hide_index=True)
        with c2:
            chart_data = indicators.iloc[:7].sort_values("Percentage")
            st.plotly_chart(
                px.bar(chart_data, x="Percentage", y="Indicator", orientation="h",
                       title="Dataset indicators within online_order = No (%)"),
                use_container_width=True,
            )

    st.subheader("Project guesstimate: interpreting online_order = No")
    st.caption(
        "The report estimates the 6,004 non-ordering outlets as 20% temporarily closed, "
        "25% permanently closed and 55% no longer using Zomato delivery / opted out. "
        "These are assumptions informed by dataset signals and practical reasoning."
    )
    estimate = pd.DataFrame({
        "Estimated category": [
            "Temporarily closed at extraction",
            "Permanently closed listings",
            "Stopped Zomato delivery / opted out",
        ],
        "Share (%)": [20, 25, 55],
    })
    estimate["Approx. outlets"] = (estimate["Share (%)"] * no_total / 100).round().astype(int)
    st.plotly_chart(
        px.bar(estimate, x="Share (%)", y="Estimated category", orientation="h",
               text="Approx. outlets", title="Estimated breakdown of online_order = No"),
        use_container_width=True,
    )
    st.dataframe(estimate, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Restaurant Reactivation & Online Adoption Solution")
    st.write(
        "The aim is not to force every outlet into delivery. Zomato should identify why an outlet "
        "is not accepting online orders, then offer the right onboarding or alternative product."
    )

    # Operational segmentation is a rules-based prioritization, not a trained churn model.
    no_outlets = product[product["online_order"] == "No"].copy()
    no_outlets["type_lower"] = no_outlets["rest_type"].str.lower()
    no_outlets["name_address_key"] = no_outlets["name"].astype(str) + " | " + no_outlets["address"].astype(str)

    def assign_action_segment(row):
        t = row["type_lower"]
        if any(term in t for term in ["fine dining", "bar", "pub", "lounge", "club"]):
            return "Dine-in focused — promote table booking"
        if row["book_table"] == "Yes":
            return "Dine-in focused — promote table booking"
        if row["online_order_conflict"]:
            return "Availability/status conflict — verify operating hours"
        if any(term in t for term in ["quick bites", "mess", "bakery", "cafe", "sweet shop"]):
            return "Small outlet — low-cost delivery / self-pickup"
        if row["votes"] <= 5 and row["rate_missing"] == 1:
            return "Cold-start / low visibility — onboarding boost"
        return "Needs merchant verification"

    if not no_outlets.empty:
        no_outlets["Recommended segment"] = no_outlets.apply(assign_action_segment, axis=1)

        segment_actions = {
            "Small outlet — low-cost delivery / self-pickup":
                "0% commission for first 60 days; lower commission slab for budget menus (≤₹300); self-pickup / takeaway option.",
            "Cold-start / low visibility — onboarding boost":
                "30-day New & Nearby discovery boost; assisted menu upload; one-tap review prompt after fulfilled orders.",
            "Availability/status conflict — verify operating hours":
                "Confirm current opening hours; 30/60-minute auto-snooze; saved shifts and WhatsApp reminders.",
            "Dine-in focused — promote table booking":
                "Offer Zomato Book Table / Dining Pay rather than pushing delivery where it does not fit the business.",
            "Needs merchant verification":
                "Merchant call/WhatsApp verification to understand whether the outlet is open, paused, or has opted out.",
        }
        no_outlets["Recommended action"] = no_outlets["Recommended segment"].map(segment_actions)

        segment_summary = (
            no_outlets.groupby("Recommended segment")
            .agg(Outlets=("name", "size"), Median_votes=("votes", "median"))
            .reset_index()
        )
        segment_summary["Share of online_order = No (%)"] = (
            segment_summary["Outlets"] / len(no_outlets) * 100
        ).round(2)

        st.markdown("**1. Identify the right group before trying to reactivate it**")
        st.dataframe(
            segment_summary.sort_values("Outlets", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "These segments are rule-based suggestions from available listing fields. "
            "They are not confirmed merchant reasons; validate them with the restaurant."
        )

        st.markdown("**2. Recommended solution by segment**")
        action_table = pd.DataFrame(
            [{"Segment": key, "What Zomato should offer": value}
             for key, value in segment_actions.items()]
        )
        st.dataframe(action_table, use_container_width=True, hide_index=True)

        st.markdown("**3. Find restaurants to approach first**")
        target_segment = st.selectbox(
            "Choose a restaurant segment",
            ["All segments"] + sorted(no_outlets["Recommended segment"].unique().tolist()),
        )
        target_view = no_outlets.copy()
        if target_segment != "All segments":
            target_view = target_view[target_view["Recommended segment"] == target_segment]
        target_view = target_view.sort_values(["votes", "rate"], ascending=[True, False])
        target_columns = [
            c for c in [
                "name", "location", "rest_type", "votes", "rate",
                "book_table", "online_order_conflict",
                "Recommended segment", "Recommended action",
            ] if c in target_view.columns
        ]
        st.dataframe(
            target_view[target_columns].head(500),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Download restaurant reactivation target list",
            target_view[target_columns].to_csv(index=False).encode("utf-8"),
            "zomato_restaurant_reactivation_targets.csv",
            "text/csv",
        )

    st.markdown("**4. Proposed 60-day reactivation pilot**")
    pilot = pd.DataFrame([
        ["Days 1–7", "Verify outlet status, operating hours and reason for not accepting orders", "Verified outlet status"],
        ["Days 8–14", "Offer assisted onboarding, digital menu setup and a low-commission / self-pickup trial", "Trial activation rate"],
        ["Days 15–30", "Give eligible outlets New & Nearby visibility and collect first customer feedback", "First-order conversion; votes per outlet"],
        ["Days 31–60", "Review economics with merchants and move successful outlets to a lower sustainable commission slab", "Reactivation %; 60-day retention"],
        ["After 60 days", "Track repeat orders, customer sentiment and outlet availability", "90-day retention; order cancellation rate"],
    ], columns=["Timeline", "Action", "KPIs to track"])
    st.dataframe(pilot, use_container_width=True, hide_index=True)

    st.info(
        "Important: do not target permanently closed outlets with delivery incentives. "
        "Verify them and archive confirmed closures. For fine-dining, bars and pubs, "
        "table booking may be a better fit than delivery. The report's estimated 20% / "
        "25% / 55% breakdown is a guesstimate, not a directly observed label."
    )

    st.subheader("Product recommendations from the project report")
    recommendations = pd.DataFrame([
        ["Small outlets / walk-in markets", "Low-commission starter plan and self-pickup", "Reactivation %, 90-day retention, online adoption"],
        ["Low-visibility / cold-start outlets", "New & Nearby discovery boost and rating prompt", "Median votes, share of unrated outlets"],
        ["Temporarily closed / shift outlets", "Auto-snooze timer and saved operating shifts", "Peak-hour uptime, conflicting status listings"],
        ["Permanently closed listings", "60-day inactive listing check and archive workflow", "Dead listings cleaned, search-to-order conversion"],
        ["Delivery complaints / dine-in venues", "Better packaging, realistic ETAs and table-booking push", "Review sentiment, cancellations, table-booking adoption"],
    ], columns=["Target segment", "Suggested product fix", "KPIs to track"])
    st.dataframe(recommendations, use_container_width=True, hide_index=True)

# ------------------------------- Data explorer ---------------------------- #

with tab_data:
    st.subheader("Explore cleaned restaurant records")
    search = st.text_input("Search restaurant name")
    locations = sorted(x for x in df["location"].dropna().unique() if x != "Unknown")
    selected_locations = st.multiselect("Filter by location", locations)
    order_filter = st.selectbox("Online-order status", ["All", "Yes", "No"])
    view = df.copy()
    if search:
        view = view[view["name"].astype(str).str.contains(search, case=False, na=False)]
    if selected_locations:
        view = view[view["location"].isin(selected_locations)]
    if order_filter != "All":
        view = view[view["online_order"] == order_filter]

    display_cols = [
        col for col in [
            "name", "location", "rest_type", "cuisines", "rate", "votes",
            "online_order", "book_table", "approx_cost"
        ] if col in view.columns
    ]
    st.caption(f"Showing {len(view):,} matching outlets")
    st.dataframe(view[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download filtered records",
        view.to_csv(index=False).encode("utf-8"),
        "zomato_filtered_records.csv",
        "text/csv",
    )

st.markdown("---")
st.caption(
    "Project dashboard based on the Zomato analysis notebook and accompanying report. "
    "The Delhi web-scraped dataset is not included in this app's calculations because "
    "the notebook's main analysis runs on the Bangalore Zomato dataset."
)
