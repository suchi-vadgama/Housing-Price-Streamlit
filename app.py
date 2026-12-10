
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import datetime as dt
import io


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HomeValue AI | Housing Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0E1117;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Main headings */
h1, h2, h3 {
    font-weight: 700 !important;
}

/* Input fields */
div[data-baseweb="input"] input {
    border-radius: 8px;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
    transition: all 0.2s ease;
}

/* Hover effect */
.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #3B82F6;
    color: #60A5FA;
}

/* Section separators */
hr {
    margin-top: 2rem;
    margin-bottom: 2rem;
    border-color: #30363D;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #1C2333;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #303B50;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}
.result-heading { color: #93C5FD; font-size: 0.95rem; font-weight: 600; }
.result-price { font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; color: #34D399; line-height: 1.15; margin: 0.2rem 0 0.8rem; }
.app-footer { border-top: 1px solid #30363D; margin-top: 3rem; padding-top: 1.25rem; color: #9CA3AF; font-size: 0.88rem; text-align: center; }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "house_price_model_grouped.joblib"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model_bundle = load_model()
model = model_bundle["model"]


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def add_advanced_features(data):

    data = data.copy()

    def haversine_km(lat1, lon1, lat2, lon2):

        R = 6371.0

        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)
        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat1) * np.cos(lat2)
            * np.sin(dlon / 2) ** 2
        )

        return 2 * R * np.arcsin(np.sqrt(a))

    # Distance from Seattle
    data["distance_to_seattle_km"] = haversine_km(
        data["lat"], data["long"],
        47.6062, -122.3321
    )

    # Distance from Bellevue
    data["distance_to_bellevue_km"] = haversine_km(
        data["lat"], data["long"],
        47.6101, -122.2015
    )

    # Property size ratios
    data["living_lot_ratio"] = (
        data["sqft_living"] /
        data["sqft_lot"].clip(lower=1)
    )

    data["living_area_per_bedroom"] = (
        data["sqft_living"] /
        data["bedrooms"].clip(lower=1)
    )

    data["bathrooms_per_bedroom"] = (
        data["bathrooms"] /
        data["bedrooms"].clip(lower=1)
    )

    # Basement features
    data["has_basement"] = (
        data["sqft_basement"] > 0
    ).astype(int)

    data["basement_ratio"] = (
        data["sqft_basement"] /
        data["sqft_living"].clip(lower=1)
    )

    # ZIP code is categorical
    data["zipcode"] = data["zipcode"].astype(str)

    return data


# --------------------------------------------------
# 4. INITIAL APPLICATION PAGE
# --------------------------------------------------

st.title("🏠 Housing Price Estimator")
st.write("Estimate a property's sale price using our trained CatBoost machine learning model.")

st.success("Trained model loaded successfully!")

st.markdown("---")
st.header("Enter Property Details")

with st.form("manual_prediction_form"):

    st.subheader("1. Basic Property Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=20.0, value=2.5, step=0.5)
        floors = st.number_input("Floors", min_value=1.0, max_value=4.0, value=2.0, step=0.5)

    with col2:
        sqft_living = st.number_input("Living Area (sqft)", min_value=100, value=2000, step=100)
        sqft_lot = st.number_input("Lot Area (sqft)", min_value=100, value=5000, step=100)
        sqft_basement = st.number_input("Basement Area (sqft)", min_value=0, value=500, step=100)

    with col3:
        yr_built = st.number_input("Year Built", min_value=1800, max_value=2026, value=2000)
        yr_renovated = st.number_input(
            "Renovation Year (0 if never renovated)",
            min_value=0,
            max_value=2026,
            value=0
        )
        sale_date = st.date_input(
            "Sale Date",
            value=dt.date(2015, 1, 1)
        )

    st.markdown("---")
    st.subheader("2. Property Quality")

    col1, col2, col3 = st.columns(3)

    with col1:
        waterfront = st.selectbox("Waterfront", [0, 1])

    with col2:
        view = st.selectbox("View (0–4)", [0, 1, 2, 3, 4])
        st.caption("View rating: 0 = no notable view; 4 = excellent view.")

    with col3:
        condition = st.selectbox("Condition (1–5)", [1, 2, 3, 4, 5])
        st.caption("Overall property condition: 1 = poor; 5 = very good.")

    grade = st.number_input("Construction Grade (1–13)", min_value=1, max_value=13, value=7)
    st.caption("Construction/design quality: 1 = low quality; 7 = average; 13 = high quality.")

    st.markdown("---")
    st.subheader("3. Location Information")

    col1, col2 = st.columns(2)

    with col1:
        zipcode = st.text_input("ZIP Code", value="98004")
        lat = st.number_input("Latitude", value=47.6101, format="%.6f")

    with col2:
        long = st.number_input("Longitude", value=-122.2015, format="%.6f")

    st.markdown("---")
    st.subheader("4. Neighbourhood Information")

    col1, col2 = st.columns(2)

    with col1:
        sqft_living15 = st.number_input(
            "Neighbourhood Average Living Area (sqft)",
            min_value=100,
            value=2000,
            step=100
        )

    with col2:
        sqft_lot15 = st.number_input(
            "Neighbourhood Average Lot Area (sqft)",
            min_value=100,
            value=5000,
            step=100
        )

    predict_button = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )


if predict_button:
    if not zipcode.strip():
        st.error("Please enter a ZIP code.")
    elif not zipcode.strip().isdigit() or len(zipcode.strip()) != 5:
        st.error("ZIP Code must contain exactly 5 digits.")
    elif sqft_basement > sqft_living:
        st.error("Basement area cannot exceed total living area.")
    elif yr_built > sale_date.year:
        st.error("Year built cannot be later than the sale year.")
    elif yr_renovated != 0 and (yr_renovated < yr_built or yr_renovated > sale_date.year):
        st.error("Renovation year must be 0 or between the construction year and sale year.")
    elif not (-90 <= lat <= 90) or not (-180 <= long <= 180):
        st.error("Please enter valid latitude and longitude values.")
    elif sqft_living15 <= 0 or sqft_lot15 <= 0:
        st.error("Neighbourhood average areas must be greater than zero.")
    else:
        with st.spinner("Preparing property features and estimating the price..."):
            try:
                input_data = pd.DataFrame([{
                    "bedrooms": bedrooms, "bathrooms": bathrooms,
                    "sqft_living": sqft_living, "sqft_lot": sqft_lot,
                    "floors": floors, "waterfront": waterfront, "view": view,
                    "condition": condition, "grade": grade,
                    "sqft_above": sqft_living - sqft_basement,
                    "sqft_basement": sqft_basement, "yr_built": yr_built,
                    "zipcode": str(zipcode.strip()), "lat": lat, "long": long,
                    "sqft_living15": sqft_living15, "sqft_lot15": sqft_lot15
                }])
                input_data["sale_year"] = sale_date.year
                input_data["sale_month"] = sale_date.month
                input_data["house_age"] = sale_date.year - yr_built
                input_data["has_been_renovated"] = int(yr_renovated > 0)
                input_data["years_since_renovation"] = (
                    sale_date.year - yr_renovated if yr_renovated > 0 else 0
                )
                input_data = add_advanced_features(input_data)
                X = input_data.reindex(columns=model.feature_names_)
                log_prediction = model.predict(X)[0]
                predicted_price = max(float(np.expm1(log_prediction)), 0)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
            else:
                st.markdown("---")
                st.subheader("🏡 Your Property Estimate")
                with st.container(border=True):
                    st.markdown('<div class="result-heading">ESTIMATED HISTORICAL SALE PRICE</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-price">${predicted_price:,.0f}</div>', unsafe_allow_html=True)
                    st.success("Prediction generated successfully!")
                    st.markdown("**Property summary**")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Bedrooms", f"{bedrooms}")
                    c2.metric("Bathrooms", f"{bathrooms:g}")
                    c3.metric("Living area", f"{sqft_living:,} sqft")
                    c4.metric("Lot area", f"{sqft_lot:,} sqft")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Year built", f"{yr_built}")
                    c2.metric("ZIP Code", zipcode.strip())
                    c3.metric("Condition", f"{condition}/5")
                    c4.metric("Sale date", sale_date.strftime("%d %b %Y"))
                st.caption("Historical estimate based on King County housing data. It is not a current market valuation or a professional appraisal.")


# CSV BULK PREDICTION
# ==========================================

st.markdown("---")
st.header("📂 Bulk Prediction using CSV")

st.write(
    "Upload a CSV file containing multiple properties. "
    "The application will predict prices and generate an output CSV."
)

# Required input columns
required_columns = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "sale_date"
]

# Sample CSV template
sample_data = pd.DataFrame([{
    "bedrooms": 3,
    "bathrooms": 2.5,
    "sqft_living": 2000,
    "sqft_lot": 5000,
    "floors": 2,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "grade": 7,
    "sqft_basement": 500,
    "yr_built": 2000,
    "yr_renovated": 0,
    "zipcode": "98004",
    "lat": 47.6101,
    "long": -122.2015,
    "sqft_living15": 2000,
    "sqft_lot15": 5000,
    "sale_date": "2015-01-01"
}])

sample_csv = sample_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Sample CSV Template",
    data=sample_csv,
    file_name="housing_input_template.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Upload your property CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    if st.button("Generate CSV Predictions", use_container_width=True):

        try:
            # Step 1: Read CSV
            csv_data = pd.read_csv(
                uploaded_file,
                dtype={"zipcode": str}
            )

            # Step 2: Validate columns
            missing_columns = [
                col for col in required_columns
                if col not in csv_data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif csv_data.empty:
                st.error("The uploaded CSV contains no property records.")

            else:
                # Step 3: Validate numeric columns
                numeric_columns = [
                    col for col in required_columns
                    if col not in ["zipcode", "sale_date"]
                ]

                for col in numeric_columns:
                    csv_data[col] = pd.to_numeric(
                        csv_data[col],
                        errors="coerce"
                    )

                invalid_numeric = csv_data[numeric_columns].isna().any().any()

                # Step 4: Parse sale date
                csv_data["sale_date"] = pd.to_datetime(
                    csv_data["sale_date"],
                    errors="coerce"
                )

                if invalid_numeric or csv_data["sale_date"].isna().any():
                    st.error(
                        "Some rows contain missing or invalid numeric "
                        "values or sale dates. Please correct your CSV."
                    )

                elif (csv_data["sqft_living"] <= 0).any() or (
                    csv_data["sqft_lot"] <= 0
                ).any():
                    st.error("Living area and lot area must be positive.")

                elif (
                    (csv_data["sqft_basement"] < 0) |
                    (csv_data["sqft_basement"] > csv_data["sqft_living"])
                ).any():
                    st.error("Please check the basement and living areas.")

                elif (
                    csv_data["yr_built"] > csv_data["sale_date"].dt.year
                ).any():
                    st.error("Year built cannot be later than sale year.")

                elif (
                    (csv_data["yr_renovated"] != 0) &
                    (
                        (csv_data["yr_renovated"] < csv_data["yr_built"]) |
                        (csv_data["yr_renovated"] >
                         csv_data["sale_date"].dt.year)
                    )
                ).any():
                    st.error("Please check the renovation years.")

                elif (~csv_data["zipcode"].astype(str).str.strip().str.fullmatch(r"\d{5}")).any():
                    st.error("Every ZIP Code must contain exactly 5 digits.")

                elif (
                    (csv_data["bedrooms"] < 1) | (csv_data["bathrooms"] < 0.5) |
                    (csv_data["sqft_living"] <= 0) | (csv_data["sqft_lot"] <= 0) |
                    (csv_data["floors"] <= 0) | (csv_data["sqft_living15"] <= 0) |
                    (csv_data["sqft_lot15"] <= 0)
                ).any():
                    st.error("Check bedrooms, bathrooms, floors, and property/neighbourhood area values.")

                elif (
                    (~csv_data["waterfront"].isin([0, 1])) |
                    (~csv_data["view"].isin([0, 1, 2, 3, 4])) |
                    (~csv_data["condition"].isin([1, 2, 3, 4, 5])) |
                    (~csv_data["grade"].between(1, 13)) |
                    (~csv_data["lat"].between(-90, 90)) |
                    (~csv_data["long"].between(-180, 180))
                ).any():
                    st.error("Check Waterfront (0/1), View (0–4), Condition (1–5), Grade (1–13), latitude, and longitude.")

                else:
                    # Step 5: Preserve original uploaded data
                    output_data = csv_data.copy()

                    # Step 6: Create model input features
                    X = csv_data.copy()

                    X["sqft_above"] = (
                        X["sqft_living"] - X["sqft_basement"]
                    )

                    X["sale_year"] = X["sale_date"].dt.year
                    X["sale_month"] = X["sale_date"].dt.month

                    X["house_age"] = (
                        X["sale_year"] - X["yr_built"]
                    )

                    X["has_been_renovated"] = (
                        X["yr_renovated"] > 0
                    ).astype(int)

                    X["years_since_renovation"] = np.where(
                        X["yr_renovated"] > 0,
                        X["sale_year"] - X["yr_renovated"],
                        0
                    )

                    # Step 7: Calculate advanced features
                    X = add_advanced_features(X)

                    # Step 8: Select exact model feature order
                    X = X.reindex(columns=model.feature_names_)

                    # Step 9: Generate predictions
                    with st.spinner("Generating predictions for your CSV properties..."):
                        log_predictions = model.predict(X)

                    predictions = np.maximum(
                        np.expm1(log_predictions),
                        0
                    )

                    # Step 10: Add predictions to original CSV
                    output_data["predicted_price"] = predictions

                    # Step 11: Display results
                    st.success(
                        f"Successfully predicted {len(output_data)} properties!"
                    )

                    st.dataframe(
                        output_data.head(10),
                        use_container_width=True
                    )

                    # Step 12: Generate downloadable CSV
                    output_csv = output_data.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results CSV",
                        data=output_csv,
                        file_name="housing_price_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"CSV processing failed: {e}")


# --------------------------------------------------
# APPLICATION FOOTER
# --------------------------------------------------
st.markdown(
    f"""
    <div class="app-footer">
        <strong>HomeValue AI</strong> · Model: {model_bundle.get("model_name", "CatBoost Regressor")}<br>
        This project uses historical King County housing data. Predictions reflect
        historical patterns and should not be treated as current market valuations.
    </div>
    """,
    unsafe_allow_html=True
)
