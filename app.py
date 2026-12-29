
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

# Load dataset and trained model
df = pd.read_csv("04_crop_yield.csv")
model_package = joblib.load("best_crop_yield_model.pkl")

preprocessor = model_package["preprocessor"]
model = model_package["model"]

st.title("🌾 Crop Yield Prediction System")

st.write(
    "Predict crop yield using agricultural and "
    "environmental conditions."
)

st.info(
    "This project uses synthetic data. Predictions are "
    "estimates, not professional agronomic advice."
)

# Navigation tabs
tab1, tab2 = st.tabs([
    "Crop Yield Prediction",
    "Crop & Region Dashboard"
])

# TAB 1: Prediction
with tab1:

    st.subheader("Enter Agricultural Conditions")

    col1, col2 = st.columns(2)

    with col1:
        region = st.selectbox(
            "Select Region",
            sorted(df["region"].unique())
        )

        crop_type = st.selectbox(
            "Select Crop",
            sorted(df["crop_type"].unique())
        )

        rainfall = st.number_input(
            "Rainfall (mm)", min_value=0.0, value=700.0
        )

        temperature = st.number_input(
            "Temperature (°C)", min_value=0.0, value=28.0
        )

    with col2:
        nitrogen = st.number_input(
            "Soil Nitrogen", min_value=0.0, value=50.0
        )

        phosphorus = st.number_input(
            "Soil Phosphorus", min_value=0.0, value=40.0
        )

        potassium = st.number_input(
            "Soil Potassium", min_value=0.0, value=80.0
        )

        irrigation = st.number_input(
            "Irrigation (Hours/Week)",
            min_value=0.0, value=6.0
        )

    if st.button("Predict Crop Yield"):

        input_data = pd.DataFrame({
            "region": [region],
            "crop_type": [crop_type],
            "rainfall_mm": [rainfall],
            "temperature_c": [temperature],
            "soil_nitrogen": [nitrogen],
            "soil_phosphorus": [phosphorus],
            "soil_potassium": [potassium],
            "irrigation_hours_week": [irrigation]
        })

        numerical_features = [
            "rainfall_mm",
            "temperature_c",
            "soil_nitrogen",
            "soil_phosphorus",
            "soil_potassium",
            "irrigation_hours_week"
        ]

        warnings = []

        for feature in numerical_features:
            minimum = df[feature].min()
            maximum = df[feature].max()
            value = input_data[feature].iloc[0]

            if value < minimum or value > maximum:
                warnings.append(
                    f"{feature}: Expected range "
                    f"{minimum:.2f} to {maximum:.2f}"
                )

        if warnings:
            st.warning(
                "Some inputs are outside the training dataset range."
            )
            for warning in warnings:
                st.write(warning)

        processed_input = preprocessor.transform(input_data)
        prediction = model.predict(processed_input)[0]

        st.success(
            f"Predicted Crop Yield: {prediction:.2f} tonnes/hectare"
        )

# TAB 2: Crop and Region Dashboard
with tab2:

    st.subheader("Crop-wise Average Yield")

    crop_yield = (
        df.groupby("crop_type")["yield_tonnes_hectare"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(crop_yield)

    st.subheader("Region-wise Average Yield")

    region_yield = (
        df.groupby("region")["yield_tonnes_hectare"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(region_yield)

    st.subheader("Crop and Region Yield Comparison")

    comparison = pd.pivot_table(
        df,
        values="yield_tonnes_hectare",
        index="region",
        columns="crop_type",
        aggfunc="mean"
    )

    st.dataframe(comparison, use_container_width=True)

    st.subheader("Model Performance")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("MAE", "0.3052")
    metric2.metric("RMSE", "0.3803")
    metric3.metric("R² Score", "0.7935")

    st.caption(
        "Metrics are from the common random train-test split."
    )
