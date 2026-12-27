from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Insurance Predictor",
    page_icon="💠",
    layout="wide"
)


# ==================================================
# 2. MODEL CONFIGURATION
# ==================================================

DATA_PATH = Path(__file__).resolve().parent / "insurance.csv"

REQUIRED_COLUMNS = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges"
]

FEATURE_COLUMNS = [
    "age",
    "is_female",
    "bmi",
    "children",
    "is_smoker",
    "region_southeast",
    "bmi_category_Obese",
    "region_northwest"
]

SCALED_COLUMNS = [
    "age",
    "bmi",
    "children"
]


# ==================================================
# 3. LOAD DATA AND TRAIN MODEL
# ==================================================

@st.cache_resource(show_spinner="Training Machine Learning Model...")
def load_and_train_model(csv_path):

    data = pd.read_csv(csv_path)

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    # Convert numerical columns
    for col in ["age", "bmi", "children", "charges"]:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # Clean dataset
    data = data.dropna(
        subset=REQUIRED_COLUMNS
    ).drop_duplicates().copy()

    if len(data) < 20:
        raise ValueError(
            "Dataset contains insufficient valid records."
        )

    # Feature engineering
    data["is_female"] = (
        data["sex"].astype(str).str.lower() == "female"
    ).astype(int)

    data["is_smoker"] = (
        data["smoker"].astype(str).str.lower() == "yes"
    ).astype(int)

    data["region_southeast"] = (
        data["region"].astype(str).str.lower() == "southeast"
    ).astype(int)

    data["region_northwest"] = (
        data["region"].astype(str).str.lower() == "northwest"
    ).astype(int)

    data["bmi_category_Obese"] = (
        data["bmi"] > 29.9
    ).astype(int)

    # Separate features and target
    X = data[FEATURE_COLUMNS].copy()

    y = data["charges"].copy()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = X_train.copy()

    X_test_scaled = X_test.copy()

    X_train_scaled[SCALED_COLUMNS] = scaler.fit_transform(
        X_train[SCALED_COLUMNS]
    )

    X_test_scaled[SCALED_COLUMNS] = scaler.transform(
        X_test[SCALED_COLUMNS]
    )

    # Train model
    model = LinearRegression()

    model.fit(
        X_train_scaled,
        y_train
    )

    # Predictions
    predictions = model.predict(
        X_test_scaled
    )

    # Evaluation
    test_r2 = r2_score(
        y_test,
        predictions
    )

    n = len(y_test)

    p = X_test_scaled.shape[1]

    adjusted_r2 = (
        1 - ((1 - test_r2) * (n - 1) / (n - p - 1))
        if n > p + 1
        else float("nan")
    )

    return (
        model,
        scaler,
        data,
        test_r2,
        adjusted_r2
    )


# ==================================================
# 4. PREDICTION FUNCTION
# ==================================================

def make_prediction(
    model,
    scaler,
    age,
    sex,
    bmi,
    children,
    smoker,
    region
):

    row = pd.DataFrame(
        [
            {
                "age": age,

                "is_female": int(
                    sex == "Female"
                ),

                "bmi": bmi,

                "children": children,

                "is_smoker": int(
                    smoker == "Yes"
                ),

                "region_southeast": int(
                    region == "southeast"
                ),

                "bmi_category_Obese": int(
                    bmi > 29.9
                ),

                "region_northwest": int(
                    region == "northwest"
                )
            }
        ],
        columns=FEATURE_COLUMNS
    )

    # Apply same scaler used during training
    row[SCALED_COLUMNS] = scaler.transform(
        row[SCALED_COLUMNS]
    )

    prediction = model.predict(row)[0]

    return float(prediction)


# ==================================================
# 5. LOAD MODEL
# ==================================================

st.title("💠 InsureAI")

st.caption(
    "Machine Learning Based Medical Insurance Charges Predictor"
)

if not DATA_PATH.exists():

    st.error(
        "insurance.csv file not found."
    )

    st.info(
        "Place insurance.csv in the same folder as app.py."
    )

    st.stop()


try:

    (
        model,
        scaler,
        data,
        test_r2,
        adjusted_r2
    ) = load_and_train_model(str(DATA_PATH))

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.stop()


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("💠 InsureAI")

    st.caption("INSURANCE ANALYTICS SYSTEM")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Make Prediction",
            "Model Analytics"
        ]
    )

    st.divider()

    st.markdown("### About")

    st.write(
        "An interactive Machine Learning application "
        "that estimates medical insurance charges."
    )

    st.divider()

    st.caption(
        "Built using Python and Streamlit"
    )


# ==================================================
# 7. DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.header("📊 Dashboard")

    st.write(
        "Welcome to InsureAI! "
        "Explore the insurance prediction system "
        "and its Machine Learning performance."
    )

    st.divider()

    # Dashboard metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Dataset Records",
        f"{len(data):,}"
    )

    col2.metric(
        "Test R² Score",
        f"{test_r2:.3f}"
    )

    col3.metric(
        "ML Algorithm",
        "Linear Regression"
    )

    st.divider()

    st.subheader("🎯 Project Overview")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("Project Objective")

            st.write(
                "Predict estimated medical insurance charges "
                "using personal and lifestyle information."
            )

            st.write(
                "The model considers age, gender, BMI, "
                "children, smoking status and region."
            )

    with col2:

        with st.container(border=True):

            st.subheader("Technology Stack")

            st.write(
                "- Python\n"
                "- Pandas and NumPy\n"
                "- Scikit-learn\n"
                "- Linear Regression\n"
                "- Streamlit"
            )

    st.divider()

    st.subheader("📌 Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Age",
        f"{data['age'].mean():.1f} years"
    )

    col2.metric(
        "Average BMI",
        f"{data['bmi'].mean():.2f}"
    )

    col3.metric(
        "Average Charges",
        f"${data['charges'].mean():,.2f}"
    )


# ==================================================
# 8. MAKE PREDICTION PAGE
# ==================================================

elif page == "Make Prediction":

    st.header("🔮 Insurance Charges Prediction")

    st.write(
        "Enter personal and lifestyle details "
        "to estimate medical insurance charges."
    )

    st.divider()

    with st.form("insurance_prediction_form"):

        st.subheader("👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=64,
                value=30,
                step=1
            )

            sex = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            bmi_min = float(data["bmi"].min())

            bmi_max = float(data["bmi"].max())

            bmi = st.number_input(
                "Body Mass Index (BMI)",
                min_value=bmi_min,
                max_value=bmi_max,
                value=float(
                    np.clip(30.0, bmi_min, bmi_max)
                ),
                step=0.1,
                format="%.1f"
            )

        with col2:

            children_max = max(
                0,
                int(data["children"].max())
            )

            children = st.number_input(
                "Number of Children",
                min_value=0,
                max_value=children_max,
                value=0,
                step=1
            )

            smoker = st.selectbox(
                "Smoking Status",
                ["No", "Yes"]
            )

            region = st.selectbox(
                "Residential Region",
                [
                    "northeast",
                    "northwest",
                    "southeast",
                    "southwest"
                ]
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔮 Predict Insurance Charges",
            type="primary",
            use_container_width=True
        )

    # Display prediction
    if submitted:

        estimate = make_prediction(
            model,
            scaler,
            age,
            sex,
            bmi,
            children,
            smoker,
            region
        )

        st.divider()

        st.subheader("📋 Prediction Result")

        st.metric(
            label="Estimated Insurance Charges",
            value=f"${estimate:,.2f}"
        )

        if estimate < 0:

            st.warning(
                "The model returned a negative estimate. "
                "This is a limitation of Linear Regression."
            )

        else:

            st.success(
                "Prediction generated successfully!"
            )

        with st.expander("View Entered Information"):

            result_data = pd.DataFrame(
                {
                    "Parameter": [
                        "Age",
                        "Gender",
                        "BMI",
                        "Children",
                        "Smoker",
                        "Region"
                    ],

                    "Value": [
                        age,
                        sex,
                        bmi,
                        children,
                        smoker,
                        region
                    ]
                }
            )

            st.dataframe(
                result_data,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "This is a statistical estimate, not an actual "
            "insurance quotation or medical assessment."
        )


# ==================================================
# 9. MODEL ANALYTICS PAGE
# ==================================================

elif page == "Model Analytics":

    st.header("📈 Model Analytics")

    st.write(
        "Explore model performance, dataset statistics "
        "and insurance charge patterns."
    )

    st.divider()

    # Performance metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test R² Score",
        f"{test_r2:.3f}"
    )

    col2.metric(
        "Adjusted R²",
        f"{adjusted_r2:.3f}"
    )

    col3.metric(
        "Training Algorithm",
        "Linear Regression"
    )

    st.divider()

    # Smoking comparison

    st.subheader(
        "🚬 Average Charges by Smoking Status"
    )

    avg_by_smoker = (
        data.assign(
            smoker_label=data["smoker"].astype(str).str.lower()
        )
        .groupby("smoker_label")["charges"]
        .mean()
        .rename(
            index={
                "no": "Non-Smoker",
                "yes": "Smoker"
            }
        )
    )

    st.bar_chart(
        avg_by_smoker
    )

    st.divider()

    # Region comparison

    st.subheader(
        "🌍 Average Charges by Region"
    )

    avg_by_region = (
        data.groupby("region")["charges"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        avg_by_region
    )

    st.divider()

    # Dataset statistics

    st.subheader("📊 Dataset Statistics")

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Age",
        f"{data['age'].mean():.1f}"
    )

    col2.metric(
        "Average BMI",
        f"{data['bmi'].mean():.2f}"
    )

    with st.expander("View Complete Dataset Statistics"):

        st.dataframe(
            data.describe(),
            use_container_width=True
        )

    with st.expander("View Dataset"):

        st.dataframe(
            data.head(100),
            use_container_width=True
        )


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "InsureAI | Insurance Charges Predictor | "
    "Developed using Python, Scikit-learn and Streamlit"
)

st.caption(
    "Educational project only. Predictions are estimates "
    "and should not be used for actual insurance decisions."
)