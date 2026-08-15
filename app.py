import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Medical Cost Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / r"C:\Users\Hp\OneDrive\Desktop\Medical_Cost_Prediction\notebooks\final_medical_cost_model.pkl"
)

REPORT_PATH = (
    BASE_DIR
    / r"C:\Users\Hp\OneDrive\Desktop\Medical_Cost_Prediction\notebooks\final_model_report.csv"
)

SHAP_PATH = (
    BASE_DIR
    / r"C:\Users\Hp\OneDrive\Desktop\Medical_Cost_Prediction\notebooks\shap_feature_importance.csv"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        margin-bottom: 25px;
    }

    .prediction-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .prediction-value {
        font-size: 38px;
        font-weight: 700;
    }

    .section-title {
        font-size: 25px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def create_explainer(_model):

    trained_model = _model.named_steps["model"]

    return shap.TreeExplainer(
        trained_model
    )

@st.cache_resource
def create_explainer(_model):

    trained_model = _model.named_steps["model"]

    model_name = type(trained_model).__name__

    if model_name in [
        "RandomForestRegressor",
        "XGBRegressor",
        "GradientBoostingRegressor",
        "DecisionTreeRegressor"
    ]:

        return shap.TreeExplainer(
            trained_model
        )

    return shap.Explainer(
        trained_model
    )


@st.cache_data
def load_model_report():

    if not REPORT_PATH.exists():
        return None

    return pd.read_csv(
        REPORT_PATH
    )


@st.cache_data
def load_shap_importance():

    if not SHAP_PATH.exists():
        return None

    return pd.read_csv(
        SHAP_PATH
    )


# ============================================================
# LOAD EVERYTHING
# ============================================================

try:

    model = load_model()

    explainer = create_explainer(
        model
    )

    model_report = load_model_report()

    shap_importance = load_shap_importance()

except Exception as e:

    st.error(
        "Unable to load the trained model."
    )

    st.code(
        str(e)
    )

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🏥 Medical Cost Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning + XGBoost/Random Forest + SHAP Explainable AI'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏥 Patient Information")

st.sidebar.markdown(
    "Enter the patient information below."
)


# Age

age = st.sidebar.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=35,
    step=1
)


# Sex

sex = st.sidebar.selectbox(
    "Sex",
    options=[
        "male",
        "female"
    ]
)


# BMI

bmi = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=70.0,
    value=28.5,
    step=0.1
)


# Children

children = st.sidebar.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=2,
    step=1
)


# Smoker

smoker = st.sidebar.selectbox(
    "Smoker",
    options=[
        "yes",
        "no"
    ]
)


# Region

region = st.sidebar.selectbox(
    "Region",
    options=[
        "northeast",
        "northwest",
        "southeast",
        "southwest"
    ]
)


st.sidebar.divider()


predict_button = st.sidebar.button(
    "🔮 Predict Medical Cost",
    use_container_width=True
)


# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker],
    "region": [region]
})


# ============================================================
# MAIN DASHBOARD
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Age",
        f"{age} years"
    )


with col2:

    st.metric(
        "BMI",
        f"{bmi:.1f}"
    )


with col3:

    st.metric(
        "Children",
        f"{children}"
    )


st.divider()


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # Validate BMI
    # --------------------------------------------------------

    if bmi < 10 or bmi > 70:

        st.error(
            "Please enter a valid BMI."
        )

        st.stop()


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = model.predict(
        input_data
    )[0]


    # --------------------------------------------------------
    # Prediction Display
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        '💰 Predicted Medical Cost'
        '</div>',
        unsafe_allow_html=True
    )


    st.markdown(
        f"""
        <div class="prediction-box">
            <div class="prediction-value">
                ${prediction:,.2f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # Patient Summary
    # --------------------------------------------------------

    st.subheader(
        "👤 Patient Summary"
    )

    summary_col1, summary_col2 = st.columns(2)


    with summary_col1:

        st.write(
            f"**Age:** {age}"
        )

        st.write(
            f"**Sex:** {sex.title()}"
        )

        st.write(
            f"**BMI:** {bmi:.1f}"
        )


    with summary_col2:

        st.write(
            f"**Children:** {children}"
        )

        st.write(
            f"**Smoker:** {smoker.title()}"
        )

        st.write(
            f"**Region:** {region.title()}"
        )


    st.divider()


    # ========================================================
    # SHAP EXPLANATION
    # ========================================================

    st.subheader(
        "🔍 Why did the model make this prediction?"
    )

    try:

        preprocessor = (
            model.named_steps[
                "preprocessor"
            ]
        )


        trained_model = (
            model.named_steps[
                "model"
            ]
        )


        # Transform input

        transformed_input = (
            preprocessor.transform(
                input_data
            )
        )


        # Feature names

        feature_names = (
            preprocessor
            .get_feature_names_out()
        )


        clean_feature_names = [
            feature
            .replace("num__", "")
            .replace("cat__", "")
            for feature in feature_names
        ]


        transformed_df = pd.DataFrame(
            transformed_input,
            columns=feature_names
        )


        # SHAP values

        shap_values = (
            explainer.shap_values(
                transformed_df
            )
        )


        # Base value

        base_value = (
            explainer.expected_value
        )


        if isinstance(
            base_value,
            np.ndarray
        ):

            base_value = base_value[0]


        # Create explanation

        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=base_value,
            data=transformed_df.iloc[0].values,
            feature_names=clean_feature_names
        )


        # Waterfall chart

        fig = plt.figure(
            figsize=(10, 7)
        )

        shap.plots.waterfall(
            explanation,
            max_display=12,
            show=False
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            clear_figure=True
        )

        plt.close(fig)


    except Exception as e:

        st.warning(
            "SHAP explanation could not be generated."
        )

        st.code(
            str(e)
        )


    # ========================================================
    # FEATURE CONTRIBUTION TABLE
    # ========================================================

    st.subheader(
        "📊 Feature Contributions"
    )

    try:

        contribution_df = pd.DataFrame({
            "Feature": clean_feature_names,
            "SHAP Value": shap_values[0]
        })


        contribution_df[
            "Impact"
        ] = np.where(
            contribution_df[
                "SHAP Value"
            ] > 0,
            "Increases Cost",
            "Decreases Cost"
        )


        contribution_df[
            "Absolute Impact"
        ] = contribution_df[
            "SHAP Value"
        ].abs()


        contribution_df = (
            contribution_df
            .sort_values(
                "Absolute Impact",
                ascending=False
            )
            .reset_index(drop=True)
        )


        contribution_display = (
            contribution_df[
                [
                    "Feature",
                    "SHAP Value",
                    "Impact"
                ]
            ]
            .copy()
        )


        contribution_display[
            "SHAP Value"
        ] = contribution_display[
            "SHAP Value"
        ].round(2)


        st.dataframe(
            contribution_display,
            use_container_width=True,
            hide_index=True
        )


    except Exception as e:

        st.warning(
            "Unable to create contribution table."
        )

        st.code(
            str(e)
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.divider()

st.subheader(
    "📈 Model Performance"
)


if model_report is not None:

    metrics = {}

    for _, row in model_report.iterrows():

        metrics[
            row["Metric"]
        ] = row["Value"]


    metric1, metric2, metric3 = st.columns(3)


    with metric1:

        value = metrics.get(
            "Test R²",
            np.nan
        )

        st.metric(
            "Test R²",
            f"{value:.4f}"
        )


    with metric2:

        value = metrics.get(
            "Test RMSE",
            np.nan
        )

        st.metric(
            "Test RMSE",
            f"${value:,.2f}"
        )


    with metric3:

        value = metrics.get(
            "Test MAE",
            np.nan
        )

        st.metric(
            "Test MAE",
            f"${value:,.2f}"
        )


else:

    st.info(
        "Model performance report not found."
    )


# ============================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

st.divider()

st.subheader(
    "🌎 Global Feature Importance"
)

st.write(
    "These features have the greatest overall influence "
    "on the model's predictions."
)


if shap_importance is not None:

    importance = (
        shap_importance
        .sort_values(
            "Mean_Absolute_SHAP",
            ascending=True
        )
        .tail(10)
    )


    st.bar_chart(
        importance.set_index(
            "Feature"
        )[
            "Mean_Absolute_SHAP"
        ]
    )


    st.dataframe(
        shap_importance,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "SHAP feature importance file not found."
    )


# ============================================================
# ABOUT MODEL
# ============================================================

st.divider()

st.subheader(
    "ℹ️ About This Project"
)

st.write(
    """
    This application predicts estimated medical insurance
    charges using a machine learning regression model.

    The model uses:

    • Age
    • Sex
    • BMI
    • Number of children
    • Smoking status
    • Region

    SHAP Explainable AI is used to understand how individual
    features influence each prediction.
    """
)


st.warning(
    "⚠️ This application is for educational and "
    "predictive modeling purposes only. "
    "It is not a medical diagnosis or financial quotation."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🏥 Medical Cost Prediction | "
    "Machine Learning + Explainable AI"
)