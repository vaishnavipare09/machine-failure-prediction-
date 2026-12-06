
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Machine Failure AI",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f2f5fb;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce4f2;
}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ Machine Failure Prediction System")
st.write("AI-based Machine Failure Detection using Decision Tree")

st.sidebar.header("📂 Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file", type=["csv"]
)

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]
TARGET = "Machine failure"

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("ai4i2020.csv")
        st.sidebar.success("Default dataset loaded")
    except FileNotFoundError:
        st.info("Please upload your machine failure CSV file.")
        st.stop()

required_columns = FEATURES + [TARGET]
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error("Required columns missing: " + ", ".join(missing_columns))
    st.stop()

data = df[required_columns].copy()

for col in required_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna().drop_duplicates()
data = data[data[TARGET].isin([0, 1])]
data[TARGET] = data[TARGET].astype(int)

if len(data) < 10 or data[TARGET].nunique() != 2:
    st.error("CSV must have at least 10 valid rows and both target classes 0 and 1.")
    st.stop()

X = data[FEATURES]
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

overview, visuals, prediction, performance, dataset = st.tabs([
    "🏠 Project Overview",
    "📊 Visualizations",
    "🔮 Prediction",
    "🎯 Performance",
    "📁 Dataset"
])

with overview:
    st.subheader("Project Overview")
    st.write(
        "This project uses a Decision Tree machine learning model "
        "to predict machine failure using temperature, speed, torque "
        "and tool wear parameters."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", len(data))
    c2.metric("Failure Cases", int((y == 1).sum()))
    c3.metric("No Failure", int((y == 0).sum()))
    c4.metric("Accuracy", f"{accuracy * 100:.2f}%")

    st.markdown("### Project Workflow")
    st.write(
        "CSV Upload → Data Cleaning → Model Training → "
        "Performance Evaluation → Machine Failure Prediction"
    )

    st.info("0 = No Failure | 1 = Machine Failure")

with visuals:
    st.subheader("📊 Data Visualization")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Failure Distribution")
        counts = y.map({
            0: "No Failure",
            1: "Failure"
        }).value_counts()

        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_ylabel("Number of Records")
        ax.set_xlabel("Machine Status")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.write("### Feature Importance")
        importance = pd.Series(
            model.feature_importances_,
            index=FEATURES
        ).sort_values()

        fig, ax = plt.subplots()
        importance.plot(kind="barh", ax=ax)
        ax.set_xlabel("Importance")
        st.pyplot(fig)
        plt.close(fig)

    st.write("### Confusion Matrix")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ),
        display_labels=["No Failure", "Failure"]
    ).plot(ax=ax, colorbar=False)
    st.pyplot(fig)
    plt.close(fig)

    st.write("### Decision Tree")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        model,
        feature_names=FEATURES,
        class_names=["No Failure", "Failure"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

with prediction:
    st.subheader("🔮 Predict Machine Status")
    st.write("Enter the machine parameters below.")

    with st.form("machine_prediction"):
        col1, col2 = st.columns(2)

        with col1:
            air = st.number_input(
                "Air Temperature [K]", 250.0, 350.0, 300.0
            )
            process = st.number_input(
                "Process Temperature [K]", 250.0, 400.0, 310.0
            )
            rpm = st.number_input(
                "Rotational Speed [rpm]", 0, 10000, 1500
            )

        with col2:
            torque = st.number_input(
                "Torque [Nm]", 0.0, 200.0, 40.0
            )
            wear = st.number_input(
                "Tool Wear [min]", 0, 1000, 100
            )

        submitted = st.form_submit_button(
            "🚀 Predict Machine Status",
            use_container_width=True
        )

    if submitted:
        input_data = pd.DataFrame(
            [[air, process, rpm, torque, wear]],
            columns=FEATURES
        )

        result = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        failure_probability = (
            probabilities[list(model.classes_).index(1)]
        )

        st.write("### Prediction Result")

        if result == 1:
            st.error("⚠️ PREDICTED STATUS: MACHINE FAILURE")
        else:
            st.success("✅ PREDICTED STATUS: NO MACHINE FAILURE")

        c1, c2 = st.columns(2)
        c1.metric(
            "Failure Probability",
            f"{failure_probability * 100:.2f}%"
        )
        c2.metric(
            "Predicted Class",
            str(result)
        )

        st.write("### Your Input Values")
        st.dataframe(input_data, use_container_width=True)

        st.caption(
            "Prediction is based on the trained model and is not "
            "a guarantee of real-world machine safety."
        )

with performance:
    st.subheader("🎯 Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.write("### Actual vs Predicted")
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })
    results["Actual Status"] = results["Actual"].map({
        0: "No Failure", 1: "Failure"
    })
    results["Predicted Status"] = results["Predicted"].map({
        0: "No Failure", 1: "Failure"
    })
    st.dataframe(results, use_container_width=True)

with dataset:
    st.subheader("📁 Dataset Details")
    st.write("Dataset Shape:", df.shape)

    st.write("### CSV Preview")
    st.dataframe(df.head(100), use_container_width=True)

    st.write("### Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Values"))

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        data.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_machine_data.csv",
        mime="text/csv"
    )

st.divider()
st.caption("Machine Failure Prediction | Decision Tree Classifier")


