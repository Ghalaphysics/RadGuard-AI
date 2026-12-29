import streamlit as st
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
st.set_page_config(
    page_title="RadGuard AI",
    page_icon="⚛️",
    layout="wide"
)

st.title("RadGuard AI")
st.subheader("Scientific Computing & Radiation Physics")
st.caption("Developed by Ghala | Physics Graduate")

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select Module",
        ["Overview", "Radioactive Decay", "Radiation Statistics", "Radiation Spectroscopy", "Machine Learning"]
)

if page == "Overview":
    st.header("Project Overview")
    st.write("""
    RadGuard AI is an educational scientific
    computing project exploring radiation physics,
    statistical modeling and machine learning.
    """)

    st.info("Educational simulation only.")

elif page == "Radioactive Decay":
    st.header("Radioactive Decay Simulator")
    st.subheader("Physical Model")
    st.latex(r"A(t)=A_0\left(\frac{1}{2}\right)^{t/T_{1/2}}")
    st.latex(r"\lambda=\frac{\ln(2)}{T_{1/2}}")
    st.write("A0: Initial activity (Bq)")
    st.write("t: Elapsed time (days)")
    st.write("T: Half-life (days)")
    st.write("Lambda: Decay constant (1/day)")
    st.caption("Reference: Knoll, Radiation Detection and Measurement, 4th Edition.")
    A0 = st.number_input(
        "Initial Activity (Bq)", 1, 100000, 1000
    )

    half_life = st.number_input(
        "Half-Life (Days)", 0.1, 1000.0, 8.0
    )

    t = st.slider("Elapsed Time (Days)", 0, 100, 16)

    result = A0 * 0.5 ** (t / half_life)

    st.metric("Remaining Activity", f"{result:.2f} Bq")

    time = np.linspace(0, 100, 500)
    activity = A0 * 0.5 ** (time / half_life)

    fig = px.line(
        x=time,
        y=activity,
        title="Radioactive Decay Curve",
        labels={"x": "Time (Days)",
                "y": "Activity (Bq)"}
    )

    st.plotly_chart(fig, use_container_width=True)
elif page == "Radiation Statistics":
    st.header("Radiation Statistics Simulator")

    st.write("Statistical analysis of simulated radiation counts.")
    st.subheader("Statistical Model")
    st.latex(r"P(k)=\frac{\lambda^k e^{-\lambda}}{k!}")
    st.latex(r"\mu=\lambda")
    st.latex(r"\sigma^2=\lambda")
    st.latex(r"\sigma=\sqrt{\lambda}")

    st.write("k: Number of detected events")
    st.write("Lambda: Expected number of counts")
    st.write("Mean and variance are equal in a Poisson distribution.")

    st.caption("Reference: Knoll, Radiation Detection and Measurement, 4th Edition.")
    lam = st.slider("Expected Counts", 1, 100, 25)

    n = st.slider("Number of Measurements", 100, 10000, 10000)

    rng = np.random.default_rng(42)
    counts = rng.poisson(lam, n)

    mean = np.mean(counts)
    variance = np.var(counts)
    std = np.std(counts)

    col1, col2, col3 = st.columns(3)
    col1.metric("Mean", f"{mean:.2f}")
    col2.metric("Variance", f"{variance:.2f}")
    col3.metric("Standard Deviation", f"{std:.2f}")

    fig = px.histogram(
        x=counts,
        title="Radiation Count Distribution",
        labels={"x": "Radiation Counts"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info("Educational simulation using synthetic data.")
elif page == "Radiation Spectroscopy":
    st.header("Radiation Spectroscopy Simulator")

    st.write("Simulation of gamma-ray energy spectra.")
    st.subheader("Physical Model")
    st.latex(r"S(E)=A\exp\left(-\frac{(E-E_0)^2}{2\sigma^2}\right)")
    st.latex(r"FWHM=2\sqrt{2\ln(2)}\sigma")
    st.write("E: Gamma-ray energy (keV)")
    st.write("E0: Peak energy (keV)")
    st.write("A: Peak amplitude")
    st.write("Sigma: Standard deviation (keV)")
    st.write("FWHM: Full Width at Half Maximum")
    st.caption("Reference: Knoll, Radiation Detection and Measurement, 4th Edition.")
    peak = st.slider("Peak Energy (keV)", 100, 1500, 662)
    resolution = st.slider("Peak Width (keV)", 5, 100, 25)

    energy = np.linspace(0, 1600, 1601)

    spectrum = 1000 * np.exp(
        -0.5 * ((energy - peak) / resolution) ** 2
    )

    st.metric("Peak Energy", f"{peak} keV")
    fwhm = 2 * np.sqrt(2 * np.log(2)) * resolution
    energy_resolution = (fwhm / peak) * 100

    st.metric("FWHM", f"{fwhm:.2f} keV")
    st.metric("Energy Resolution", f"{energy_resolution:.2f}%")
    fig = px.line(
        x=energy,
        y=spectrum,
        title="Simulated Gamma-Ray Spectrum",
        labels={"x": "Energy (keV)", "y": "Simulated Counts"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info("Educational simulation using synthetic data.")

elif page == "Machine Learning":
    st.header("AI Radiation Classification")

    st.write("Radiation count classification using Random Forest.")

    rng = np.random.default_rng(42)

    low = rng.poisson(20, 1000)
    medium = rng.poisson(50, 1000)
    high = rng.poisson(100, 1000)

    X = np.concatenate([low, medium, high]).reshape(-1, 1)

    y = np.repeat(["Low", "Medium", "High"], 1000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    labels = ["Low", "Medium", "High"]
    cm = confusion_matrix(
        y_test, model.predict(X_test), labels=labels
    )

    fig_cm = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Class", y="Actual Class"),
        title="Confusion Matrix"
    )

    st.plotly_chart(fig_cm, use_container_width=True)
    count = st.slider("Radiation Counts", 0, 150, 50)

    prediction = model.predict([[count]])[0]

    st.metric("Predicted Class", prediction)
    st.subheader("Prediction Probabilities")

    probabilities = model.predict_proba([[count]])[0]

    fig_prob = px.bar(
        x=model.classes_,
        y=probabilities * 100,
        title="Classification Probabilities",
        labels={"x": "Radiation Class", "y": "Probability (%)"}
    )

    st.plotly_chart(fig_prob, use_container_width=True)
    st.info("Educational AI model trained on synthetic data. Not for radiation safety assessment.")

st.divider()
st.caption("RadGuard AI | Educational Research Project")
