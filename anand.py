import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Health Insurance Premium Quote", layout="wide")
st.title("Health Insurance Premium Quote")
st.caption("Simulated data for teaching only. Not real insurance pricing.")


# 1. Create data
@st.cache_data
def make_data(n=500):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "age": rng.integers(18, 66, n),
        "bmi": rng.uniform(16, 40, n).round(1),
        "smoker": rng.integers(0, 2, n),
        "family_members": rng.integers(1, 6, n),
        "conditions": rng.integers(0, 4, n),
        "city_tier": rng.integers(1, 4, n),
        "annual_income_lakh": rng.uniform(2, 30, n).round(1),  # no effect
        "random_1": rng.standard_normal(n),                    # no effect
        "random_2": rng.standard_normal(n),                    # no effect
    })
    noise = rng.normal(0, 2500, n)
    df["annual_premium"] = (
        4000 + 150 * df.age + 100 * df.bmi + 9000 * df.smoker
        + 1800 * df.conditions + 1200 * df.family_members
        - 600 * df.city_tier + noise
    )
    return df


# 2-5. Prepare, train, evaluate
@st.cache_resource
def train():
    df = make_data()
    X = df.drop(columns="annual_premium")
    y = df["annual_premium"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=100, max_iter=10000),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_train_s, y_train)
        p = m.predict(X_test_s)
        rows.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, p)),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, p)))),
            "R2": round(r2_score(y_test, p), 3),
        })
    results = pd.DataFrame(rows).set_index("Model")

    coef_table = pd.DataFrame({
        "Linear": models["Linear"].coef_,
        "Ridge": models["Ridge"].coef_,
        "Lasso": models["Lasso"].coef_,
    }, index=X.columns).round(1)

    ignored = [c for c, w in zip(X.columns, models["Lasso"].coef_) if w == 0]
    return df, X, X_train_s, y_train, scaler, models, results, coef_table, ignored


df, X, X_train_s, y_train, scaler, models, results, coef_table, ignored = train()
lasso = models["Lasso"]
mae_test = results.loc["Lasso", "MAE"]

tab1, tab2, tab3 = st.tabs(["Get a quote", "Model results", "Data and charts"])

# ---- Tab 1: App ----
with tab1:
    st.subheader("Enter applicant details")
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 18, 65, 30)
        bmi = st.slider("BMI", 16.0, 40.0, 24.0)
        smoker = st.radio("Smoker", [0, 1], format_func=lambda v: "Yes" if v else "No",
                          horizontal=True)
    with c2:
        family = st.slider("Family members", 1, 5, 2)
        conditions = st.slider("Pre-existing conditions", 0, 3, 0)
        city_tier = st.slider("City tier", 1, 3, 2)

    if st.button("Predict"):
        row = pd.DataFrame(
            [[age, bmi, smoker, family, conditions, city_tier,
              X["annual_income_lakh"].mean(), 0.0, 0.0]],
            columns=X.columns,
        )
        pred = lasso.predict(scaler.transform(row))[0]
        st.success(f"Estimated premium: Rs {pred:,.0f} per year "
                   f"(typically off by about Rs {mae_test:,.0f})")
        st.info("Fields the model ignored: " + (", ".join(ignored) or "none"))
        st.caption("Simulated data, for teaching only.")

# ---- Tab 2: Results ----
with tab2:
    st.subheader("Test-set metrics")
    st.dataframe(results)

    st.subheader("Coefficients")
    st.dataframe(coef_table)
    st.write("Columns Lasso set to zero:", ignored)

    st.subheader("Coefficient paths")
    alphas = [0.01, 0.1, 1, 10, 100]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, name in zip(axes, ["Ridge", "Lasso"]):
        path = {}
        for a in alphas:
            m = Ridge(alpha=a) if name == "Ridge" else Lasso(alpha=a, max_iter=10000)
            path[a] = m.fit(X_train_s, y_train).coef_
        pd.DataFrame(path, index=X.columns).T.plot(ax=ax, marker="o", logx=True)
        ax.set_title(f"{name} coefficient path")
        ax.set_xlabel("alpha")
        ax.set_ylabel("coefficient")
        ax.legend(fontsize=7)
    plt.tight_layout()
    st.pyplot(fig)

# ---- Tab 3: Data ----
with tab3:
    st.subheader("Sample data")
    st.dataframe(df.head(10))
    st.dataframe(df.describe())

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots()
        df["annual_premium"].hist(bins=30, ax=ax1)
        ax1.set_title("Premium distribution")
        ax1.set_xlabel("Rs per year")
        st.pyplot(fig1)
    with c2:
        fig2, ax2 = plt.subplots()
        df.boxplot(column="annual_premium", by="smoker", ax=ax2)
        ax2.set_title("Premium by smoker (1 = yes)")
        fig2.suptitle("")
        st.pyplot(fig2)
