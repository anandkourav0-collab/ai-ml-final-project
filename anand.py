import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Health Insurance Premium Quote", layout="wide")
st.title("Health Insurance Premium Quote")
st.caption("Simulated data for teaching only. Not real insurance pricing.")


# ---------- 1. Create data ----------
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


# ---------- Models written in NumPy ----------
def fit_linear(X, y):
    ym = y.mean()
    w = np.linalg.lstsq(X, y - ym, rcond=None)[0]
    return w, ym


def fit_ridge(X, y, alpha):
    ym = y.mean()
    n_feat = X.shape[1]
    w = np.linalg.solve(X.T @ X + alpha * np.eye(n_feat), X.T @ (y - ym))
    return w, ym


def fit_lasso(X, y, alpha, n_iter=1000, tol=1e-8):
    # coordinate descent; objective: (1/2n)||y - Xw||^2 + alpha*||w||_1
    n, p = X.shape
    ym = y.mean()
    yc = y - ym
    w = np.zeros(p)
    col_sq = (X ** 2).sum(axis=0) / n
    for _ in range(n_iter):
        w_old = w.copy()
        for j in range(p):
            r = yc - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ r / n
            w[j] = np.sign(rho) * max(abs(rho) - alpha, 0) / col_sq[j]
        if np.max(np.abs(w - w_old)) < tol:
            break
    return w, ym


def predict(X, w, b):
    return X @ w + b


def metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return round(mae), round(rmse), round(r2, 3)


# ---------- 2-5. Prepare, train, evaluate ----------
@st.cache_resource
def train():
    df = make_data()
    X = df.drop(columns="annual_premium")
    y = df["annual_premium"].to_numpy()

    # 80/20 split
    idx = np.random.default_rng(42).permutation(len(df))
    cut = int(0.8 * len(df))
    tr, te = idx[:cut], idx[cut:]
    Xtr, Xte = X.iloc[tr].to_numpy(float), X.iloc[te].to_numpy(float)
    ytr, yte = y[tr], y[te]

    # scale using training data only
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd

    fitted = {
        "Linear": fit_linear(Xtr_s, ytr),
        "Ridge": fit_ridge(Xtr_s, ytr, alpha=10),
        "Lasso": fit_lasso(Xtr_s, ytr, alpha=100),
    }

    rows = []
    base_pred = np.full_like(yte, ytr.mean(), dtype=float)
    mae, rmse, r2 = metrics(yte, base_pred)
    rows.append({"Model": "Baseline (mean)", "MAE": mae, "RMSE": rmse, "R2": r2})
    for name, (w, b) in fitted.items():
        mae, rmse, r2 = metrics(yte, predict(Xte_s, w, b))
        rows.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    results = pd.DataFrame(rows).set_index("Model")

    coef_table = pd.DataFrame(
        {n: fitted[n][0] for n in fitted}, index=X.columns
    ).round(1)
    ignored = [c for c, w in zip(X.columns, fitted["Lasso"][0]) if abs(w) < 1e-9]

    return df, X, Xtr_s, ytr, mu, sd, fitted, results, coef_table, ignored


df, X, Xtr_s, ytr, mu, sd, fitted, results, coef_table, ignored = train()
lasso_w, lasso_b = fitted["Lasso"]
mae_test = results.loc["Lasso", "MAE"]

tab1, tab2, tab3 = st.tabs(["Get a quote", "Model results", "Data and charts"])

# ---------- Tab 1: App ----------
with tab1:
    st.subheader("Enter applicant details")
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 18, 65, 30)
        bmi = st.slider("BMI", 16.0, 40.0, 24.0)
        smoker = st.radio("Smoker", [0, 1],
                          format_func=lambda v: "Yes" if v else "No",
                          horizontal=True)
    with c2:
        family = st.slider("Family members", 1, 5, 2)
        conditions = st.slider("Pre-existing conditions", 0, 3, 0)
        city_tier = st.slider("City tier", 1, 3, 2)

    if st.button("Predict"):
        row = np.array([[age, bmi, smoker, family, conditions, city_tier,
                         X["annual_income_lakh"].mean(), 0.0, 0.0]], dtype=float)
        pred = predict((row - mu) / sd, lasso_w, lasso_b)[0]
        st.success(f"Estimated premium: Rs {pred:,.0f} per year "
                   f"(typically off by about Rs {mae_test:,.0f})")
        st.info("Fields the model ignored: " + (", ".join(ignored) or "none"))
        st.caption("Simulated data, for teaching only.")

# ---------- Tab 2: Results ----------
with tab2:
    st.subheader("Test-set metrics")
    st.dataframe(results)

    st.subheader("Coefficients")
    st.dataframe(coef_table)
    st.write("Columns Lasso set to zero:", ignored)

    st.subheader("Coefficient paths (x-axis = log10 of alpha)")
    alphas = [0.01, 0.1, 1, 10, 100]
    c1, c2 = st.columns(2)
    for col, name in zip([c1, c2], ["Ridge", "Lasso"]):
        path = {}
        for a in alphas:
            w = (fit_ridge(Xtr_s, ytr, a)[0] if name == "Ridge"
                 else fit_lasso(Xtr_s, ytr, a)[0])
            path[round(float(np.log10(a)), 1)] = w
        with col:
            st.write(name)
            st.line_chart(pd.DataFrame(path, index=X.columns).T)

# ---------- Tab 3: Data ----------
with tab3:
    st.subheader("Sample data")
    st.dataframe(df.head(10))
    st.dataframe(df.describe())

    c1, c2 = st.columns(2)
    with c1:
        st.write("Premium distribution (Rs per year)")
        counts, edges = np.histogram(df["annual_premium"], bins=30)
        st.bar_chart(pd.DataFrame({"count": counts},
                                  index=edges[:-1].round(0).astype(int)))
    with c2:
        st.write("Average premium: non-smoker (0) vs smoker (1)")
        st.bar_chart(df.groupby("smoker")["annual_premium"].mean())
