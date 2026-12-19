import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

# 1. Create data
def make_data(n=500):
    df = pd.DataFrame({
        "age": np.random.randint(18, 66, n),
        "bmi": np.random.uniform(16, 40, n).round(1),
        "smoker": np.random.randint(0, 2, n),
        "family_members": np.random.randint(1, 6, n),
        "conditions": np.random.randint(0, 4, n),
        "city_tier": np.random.randint(1, 4, n),
        "annual_income_lakh": np.random.uniform(2, 30, n).round(1),  # no effect
        "random_1": np.random.randn(n),                              # no effect
        "random_2": np.random.randn(n),                              # no effect
    })
    noise = np.random.normal(0, 2500, n)
    df["annual_premium"] = (
        4000 + 150 * df.age + 100 * df.bmi + 9000 * df.smoker
        + 1800 * df.conditions + 1200 * df.family_members
        - 600 * df.city_tier + noise
    )
    return df

df = make_data()
print(df.head())
print(df.describe())

# 2. Explore
df["annual_premium"].hist(bins=30)
plt.title("Premium distribution"); plt.xlabel("Rs per year"); plt.show()

df.boxplot(column="annual_premium", by="smoker")
plt.title("Premium by smoker (1 = yes)"); plt.suptitle(""); plt.show()

# 3. Prepare
X = df.drop(columns="annual_premium")
y = df["annual_premium"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4. Baseline + models
def report(name, model):
    p = model.predict(X_test_s)
    mae = mean_absolute_error(y_test, p)
    rmse = np.sqrt(mean_squared_error(y_test, p))
    print(f"{name:10s} MAE={mae:,.0f}  RMSE={rmse:,.0f}  R2={r2_score(y_test, p):.3f}")
    return mae

base = DummyRegressor(strategy="mean").fit(X_train_s, y_train)
lin = LinearRegression().fit(X_train_s, y_train)
ridge = Ridge(alpha=10).fit(X_train_s, y_train)
lasso = Lasso(alpha=100, max_iter=10000).fit(X_train_s, y_train)

report("Baseline", base)
report("Linear", lin)
report("Ridge", ridge)
mae_test = report("Lasso", lasso)

coef_table = pd.DataFrame(
    {"Linear": lin.coef_, "Ridge": ridge.coef_, "Lasso": lasso.coef_},
    index=X.columns,
).round(1)
print("\nCoefficients:\n", coef_table)

ignored = [c for c, w in zip(X.columns, lasso.coef_) if w == 0]
print("\nColumns Lasso set to zero:", ignored)

# 5. Coefficient paths
alphas = [0.01, 0.1, 1, 10, 100]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, Model) in zip(axes, [("Ridge", Ridge), ("Lasso", Lasso)]):
    path = {a: Model(alpha=a, max_iter=10000).fit(X_train_s, y_train).coef_
            if name == "Lasso" else Model(alpha=a).fit(X_train_s, y_train).coef_
            for a in alphas}
    pd.DataFrame(path, index=X.columns).T.plot(ax=ax, marker="o", logx=True)
    ax.set_title(f"{name} coefficient path")
    ax.set_xlabel("alpha"); ax.set_ylabel("coefficient")
    ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# 6. Save model
joblib.dump({"model": lasso, "scaler": scaler, "cols": list(X.columns),
             "mae": mae_test, "ignored": ignored, "income_mean": X["annual_income_lakh"].mean()},
            "premium_model.pkl")

# 7. Gradio app
bundle = joblib.load("premium_model.pkl")

def predict(age, bmi, smoker, family, conditions, city_tier):
    row = pd.DataFrame([[age, bmi, smoker, family, conditions, city_tier,
                         bundle["income_mean"], 0.0, 0.0]], columns=bundle["cols"])
    p = bundle["model"].predict(bundle["scaler"].transform(row))[0]
    return (f"Estimated premium: Rs {p:,.0f} per year "
            f"(typically off by about Rs {bundle['mae']:,.0f}).\n"
            f"Fields the model ignored: {', '.join(bundle['ignored']) or 'none'}.\n"
            f"Note: simulated data, for teaching only.")

gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(18, 65, step=1, value=30, label="Age"),
        gr.Slider(16, 40, value=24, label="BMI"),
        gr.Radio([0, 1], value=0, label="Smoker (1 = yes)"),
        gr.Slider(1, 5, step=1, value=2, label="Family members"),
        gr.Slider(0, 3, step=1, value=0, label="Pre-existing conditions"),
        gr.Slider(1, 3, step=1, value=2, label="City tier"),
    ],
    outputs="text",
    title="Health Insurance Premium Quote (Simulated Data)",
).launch(share=True)
