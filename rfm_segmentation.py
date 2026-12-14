"""
RFM + K-means Customer Segmentation
Dataset: Online Retail II (UCI / Kaggle)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_FILE = "online_retail_II.xlsx"
USE_DEMO_DATA = False
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42


def make_demo_data(n_customers=1500, seed=RANDOM_STATE):
    """Generate synthetic transaction data matching the Online Retail II schema."""
    rng = np.random.default_rng(seed)
    rows = []
    countries = ["United Kingdom"] * 8 + ["Germany", "France"]
    for cid in range(12000, 12000 + n_customers):
        kind = rng.choice(["vip", "regular", "lapsed"], p=[0.1, 0.5, 0.4])
        n_orders = {
            "vip": rng.integers(10, 30),
            "regular": rng.integers(2, 8),
            "lapsed": rng.integers(1, 3),
        }[kind]
        last_day = {"vip": 700, "regular": 600, "lapsed": 250}[kind]
        country = rng.choice(countries)
        for _ in range(n_orders):
            day = rng.integers(0, last_day)
            date = pd.Timestamp("2010-12-01") + pd.Timedelta(days=int(day))
            for _ in range(rng.integers(1, 5)):
                rows.append({
                    "Invoice": f"{rng.integers(500000, 599999)}",
                    "Quantity": int(rng.integers(1, 20)),
                    "InvoiceDate": date,
                    "Price": float(rng.uniform(1, 25)),
                    "Customer ID": float(cid),
                    "Country": country,
                })
    return pd.DataFrame(rows)


def load_data(path):
    """Load all sheets from an Excel file or read a CSV file into a single DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)
        return pd.concat(sheets.values(), ignore_index=True)
    return pd.read_csv(path, encoding="ISO-8859-1")


# 1. Load & standardize schema
df = make_demo_data() if USE_DEMO_DATA else load_data(DATA_FILE)
df = df.rename(columns={
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "CustomerID": "Customer ID",
})
print("Raw shape:", df.shape)

# 2. Data cleaning
n_raw = len(df)
df = df.dropna(subset=["Customer ID"])
df["Invoice"] = df["Invoice"].astype(str)
df = df[~df["Invoice"].str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Customer ID"] = df["Customer ID"].astype(int)
df["Revenue"] = df["Quantity"] * df["Price"]
print(f"Cleaned rows: {len(df):,} (dropped {n_raw - len(df):,})")

# 3. Compute RFM metrics per customer
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = (
    df.groupby("Customer ID")
      .agg(
          Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
          Frequency=("Invoice", "nunique"),
          Monetary=("Revenue", "sum"),
          Country=("Country", lambda x: x.mode().iloc[0]),
      )
      .reset_index()
)
print("Total customers:", len(rfm))
print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(1))

# 4. Log-transform and scale features
rfm_log = np.log1p(rfm[["Recency", "Frequency", "Monetary"]])
scaler = StandardScaler()
X = scaler.fit_transform(rfm_log)

# 5. Evaluate K-means across candidate k values
k_range = range(2, 9)
inertias, silhouettes = [], []

for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    silhouettes.append(
        silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=RANDOM_STATE)
    )

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(list(k_range), inertias, marker="o")
axes[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
axes[1].plot(list(k_range), silhouettes, marker="o", color="tab:orange")
axes[1].set(title="Silhouette score", xlabel="k", ylabel="Score")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "choose_k.png", dpi=150)
plt.close()

for k, s in zip(k_range, silhouettes):
    print(f"k={k}: silhouette={s:.3f}")

K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
rfm["Cluster"] = kmeans.fit_predict(X)

# 6. Cluster profiling & segment labeling
profile = (
    rfm.groupby("Cluster")
       .agg(
           Customers=("Customer ID", "count"),
           Avg_Recency=("Recency", "mean"),
           Avg_Frequency=("Frequency", "mean"),
           Avg_Monetary=("Monetary", "mean"),
           Total_Revenue=("Monetary", "sum"),
       )
       .round(1)
)
profile["Pct_Customers"] = (profile["Customers"] / profile["Customers"].sum() * 100).round(1)
profile["Pct_Revenue"] = (profile["Total_Revenue"] / profile["Total_Revenue"].sum() * 100).round(1)

score = (
    profile["Avg_Frequency"].rank()
    + profile["Avg_Monetary"].rank()
    - profile["Avg_Recency"].rank()
)
ranked_clusters = score.sort_values(ascending=False).index.tolist()

NAMES_BY_K = {
    3: ["Champions", "Potential Loyalists", "Lost"],
    4: ["Champions", "At Risk", "Potential Loyalists", "Lost"],
    5: ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost"],
}
names = NAMES_BY_K.get(K, [f"Segment {i + 1}" for i in range(K)])
cluster_to_name = {c: names[i] for i, c in enumerate(ranked_clusters)}

rfm["Segment"] = rfm["Cluster"].map(cluster_to_name)
profile["Segment"] = profile.index.map(cluster_to_name)
profile = profile.sort_values("Avg_Monetary", ascending=False)

print("\n=== Segment Profile ===")
print(profile.to_string())

# 7. Export artifacts and summary chart
rfm.drop(columns="Cluster").to_csv(OUTPUT_DIR / "rfm_segments.csv", index=False, encoding="utf-8-sig")
profile.reset_index(drop=True).to_csv(OUTPUT_DIR / "segment_summary.csv", index=False, encoding="utf-8-sig")

tx = df.merge(rfm[["Customer ID", "Segment"]], on="Customer ID")
tx["Month"] = tx["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
monthly = (
    tx.groupby(["Month", "Segment"])
      .agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))
      .reset_index()
)
monthly.to_csv(OUTPUT_DIR / "monthly_segment_revenue.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(profile))
ax.bar(x - 0.2, profile["Pct_Customers"], width=0.4, label="% of customers")
ax.bar(x + 0.2, profile["Pct_Revenue"], width=0.4, label="% of revenue")
ax.set_xticks(x)
ax.set_xticklabels(profile["Segment"], rotation=15)
ax.set_ylabel("%")
ax.set_title("Customer share vs revenue share by segment")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "segment_share.png", dpi=150)
plt.close()

print("\nSaved outputs to:", OUTPUT_DIR.resolve())