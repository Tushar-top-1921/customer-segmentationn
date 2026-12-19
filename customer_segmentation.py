"""
Customer Segmentation Project
Segment customers based on behavior and demographics using K-Means clustering.

Steps:
 1. Create / load customer data (replace the generator with your own CSV if you have one)
 2. Explore and clean
 3. Feature engineering (RFM + demographics)
 4. Scale features and choose k (elbow + silhouette)
 5. Fit K-Means, profile each segment
 6. Visualise segments and save charts + CSV
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

OUT = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(OUT, "charts")
os.makedirs(CHARTS, exist_ok=True)
sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1. DATA
def make_data(n=1500):
    """Synthetic retail customers with 4 hidden behaviour groups."""
    groups = rng.choice(4, size=n, p=[0.30, 0.25, 0.30, 0.15])
    age = np.zeros(n); income = np.zeros(n); freq = np.zeros(n)
    spend = np.zeros(n); recency = np.zeros(n); disc = np.zeros(n)
    for g in range(4):
        m = groups == g
        k = m.sum()
        if g == 0:   # young, budget, discount-driven
            age[m] = rng.normal(24, 3, k);  income[m] = rng.normal(25, 6, k)
            freq[m] = rng.poisson(8, k);    spend[m] = rng.normal(60, 15, k)
            recency[m] = rng.exponential(25, k); disc[m] = rng.beta(6, 2, k)
        elif g == 1: # mid-age, high income, big spenders
            age[m] = rng.normal(40, 5, k);  income[m] = rng.normal(95, 15, k)
            freq[m] = rng.poisson(14, k);   spend[m] = rng.normal(220, 40, k)
            recency[m] = rng.exponential(10, k); disc[m] = rng.beta(2, 6, k)
        elif g == 2: # middle, regular
            age[m] = rng.normal(35, 6, k);  income[m] = rng.normal(55, 10, k)
            freq[m] = rng.poisson(6, k);    spend[m] = rng.normal(110, 25, k)
            recency[m] = rng.exponential(30, k); disc[m] = rng.beta(3, 4, k)
        else:        # older, low activity / churn-risk
            age[m] = rng.normal(55, 7, k);  income[m] = rng.normal(60, 12, k)
            freq[m] = rng.poisson(2, k);    spend[m] = rng.normal(70, 20, k)
            recency[m] = rng.exponential(90, k); disc[m] = rng.beta(2, 5, k)
    df = pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Age": age.round(),
        "Gender": rng.choice(["Male", "Female"], n),
        "AnnualIncome_k": income.round(1),
        "PurchaseFrequency": freq,            # orders in last 12 months
        "AvgOrderValue": spend.round(2),      # currency units
        "DaysSinceLastPurchase": recency.round(),
        "DiscountUsageRate": disc.round(2),   # share of orders using a discount
    })
    # inject a little real-world mess
    df.loc[rng.choice(n, 25, replace=False), "AnnualIncome_k"] = np.nan
    df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)  # duplicates
    return df

df = make_data()
print("Raw shape:", df.shape)

# ---------------------------------------------------------------- 2. CLEAN
df = df.drop_duplicates(subset="CustomerID").copy()
df["AnnualIncome_k"] = df["AnnualIncome_k"].fillna(df["AnnualIncome_k"].median())
df["Age"] = df["Age"].clip(18, 80)
df = df[df["AvgOrderValue"] > 0]
print("Clean shape:", df.shape)

# ---------------------------------------------------------------- 3. FEATURES
df["TotalSpend"] = df["PurchaseFrequency"] * df["AvgOrderValue"]     # Monetary
df["Gender_code"] = (df["Gender"] == "Female").astype(int)

features = ["Age", "AnnualIncome_k", "PurchaseFrequency", "AvgOrderValue",
            "DaysSinceLastPurchase", "DiscountUsageRate", "TotalSpend"]

# quick EDA charts
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for a, col in zip(ax.ravel(), features):
    sns.histplot(df[col], kde=True, ax=a, color="#2563eb")
    a.set_title(col)
ax.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig(f"{CHARTS}/01_distributions.png", dpi=130); plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature correlation"); plt.tight_layout()
plt.savefig(f"{CHARTS}/02_correlation.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 4. CHOOSE k
X = StandardScaler().fit_transform(df[features])
ks = range(2, 10)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(list(ks), inertia, "o-"); ax[0].set_title("Elbow method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(list(ks), sil, "o-", color="green"); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig(f"{CHARTS}/03_choose_k.png", dpi=130); plt.close()

# Silhouette alone favours k=2 (just "big vs small"), which is too coarse for marketing.
# We pick k=4: visible elbow, decent silhouette, and four actionable segments.
best_k = 4
print("Silhouette scores:", dict(zip(ks, np.round(sil, 3))))
print("Chosen k:", best_k)

# ---------------------------------------------------------------- 5. FIT
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
df["Cluster"] = km.labels_
profile = df.groupby("Cluster")[features].mean().round(1)
profile["Customers"] = df["Cluster"].value_counts().sort_index()
profile["Share_%"] = (profile["Customers"] / len(df) * 100).round(1)
print("\nSegment profile:\n", profile)

# rule-based names from the profile (each name is used once)
names = {}
remaining = set(profile.index)
vip = profile.loc[list(remaining), "TotalSpend"].idxmax(); names[vip] = "VIP / High-value"; remaining.discard(vip)
risk = profile.loc[list(remaining), "DaysSinceLastPurchase"].idxmax(); names[risk] = "At-risk / Lapsing"; remaining.discard(risk)
deal = profile.loc[list(remaining), "DiscountUsageRate"].idxmax(); names[deal] = "Deal seekers"; remaining.discard(deal)
for c in remaining: names[c] = "Regular / Steady"
profile["Segment"] = pd.Series(names)
df["Segment"] = df["Cluster"].map(profile["Segment"])

actions = {
    "VIP / High-value": "Loyalty perks, early access, premium bundles",
    "At-risk / Lapsing": "Win-back emails, personal offers, feedback survey",
    "Deal seekers": "Coupons, flash sales, clearance alerts",
    "Regular / Steady": "Cross-sell, subscription / membership nudges",
}
profile["Suggested_action"] = profile["Segment"].map(actions)

# ---------------------------------------------------------------- 6. VISUALS
pca = PCA(n_components=2, random_state=42)
pts = pca.fit_transform(X)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=pts[:, 0], y=pts[:, 1], hue=df["Segment"], palette="Set2", s=25, alpha=0.8)
plt.title(f"Customer segments (PCA view, k={best_k})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
plt.tight_layout(); plt.savefig(f"{CHARTS}/04_segments_pca.png", dpi=130); plt.close()

plt.figure(figsize=(7, 4.5))
order = df["Segment"].value_counts().index
sns.countplot(data=df, y="Segment", order=order, palette="Set2", hue="Segment", legend=False)
plt.title("Customers per segment"); plt.tight_layout()
plt.savefig(f"{CHARTS}/05_segment_sizes.png", dpi=130); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for a, col in zip(ax.ravel(), ["TotalSpend", "PurchaseFrequency", "DaysSinceLastPurchase",
                               "Age", "AnnualIncome_k", "DiscountUsageRate"]):
    sns.boxplot(data=df, x="Segment", y=col, ax=a, palette="Set2", hue="Segment", legend=False)
    a.set_title(col); a.set_xlabel(""); a.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(f"{CHARTS}/06_segment_characteristics.png", dpi=130); plt.close()

# normalised heatmap of segment means
heat = profile.set_index("Segment")[features]
heat = (heat - heat.min()) / (heat.max() - heat.min())
plt.figure(figsize=(9, 4))
sns.heatmap(heat, annot=profile.set_index("Segment")[features].round(0), fmt="",
            cmap="YlGnBu", cbar_kws={"label": "relative level"})
plt.title("Segment fingerprint"); plt.tight_layout()
plt.savefig(f"{CHARTS}/07_segment_heatmap.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 7. SAVE
df.to_csv(os.path.join(OUT, "customers_segmented.csv"), index=False)
profile.to_csv(os.path.join(OUT, "segment_profile.csv"))
print("\nSaved: customers_segmented.csv, segment_profile.csv, charts/*.png")
print(profile[["Segment", "Customers", "Share_%", "Suggested_action"]])
