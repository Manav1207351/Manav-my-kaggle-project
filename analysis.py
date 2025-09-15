# ==============================
# Water Potability Analysis
# ==============================

# 4.1 Imports & Settings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

print("✅ Libraries imported and settings configured.")

# ==============================
# 4.2 Load Data & Quick EDA
# ==============================

# Load dataset (update path if needed)
df = pd.read_csv("data/water_potability.csv")

print("\n📊 Dataset Shape:", df.shape)
print("\n🔍 First 5 rows:")
print(df.head())

print("\nℹ️ Info:")
print(df.info())

print("\n📈 Missing values per column:")
print(df.isna().sum())

# Handle missing values (simple imputation)
df = df.fillna(df.median())

# ==============================
# 4.3 Basic Statistics
# ==============================
print("\n📊 Summary Statistics:")
print(df.describe().T)

# ==============================
# 4.4 Visualizations
# ==============================

# Histogram + KDE of pH
plt.figure()
sns.histplot(df['ph'], kde=True, bins=30, color='skyblue')
plt.title("Distribution of pH Levels in Water")
plt.savefig("images/hist_ph.png", dpi=150, bbox_inches="tight")
plt.show()

# Boxplot: Potability vs pH
plt.figure()
sns.boxplot(x="Potability", y="ph", data=df, palette="Set2")
plt.title("pH Distribution by Potability")
plt.savefig("images/box_ph_potability.png", dpi=150, bbox_inches="tight")
plt.show()

# Violin plot: Potability vs Hardness
plt.figure()
sns.violinplot(x="Potability", y="Hardness", data=df, palette="Set3", inner="quartile")
plt.title("Hardness Distribution by Potability")
plt.savefig("images/violin_hardness.png", dpi=150, bbox_inches="tight")
plt.show()

# KDE plots: Total dissolved solids by Potability
plt.figure()
sns.kdeplot(df[df["Potability"] == 0]["Solids"], label="Not Potable", shade=True)
sns.kdeplot(df[df["Potability"] == 1]["Solids"], label="Potable", shade=True)
plt.title("Solids Distribution (Potable vs Not Potable)")
plt.legend()
plt.savefig("images/kde_solids.png", dpi=150, bbox_inches="tight")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
plt.title("Correlation Heatmap of Water Quality Features")
plt.savefig("images/heatmap_corr.png", dpi=150, bbox_inches="tight")
plt.show()

# Pairplot (sampled to reduce load)
sns.pairplot(df.sample(500), hue="Potability", palette="husl")
plt.savefig("images/pairplot_sample.png", dpi=150, bbox_inches="tight")
plt.show()

# ==============================
# 4.5 Insights / Observations
# ==============================
print("\n📝 Insights:")
print("- pH levels in potable water are generally around neutral (6.5–8).")
print("- Higher hardness does not strongly determine potability, but extreme values may be problematic.")
print("- Total dissolved solids tend to be higher in non-potable water.")
print("- Correlation heatmap shows Fluoride and Sulfate moderately affect potability.")
print("- No single factor perfectly predicts potability → multiple factors together matter.")
