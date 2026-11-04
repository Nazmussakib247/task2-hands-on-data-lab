"""Hands-on data lab using the real Iris dataset from the UCI repository.

Run from any directory with: python analyze_iris.py
Outputs are written inside this project folder.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / 'data'
FIG_DIR = BASE / 'figures'
OUT_DIR = BASE / 'outputs'
for folder in (FIG_DIR, OUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

columns = ['sepal_length_cm', 'sepal_width_cm', 'petal_length_cm', 'petal_width_cm', 'species']
features = columns[:4]
df = pd.read_csv(DATA_DIR / 'iris.data', header=None, names=columns, skip_blank_lines=True)
for col in features:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df['species'] = df['species'].astype('string').str.strip().str.replace('Iris-', '', regex=False).str.lower()
missing_before = int(df.isna().any(axis=1).sum())
df = df.dropna(subset=columns).copy()
invalid_measurements = int((df[features] <= 0).any(axis=1).sum())
duplicate_rows = int(df.duplicated().sum())
df.to_csv(DATA_DIR / 'iris_clean.csv', index=False)

species_counts = df['species'].value_counts().sort_index()
summary = df.groupby('species')[features].agg(['mean', 'median', 'std']).round(3)
summary.columns = [f'{feature}_{stat}' for feature, stat in summary.columns]
summary.to_csv(OUT_DIR / 'species_summary.csv')
corr = df[features].corr().round(3)
corr.to_csv(OUT_DIR / 'feature_correlations.csv')

sns.set_theme(style='whitegrid', context='notebook', font_scale=0.95)
fig, ax = plt.subplots(figsize=(8.4, 5.2))
sns.scatterplot(data=df, x='petal_length_cm', y='petal_width_cm', hue='species', palette='viridis', s=60, alpha=0.85, ax=ax)
ax.set(title='Iris petal measurements by species', xlabel='Petal length (cm)', ylabel='Petal width (cm)')
fig.tight_layout(); fig.savefig(FIG_DIR / 'petal_scatter.png', dpi=180); plt.close(fig)

long = df.melt(id_vars='species', value_vars=features, var_name='feature', value_name='measurement_cm')
fig, ax = plt.subplots(figsize=(10, 5.7))
sns.boxplot(data=long, x='feature', y='measurement_cm', hue='species', palette='Set2', ax=ax)
ax.set(title='Feature distributions by species', xlabel='Measurement', ylabel='Length / width (cm)')
ax.tick_params(axis='x', rotation=15)
fig.tight_layout(); fig.savefig(FIG_DIR / 'feature_boxplots.png', dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.0, 5.4))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', center=0, square=True, ax=ax, cbar_kws={'label': 'Pearson correlation'})
ax.set_title('Correlation among Iris measurements')
fig.tight_layout(); fig.savefig(FIG_DIR / 'correlation_heatmap.png', dpi=180); plt.close(fig)

petal_means = df.groupby('species')['petal_length_cm'].mean().sort_values()
fig, ax = plt.subplots(figsize=(7.4, 4.8))
sns.barplot(x=petal_means.index, y=petal_means.values, hue=petal_means.index, palette='viridis', legend=False, ax=ax)
ax.set(title='Mean petal length by species', xlabel='Species', ylabel='Mean petal length (cm)')
fig.tight_layout(); fig.savefig(FIG_DIR / 'mean_petal_length.png', dpi=180); plt.close(fig)

print(f'Clean dataset shape: {df.shape}')
print(f'Rows removed for missing required values: {missing_before}')
print(f'Exact duplicate measurement rows (retained): {duplicate_rows}')
print(f'Rows with non-positive measurements: {invalid_measurements}')
print('Species counts:')
print(species_counts.to_string())
print('Mean petal length (cm):')
print(petal_means.round(2).to_string())
print(f"Petal length–width correlation: {df['petal_length_cm'].corr(df['petal_width_cm']):.3f}")
print(f'Outputs: {OUT_DIR} and {FIG_DIR}')
