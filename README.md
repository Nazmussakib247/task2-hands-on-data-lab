# Task 2 — Hands-On Data Lab

Prepared by Nazmus Sakib.

In this project, I built a reproducible Python lab for loading, checking, transforming, summarizing, and visualizing the Iris dataset.

## Dataset and attribution

I used the real Iris dataset downloaded from the UCI Machine Learning Repository. It contains 150 flower records, four measurements in centimetres, and three species labels. I included the raw UCI data file and its description in `data/`. The dataset is attributed to R. A. Fisher (1936), is hosted by UCI, and is available under CC BY 4.0. Please retain this attribution when reusing the data.

Source: https://archive.ics.uci.edu/dataset/53/iris  
DOI: https://doi.org/10.24432/C56C76

## Environment

Requires Python 3.10 or newer. From the project folder:

```bash
python -m venv .venv
# Activate .venv for your operating system
pip install -r requirements.txt
```

## Run the lab

```bash
python analyze_iris.py
jupyter lab
```

I opened `Task2_Hands_On_Data_Lab.ipynb` in Jupyter and ran its cells. The script writes a cleaned CSV to `data/iris_clean.csv`, summary tables to `outputs/`, and visualizations to `figures/`.

## Exercises covered

- Inspect the raw file, dimensions, column types, class counts, and missing values.
- Convert and normalize fields; validate measurements and count exact duplicate rows.
- Reshape the data and calculate grouped descriptive statistics.
- Create a species scatter plot, feature box plots, correlation heatmap, and mean-petal-length bar chart.

I found three exact duplicate measurement rows and retained them because the source has no specimen identifier proving that matching measurements are the same plant. My analysis is descriptive; association is not causation, and this classic dataset should not be treated as representative of all iris plants.

All rights reserved by Nazmus Sakib.
