# 🧹 Auto Data Cleaning Tool

> **MSc Data Science Project** — Automated data quality detection and cleaning pipeline with an interactive Streamlit UI.

---

## 📋 Project Overview

Upload any CSV or Excel file and this tool will:

1. **Analyse** the dataset structure (shape, dtypes, statistics)
2. **Detect** missing values, outliers, duplicates, and dtype issues
3. **Recommend** specific cleaning actions with explanations
4. **Auto-clean** with one click — or apply fixes selectively
5. **Export** the cleaned dataset as CSV or Excel

---

## 🗂️ Project Structure

```
Auto-Data-Cleaning/
│
├── data/                     # Place sample datasets here
│
├── notebooks/                # Jupyter notebooks for exploration
│
├── src/
│   ├── data_loader.py        # File ingestion (CSV/Excel), EDA helpers
│   ├── missing_handler.py    # Missing value detection and imputation
│   ├── outlier_detector.py   # IQR & Z-score outlier detection + visualisation
│   ├── suggestion_engine.py  # Rule-based cleaning recommendation engine
│   └── cleaner.py            # Orchestrates the full auto-cleaning pipeline
│
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone / Download the project

```bash
cd Auto-Data-Cleaning
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🔬 Module Reference

### `data_loader.py`
| Function | Description |
|---|---|
| `load_file(file_obj, filename)` | Load CSV or Excel with robust encoding detection |
| `get_dataset_overview(df)` | Shape, dtypes, numeric/categorical cols, memory |
| `get_summary_statistics(df)` | Extended `describe()` with skewness & kurtosis |

### `missing_handler.py`
| Function | Description |
|---|---|
| `get_missing_report(df)` | Per-column null counts and percentages |
| `apply_missing_strategy(df, col, strategy)` | Apply a single strategy (mean/median/mode/drop/ffill/bfill) |
| `auto_fill_missing(df)` | Rule-based bulk imputation |

### `outlier_detector.py`
| Function | Description |
|---|---|
| `detect_outliers_iqr(series)` | Boolean mask — IQR method |
| `detect_outliers_zscore(series)` | Boolean mask — Z-score method |
| `get_outlier_report(df, method)` | Per-column outlier report |
| `handle_outliers(df, col, action)` | Cap (Winsorise) or remove outliers |

### `suggestion_engine.py`
| Function | Description |
|---|---|
| `generate_suggestions(df, ...)` | Returns a list of `Suggestion` objects |
| `format_suggestion_for_display(s)` | UI-ready dict |

**Suggestion Rules:**
| Condition | Recommendation |
|---|---|
| Missing > 50% | Drop column |
| Missing 10–50%, numeric, high skew | Fill with median |
| Missing 10–50%, numeric, low skew | Fill with mean |
| Missing ≤ 10%, categorical | Fill with mode |
| Outliers > 5% | Cap (Winsorise) |
| Object col, 80%+ parseable as numeric | Convert dtype |
| Column has ≤ 1 unique value | Drop (constant) |
| \|Skew\| > 2× threshold | Consider log transform |

### `cleaner.py`
| Function | Description |
|---|---|
| `auto_clean(df, ...)` | Full pipeline: dtypes → duplicates → missing → outliers |
| `apply_suggestions(df, suggestions, indices)` | Apply selected suggestions |

---

## 📊 Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scipy` | Z-score calculation |
| `plotly` | Interactive visualisations |
| `seaborn` / `matplotlib` | Statistical plots |
| `scikit-learn` | (Extensible — for future ML imputation) |
| `streamlit` | Web UI |
| `openpyxl` | Excel read/write |

---

## 🧪 Testing with Sample Data

Place any `.csv` or `.xlsx` file in the `data/` folder and upload it through the UI.

You can generate a synthetic dirty dataset:

```python
import pandas as pd
import numpy as np

np.random.seed(42)
n = 300

df = pd.DataFrame({
    "Age":      np.where(np.random.rand(n) < 0.1, np.nan, np.random.randint(18, 80, n)),
    "Salary":   np.where(np.random.rand(n) < 0.15, np.nan, np.random.normal(50000, 15000, n)),
    "City":     np.random.choice(["London", "Paris", "Berlin", None], n),
    "Score":    np.concatenate([np.random.normal(70, 10, n-5), [200, 250, -50, 300, -100]]),
    "Category": np.random.choice(["A", "B", "C"], n),
})

df = pd.concat([df, df.iloc[:10]])  # add duplicates
df.to_csv("data/sample_dirty.csv", index=False)
print("Sample dataset created: data/sample_dirty.csv")
```

---

## 🎓 Academic Notes

This project demonstrates:
- **EDA automation** — systematic dataset profiling
- **Robust imputation strategies** — skewness-aware mean vs. median selection
- **Statistical outlier detection** — IQR and Z-score methods
- **Rule-based expert systems** — the `suggestion_engine` pattern
- **Software engineering** — clean module separation, type hints, docstrings

---

## 📄 License

MIT — free for academic and personal use.
