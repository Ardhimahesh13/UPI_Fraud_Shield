# 🛡️ UPI Fraud Shield — End-to-End Real-Time Fraud Detection

An end-to-end Machine Learning system that scores Indian UPI transactions in real time, routes them through a **3-tier Decision Engine (`Allow` / `Smart Hold` / `Block`)**, and generates plain-English **SHAP customer alerts** inside an interactive **Streamlit** dashboard.

---

## 📌 Pipeline Architecture

1. **Raw UPI Dataset (228,000 rows, 1.45% fraud):** Intentionally noisy transaction logs featuring mixed timestamp formats, payment-retry duplicates, casing inconsistencies, missing values, and embedded UPI scam patterns (odd-hour drains, collect-request scams, and velocity bursts).
2. **Data Cleaning & Chronological Splitting:** Deduplicated exact and retry logs, standardized text/timestamps, removed corrupt `<= 0` amounts, preserved missing-device risk flags, and applied a strict **80/20 time-ordered split** to prevent future data leakage.
3. **Leakage-Free Behavioral Feature Engineering:**
   - **Spending Baseline:** `user_avg_amount` and `amount_to_avg_ratio` computed strictly from *past* transactions (`cumsum` / `cumcount`).
   - **Temporal & Velocity Signals:** `is_odd_hour` (12 AM–4 AM), `mins_since_last_txn`, and `is_rapid_txn` ($\le 5$ mins).
   - **Entity & Scam Signals:** `is_new_payee`, `is_new_device`, and `is_high_round_amount`.
4. **Modeling & Evaluation:** Benchmarked **Logistic Regression** (`class_weight="balanced"`) against **LightGBM** (`scale_pos_weight`) using **PR-AUC** and false-positive reduction rather than accuracy.
5. **Decision Engine + SHAP Explainability:**
   - **Risk Score `< 0.35`** → `Allow` (Instant approval)
   - **Risk Score `0.35 – 0.75`** → `Smart Hold` (OTP / cooling period + SHAP reasons)
   - **Risk Score `> 0.75`** → `Block` (Immediate block + SHAP customer alert)
6. **Streamlit Live Monitor:** Interactive bank-analyst interface covering all 28 Indian States & 8 Union Territories with a one-click form reset.

---

## 📊 Model Evaluation (Chronological Test Set: 44,773 Transactions)

| Metric | Logistic Regression (Baseline) | LightGBM (Final Model) | Improvement |
| :--- | :---: | :---: | :---: |
| **PR-AUC** | `0.9873` | **`0.9973`** | `+0.0100` |
| **ROC-AUC** | `0.9998` | **`0.9999`** | `+0.0001` |
| **Fraud Precision** | `80.04%` | **`96.34%`** | `+16.30%` |
| **Fraud Recall** | `98.90%` | **`97.93%`** | Balanced |
| **False Positives (Blocked Legit Users)** | `179` | **`27`** | **-84.9% fewer false declines** |

> *Note: Trained and evaluated on a synthetic 228k-row UPI dataset engineered with realistic gray-area overlap (hard negatives and stealthy daytime fraud) to demonstrate end-to-end leakage-free ML engineering, threshold tiering, and explainability.*

---

## 🗂️ Repository Structure

```text
upi-fraud-shield/
├── app/
│   └── streamlit_app.py              # Live fraud monitor UI with SHAP alerts
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb     # Data cleaning, deduplication & hourly fraud EDA
│   ├── 02_feature_engineering.ipynb  # Leakage-free behavioral feature engineering
│   ├── 03_modeling_and_evaluation.ipynb # Logistic Regression vs LightGBM & PR-AUC
│   └── 04_decision_engine_and_shap.ipynb # 3-tier thresholding & SHAP reason codes
├── models/                           # Saved LightGBM model & feature schema (.pkl)
├── data/                             # Raw & processed datasets (gitignored)
├── requirements.txt
└── README.md



## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/Ardhimahesh13/upi-fraud-shield.git](https://github.com/Ardhimahesh13/upi-fraud-shield.git)
cd upi-fraud-shield

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit Live Fraud Monitor
streamlit run app/streamlit_app.py
```

## 🛠️ Tech Stack

* **Data & ML:** Python, Pandas, NumPy, Scikit-learn, LightGBM
* **Explainability:** SHAP (`TreeExplainer`)
* **Visualization & UI:** Matplotlib, Seaborn, Streamlit

**Working Link :** https://tn4fjopj4wvt8mhte3mjw3.streamlit.app/
