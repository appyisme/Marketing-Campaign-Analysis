# Bank Marketing Campaign Analysis

A data analysis project exploring customer conversion patterns from a real-world bank telemarketing campaign. Built using Python and Pandas, with visualisations in Matplotlib and Seaborn.

---

## Project overview

This project analyses 45,211 customer records from a Portuguese bank's phone marketing campaign to answer one core business question:

> **Who converts, why, and when should the bank call them?**

The dataset is sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) and is widely used in published academic research — making it a credible, real-world foundation for analysis.

---

## Key findings

| Finding | Detail |
|---|---|
| Overall conversion rate | 11.3% |
| Best months to campaign | March, September, October |
| Highest converting job types | Students and retirees |
| Strongest predictor | Call duration — converted customers had 3x longer calls |
| Best contact method | Cellular outperforms telephone |
| Model AUC score | 0.93 (Random Forest) |

---

## Business recommendations

1. **Train agents on call quality, not call volume** — Longer, meaningful conversations drive conversions. The data shows converted customers averaged significantly more time on the phone.

2. **Concentrate campaign budget in March, September, and October** — These months show 2–3x higher conversion rates. May has the most calls but one of the lowest conversion rates — those resources should be reallocated.

3. **Build targeted outreach lists by job type** — Students and retirees convert at nearly 2.5x the overall average. Filtering call lists by these segments before a campaign launches will improve efficiency immediately.

4. **Switch remaining landline outreach to mobile** — Cellular contact has a measurably higher conversion rate. Any agents still using telephone for a segment of their outreach should move to cellular.

5. **Re-engage previous campaign contacts** — Customers contacted in prior campaigns convert at higher rates. A warm re-contact list should be prioritised over cold outreach.

---

## Tools and libraries

- **Python 3.x**
- **Pandas** — data loading, cleaning, and transformation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — data visualisation
- **Scikit-learn** — machine learning (Logistic Regression, Random Forest)
- **Jupyter Notebook** — development environment

---

## Project structure

```
marketing-campaign-analysis/
├── data/
│   └── bank-additional-full.csv       # Raw dataset (UCI Bank Marketing)
├── notebooks/
│   └── analysis.ipynb                 # Full analysis notebook
├── outputs/
│   ├── conversion_by_age.png
│   ├── conversion_by_month.png
│   ├── duration_vs_outcome.png
│   ├── correlation_heatmap.png
│   └── feature_importance.png
└── README.md
```

---

## How to run

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/marketing-campaign-analysis.git
cd marketing-campaign-analysis
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

**3. Download the dataset**

Go to the [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), download `bank-additional-full.csv`, and place it in the `data/` folder.

**4. Run the notebook**
```bash
jupyter notebook notebooks/analysis.ipynb
```

Run all cells top to bottom using **Kernel → Restart & Run All**.

---

## Dataset details

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository |
| Records | 45,211 |
| Features | 17 input + 1 target |
| Target column | `y` — whether the client subscribed (yes/no) |
| Class balance | 89% No, 11% Yes |
| Separator | Semicolon (`;`) |

**Key columns used in analysis:**

- `age` — customer age
- `job` — type of job
- `month` — last contact month
- `duration` — last call duration (seconds)
- `campaign` — number of contacts in this campaign
- `poutcome` — outcome of previous campaign
- `contact` — contact communication type
- `y` — target: did the client subscribe?

---

## Model performance

Two models were trained and compared on an 80/20 train-test split with stratification to handle class imbalance:

| Model | AUC Score |
|---|---|
| Logistic Regression | ~0.79 |
| Random Forest | ~0.93 |

**Why AUC and not accuracy?**
The dataset has an 89/11 class imbalance — a model predicting "No" for every customer would achieve 89% accuracy while being completely useless. AUC-ROC measures the model's ability to rank likely-yes customers above likely-no customers, which is the metric that actually matters for this business problem.

**Top 5 features by importance (Random Forest):**
1. `duration` — call length
2. `month` — contact month
3. `age` — customer age
4. `poutcome` — previous campaign outcome
5. `job` — employment type

---

## About

Built as a portfolio project to demonstrate end-to-end data analysis skills — from raw data cleaning through to actionable business recommendations.

**Skills demonstrated:** data cleaning, exploratory data analysis, feature engineering, classification modelling, business communication of results.
