# ITAI 2277 – AI Applications Portfolio

**Name:** Taki Eddine Boubekri  |  **Course:** ITAI 2277, Houston Community College (Fall 2026)
**Contact:** [LinkedIn](https://www.linkedin.com/in/taki-boubekri-b35953310/)  |  [GitHub: Anis93u (AnisCodes)](https://github.com/Anis93u)

Applied machine learning portfolio centered on the **ZipCost** capstone: an estimator of non-mortgage monthly living costs across 279 ZIP codes in Harris, Fort Bend and Galveston counties.

## Featured project: ZipCost (team capstone)

| | |
|---|---|
| **Live app** | https://zipcost.streamlit.app |
| **Team repo** | https://github.com/BrandonLee-98/living-expense-capstone |
| **Team** | Brandon Matias, Jonah Joseph, Khadijah Patience, Taki Eddine Boubekri |

### What the project covers
1. **Data engineering** – merged 14 public datasets (HUD ZIP crosswalk, USDA food plans, utility tariffs, MUD rules, TWIA zones, FEMA flood history, Census growth) into one clean SQLite/Parquet store for 279 ZIP codes.
2. **Clustering** – grouped ZIPs into 4 neighborhood archetypes (urban, suburban MUD, coastal, transitional).
3. **Modeling** – multi-output XGBoost estimating food, electricity, water, gas and HOA costs.
4. **Inference layer** – [`phase3-inference/DataPipeline.py`](phase3-inference/DataPipeline.py): ZIP validation, cached loading, automatic county-baseline fallback, latency benchmark.
5. **Interpretability & diagnostics** – SHAP for all five models; R², MAE, RMSE and residual plots.
6. **Deployed app** – Streamlit app with nearby cheaper-ZIP scan and a 1-click PDF brief written by GPT-4o-mini (ReportLab).

### Key results
| Target | R² | MAE ($) | RMSE ($) |
|---|---|---|---|
| Food | 1.000 | 0.00 | 0.00 |
| Electricity | 0.996 | 1.66 | 1.92 |
| Water | 1.000 | 0.00 | 0.00 |
| Gas | 0.996 | 0.12 | 0.14 |
| HOA / Maintenance | 0.960 | 6.47 | 18.71 |

**Findings:** tax rate and food CPI scalar had zero SHAP in every model (unused inputs); HOA is the weakest target because the model lacks a county feature. **Caveat:** the original test split was unavailable, so reference values were rebuilt from cost schedules. These are diagnostics, not a held-out test score.

## Repository layout
```
.
├── README.md
├── presentation/Pf_TakiEddineBoubekri_ITAI_2277.pdf
├── zipcost-capstone/ZipCost_Capstone.pptx
├── phase3-inference/DataPipeline.py
├── phase3-diagnostics/
│   ├── Phase03_SHAP_and_Residual_Diagnostics.ipynb
│   ├── model_metrics.csv
│   └── figures/            # unzip Phase03_figures.zip here
├── assignments/            # other course assignments (add yours)
├── notes/                  # notes on key topics (add yours)
└── resources.md            # links to resources you used
```

## Tools & concepts
Python, pandas, NumPy, SciPy, SQLite, joblib, XGBoost, scikit-learn (clustering, `MultiOutputRegressor`), SHAP, matplotlib, Streamlit, Altair, OpenAI API, ReportLab, fault-tolerant inference design.

## Resources
- Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions (SHAP)*
- Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*
