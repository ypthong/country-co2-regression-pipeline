# country-co2-regression-pipeline
Machine learning regression pipeline estimating national annual $CO_2$ emissions across 3,444 country-year records (OWID &amp; World Bank) using Histogram Gradient Boosting ($R^2 = 0.946$).
# National CO₂ Emissions Estimation Using Machine Learning (MA0218)

A machine learning regression pipeline estimating annual national fossil-fuel and industrial CO₂ emissions (million tonnes, excluding land-use change) using economic, energy, demographic, and environmental indicators.

> **Note:** This project estimates same-year national emissions from structural indicators rather than forecasting future time-series trajectories.

## Key Results (2018–2020 Holdout Test)

| Model | Predictor Set | R² | RMSLE | MAE (Mt) |
| :--- | :--- | :---: | :---: | :---: |
| **Histogram Gradient Boosting (Tuned)** | **Set C (10 predictors)** | **0.946** | **0.169** | **29.71** |
| Ridge Regression | Set A (GDP + Population) | 0.596 | 0.587 | 102.92 |
| Dummy Median Baseline | — | -0.042 | 1.895 | 206.98 |

* **Primary Energy Impact:** Adding primary energy consumption to GDP and population reduced 4-fold country-grouped CV RMSLE by ~42% (from `0.576` to `0.335`).
* **Energy Mix Value:** Adding renewable, coal, and gas electricity shares further reduced CV RMSLE by ~14%.
* **Top Drivers:** Permutation importance confirmed primary energy consumption as the dominant predictor, followed by real GDP, population, and coal electricity share.

## Data & Preprocessing Pipeline
* **Sources:** Merged **Our World in Data (OWID)** and **World Bank** indicators by country ISO code and year (`2000–2020`), yielding **3,444 valid country-year rows** (`2,952` train rows for 2000–2017; `492` test rows for 2018–2020).
* **Target Transformation:** Applied $\log(1 + \text{CO}_2)$ transformation to handle heavy right-skewness from extreme emitters.
* **Feature Selection & Leakage Prevention:**
  * Screened 17 candidate indicators down to **10 final predictors** based on coverage, relevance, and collinearity.
  * Removed redundant indicators such as *urban growth* due to high rank overlap with *population growth* (Spearman $\rho \approx 0.88$).
  * Applied **training-fold median imputation** inside cross-validation to prevent data leakage (max predictor missingness: 3.7%).

## Model Validation & Tuning
Evaluated **Ridge Regression**, **Random Forest**, and **Histogram Gradient Boosting** across three nested feature sets (**Set A**: 2 features, **Set B**: 3 features, **Set C**: 10 features) using **4-fold country-grouped cross-validation (`GroupKFold`)** to ensure generalization to unseen countries. Tuned hyperparameters via `RandomizedSearchCV` (`learning_rate=0.04`, `max_iter=220`, `max_leaf_nodes=10`, `min_samples_leaf=10`).

![Model Comparison](outputs/05_abc_model_comparison.png)
![Predictions and Residuals](outputs/07_final_predictions_and_residuals.png)
![Feature Importance](outputs/08_individual_importance.png)

## Repository Structure
```text
├── data/
│   ├── owid_co2.csv
│   ├── world_bank_climate.csv
│   └── geographic_region_lookup.csv
├── outputs/
│   ├── cleaned_country_year_data.csv
│   ├── final_regression_model.joblib
│   └── *.png / *.csv / run_settings.json
├── MA0218_CO2_Regression.ipynb
└── DSAI Presentation.pdf
```
## Credits
### Team CO2DE (NTU MA0218)
* **Johnathan Thong:** Dataset merging & cleaning, missing-value imputation, Spearman correlation analysis, and feature selection
* **Jovin:** Research framing, dataset sourcing, and exploratory data analysis (EDA)
* **Jonathan:** Model development, nested feature-set comparisons, cross-validation, and hyperparameter tuning
* **Wee Tung:** Holdout evaluation, residual diagnostics, and permutation feature importance
