# Restaurant Rating Prediction Using Machine Learning

**End-to-End Predictive Analytics & Machine Learning Application**  
**Live App:** https://restaurant-rating-prediction-statypkdmm7nnsaue9utmg.streamlit.app/  
**Dataset:** Zomato Bangalore Restaurants Dataset (`51,717` raw records -> `9,507` unique rated restaurants)  
**Tech Stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SciPy, Statsmodels, mlxtend, Streamlit, Plotly, Joblib

---

## 1. Abstract
Online food discovery platforms such as Zomato host tens of thousands of restaurants whose aggregate ratings strongly influence consumer dining decisions. This project presents an end-to-end **Restaurant Rating Prediction** system built using foundational Predictive Analytics and Machine Learning algorithms. Starting from `51,717` raw Zomato Bangalore listings, leakage-free preprocessing removes `39,218` duplicate cross-page listings (`name + address`), filters unrated entries, excludes review-text rating leakage (`reviews_list`), and transforms `11` engineered numeric and categorical features into `95` standardized/one-hot-encoded attributes. We develop and compare three major supervised and unsupervised paradigms: **Regression** (Simple Linear, Multiple Linear, Polynomial Degree-2, MLP, Bagging, AdaBoost, Gradient Boosting, Random Forest), **Classification** (`Low Rated < 3.5`, `Average Rated 3.5–3.9`, `Highly Rated >= 4.0` using KNN, Naive Bayes, Decision Tree, SVM, MLP, Bagging, AdaBoost, Gradient Boosting, Random Forest), and **Unsupervised Pattern Discovery** (K-Means with random initialization & Elbow Method, Hierarchical Agglomerative Clustering across Single/Complete/Average/Centroid linkages, PCA dimensionality reduction, and Apriori Market Basket Analysis). All models are persisted using `joblib` and served through a 7-page interactive **Streamlit + Plotly** dashboard.

---

## 2. Introduction
Digital restaurant platforms generate large volumes of structured metadata—price for two, customer votes, cuisines, dining format, online ordering, table booking, and neighborhood zones. Predicting a restaurant's aggregate rating and understanding which operational factors drive higher ratings helps both **restaurateurs** (pricing, service choices, cuisine combinations) and **platforms** (search ranking, cold-start estimation, customer segmentation). Unlike black-box deep learning pipelines, this project emphasizes transparent, syllabus-aligned statistical and classical machine learning methods, comparing linear, distance-based, probabilistic, tree-based, neural, and ensemble models on identical stratified train/test splits.

---

## 3. Problem Statement
Given pre-rating restaurant attributes (cost for two, vote volume, city zone, cuisines, restaurant type, service availability), build a leakage-free machine learning system that:
1. Predicts the **exact numerical aggregate rating** (`1.8` to `4.9`) via Regression.
2. Classifies restaurants into **Low Rated** (`< 3.5`), **Average Rated** (`3.5 <= rating < 4.0`), or **Highly Rated** (`>= 4.0`).
3. Segments restaurants into meaningful **business clusters** and discovers **frequent cuisine/attribute association rules**.
4. Delivers real-time predictions and visual analytics through an interactive Python dashboard without retraining at runtime.

---

## 4. Objectives
- Perform rigorous data inspection, missing-value analysis, outlier inspection (IQR), duplicate removal, and leakage-free preprocessing.
- Implement and compare Simple Linear, Multiple Linear, Polynomial Regression, and OLS statistical inference.
- Implement and compare KNN, Naive Bayes, Decision Tree, and SVM classifiers using Accuracy, Precision, Recall, F1 Score, Log Loss, ROC-AUC, and Confusion Matrices.
- Segment restaurants via K-Means (`init="random"`, Elbow Method) and Hierarchical Clustering (Single, Complete, Average, Centroid linkages), and mine cuisine/service rules with Apriori.
- Visualize high-dimensional data using Principal Component Analysis (PCA) and evaluate Feedforward Multi-Layer Perceptrons (MLP Regressor & Classifier).
- Analyze the Bias-Variance Trade-off and compare Bagging, Boosting, and Random Forest ensembles.

---

## 5. Scope of the Project
- **In Scope:** Classical ML regression, multi-class classification, clustering, association rule mining, PCA visualization, MLP neural networks, ensemble methods, offline `joblib` serialization, and local interactive Streamlit dashboarding.
- **Out of Scope (by syllabus design):** Boosting libraries outside standard syllabus/scikit-learn (XGBoost, LightGBM, CatBoost), deep learning/NLP transformers on `reviews_list`, external cloud APIs, and non-Python BI tools.

---

## 6. Literature Review
Prior studies on Zomato and Yelp restaurant datasets demonstrate that popularity signals (vote counts), service amenities (table reservation and online delivery), and neighborhood/cost tiers exhibit strong relationships with aggregate ratings. Linear models capture global monotonic trends—especially after log-transforming skewed vote counts—while non-linear tree ensembles (Random Forest, Gradient Boosting) and margin/neural classifiers (SVM, MLP) capture interactions between cuisine format, pricing tier, and locality. Unsupervised clustering and Apriori association rules complement predictive modeling by revealing market segments (budget delivery vs. premium dine-in) and frequent cuisine pairings.

---

## 7. Dataset Description
- **Source File:** `dataset/restaurant_data.csv` (Zomato Bangalore Restaurants)
- **Raw Dimensions:** `51,717` rows × `17` columns (`url`, `address`, `name`, `online_order`, `book_table`, `rate`, `votes`, `phone`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `reviews_list`, `menu_item`, `listed_in(type)`, `listed_in(city)`).
- **Missing Values & Unrated Entries (Raw Data):**
  - `dish_liked`: `28,078` (`54.29%`) — dropped due to excessive missingness.
  - `rate`: `7,775` `NaN` (`15.03%`), plus `2,208` `'NEW'` and `69` `'-'`.
  - `phone`: `1,208` (`2.34%`) — non-predictive contact string, dropped.
  - `approx_cost(for two people)`: `346` (`0.67%`) — parsed to numeric and median-imputed inside training pipeline.
  - `rest_type`: `227` (`0.44%`), `cuisines`: `45` (`0.09%`).
- **Deduplication & Leakage Control:**
  - Dropped `reviews_list` because review strings explicitly contain `'Rated X.X'` (direct target leakage).
  - Deduplicated on `(name, address)` to prevent identical restaurants listed across different `listed_in(type)`/`listed_in(city)` pages from leaking between train and test splits: `51,717` rows -> `12,499` unique restaurants -> **`9,507` rated unique restaurants**.
- **Classification Target Distribution (`9,507` restaurants):**
  - **Low Rated (`< 3.5`):** `3,188` (`33.53%`)
  - **Average Rated (`3.5 <= rating < 4.0`):** `4,151` (`43.66%`)
  - **Highly Rated (`>= 4.0`):** `2,168` (`22.80%`)

---

## 8. Methodology
1. **Cleaning & Feature Engineering:** Parse `rate` to float (`1.8`–`4.9`), parse `approx_cost` to float (`40`–`6000`), compute `log_votes = log1p(votes)` (raising Pearson correlation with `rating` from `0.3919` to `0.5847`), extract `primary_cuisine`, `cuisine_count`, `primary_rest_type`, `rest_type_count`, and binary flags (`online_order_bin`, `book_table_bin`).
2. **Stratified Split:** `80%` train (`7,605` rows) / `20%` test (`1,902` rows), stratified by `rating_category` (`random_state=42`).
3. **Consistent Preprocessing:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` on `7` numeric features; `SimpleImputer` + `OneHotEncoder(min_frequency=25, handle_unknown='ignore')` on `4` categorical features) fitted **only** on `X_train` (`95` output features) and saved as `models/preprocessor.pkl`.
4. **Offline Training & Serialization:** All models train in modular `src/` scripts and save to `models/*.pkl` via `joblib`. The Streamlit dashboard loads pre-trained artifacts only.

---

## 9. Algorithms Used

| Domain / Stage | Topic / Algorithm | Implementation File |
| :--- | :--- | :--- |
| **Data Preparation & EDA** | Data Preprocessing, Missing Values, Outliers (IQR), Encoding, Feature Selection, EDA | `src/data_preprocessing.py`, `src/eda.py` |
| **Regression** | Simple Linear Regression, Multiple Linear Regression, Polynomial Regression (Deg 2), OLS, Correlation Analysis, MAE/MSE/RMSE/R² | `src/regression.py`, `src/eda.py` |
| **Classification** | KNN, Naive Bayes (`GaussianNB`), Decision Tree, SVM (`SVC` RBF), Accuracy, Log Loss, ROC-AUC, Precision, Recall, F1, Confusion Matrix | `src/classification.py` |
| **Clustering & Association Rules** | K-Means (`init="random"`), Elbow Method, Hierarchical Agglomerative Clustering (Single, Complete, Average, Centroid), Apriori Association Rules | `src/clustering.py`, `src/association_rules.py` |
| **Dimensionality Reduction & Neural Nets** | Dimensionality Reduction, Principal Component Analysis (PCA), Feedforward Neural Networks (`MLPRegressor`, `MLPClassifier`) | `src/dimensionality_reduction.py`, `src/neural_network.py` |
| **Ensemble & Model Performance** | Bias-Variance Trade-off, Bagging (`BaggingRegressor`/`Classifier`), Boosting (`AdaBoost`, `GradientBoosting`), Random Forest | `src/ensemble_learning.py` |

---

## 10. System Architecture

```text
restaurant-rating-prediction/
├── .streamlit/config.toml              # Light SaaS dashboard theme & headless config
├── dataset/restaurant_data.csv         # Raw Zomato dataset
├── notebooks/exploratory_analysis.ipynb
├── models/                             # Joblib-persisted preprocessor & trained models
├── src/                                # Modular ML pipeline modules
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── regression.py
│   ├── classification.py
│   ├── clustering.py
│   ├── association_rules.py
│   ├── dimensionality_reduction.py
│   ├── neural_network.py
│   ├── ensemble_learning.py
│   └── prediction.py
├── dashboard/
│   ├── app.py                          # 7-page interactive SaaS dashboard (Overview, Exploration, Prediction, Classification, Insights, Patterns, Performance)
│   └── components.py                   # Reusable UI cards, gauge/residual plots, forms, and cached loaders
├── outputs/                            # Evaluation CSVs, JSON summaries, static plots
├── run_pipeline.py                     # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## 11. Data Flow Diagram

```mermaid
flowchart LR
    A["Raw Zomato CSV (51,717 rows)"] --> B["Deduplication & Cleaning (9,507 rated)"]
    B --> C["Stratified 80/20 Split"]
    C --> D["ColumnTransformer (Scaler + OneHot)"]
    D --> E["Regression & Classification Models"]
    B --> F["Clustering (K-Means / Hierarchical) & PCA"]
    B --> G["Apriori Association Rules"]
    D --> H["models/*.pkl (Joblib)"]
    E --> H
    H --> I["src/prediction.py"]
    I --> J["7-Page Streamlit + Plotly Dashboard"]
```

---

## 12. Implementation & How to Run

### Install Dependencies
```powershell
pip install -r requirements.txt
```

### Run Complete ML Pipeline (Optional — pre-trained models & outputs are already generated)
```powershell
python run_pipeline.py
```

### Launch Interactive Dashboard
```powershell
streamlit run dashboard/app.py
```

---

## 13. Results and Discussion (Verified Test-Set Metrics)

### A. Regression Comparison (`1,902` Test Restaurants)
| Model | Train R² | MAE | MSE | RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | 0.5431 | 0.2330 | 0.1037 | **0.3220** | **0.4497** |
| **Random Forest Regressor** | 0.6501 | 0.2322 | 0.1058 | 0.3252 | 0.4387 |
| **Bagging Regressor** | 0.6368 | **0.2320** | 0.1060 | 0.3256 | 0.4372 |
| **Polynomial Regression (Degree 2)** | 0.4463 | 0.2403 | 0.1085 | 0.3293 | 0.4244 |
| **Multiple Linear Regression** | 0.4400 | 0.2401 | 0.1091 | 0.3303 | 0.4209 |
| **MLP Regressor (64, 32)** | 0.5394 | 0.2460 | 0.1123 | 0.3351 | 0.4039 |
| **Simple Linear Regression (`log_votes`)** | 0.3418 | 0.2524 | 0.1242 | 0.3525 | 0.3406 |
| **AdaBoost Regressor** | 0.2738 | 0.3039 | 0.1396 | 0.3736 | 0.2591 |

### B. Classification Comparison (`Low` / `Average` / `Highly Rated`)
| Model | Train Acc | Test Acc | Precision | Recall | F1 Score | Log Loss | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting Classifier** | 0.7034 | 0.6751 | 0.6972 | 0.6751 | **0.6713** | **0.7002** | **0.8194** |
| **Support Vector Machine (SVM)** | 0.7319 | 0.6714 | 0.6862 | 0.6714 | 0.6704 | 0.7119 | 0.8128 |
| **Random Forest Classifier** | 0.7003 | **0.6772** | **0.7166** | **0.6772** | 0.6694 | 0.7223 | 0.8175 |
| **Bagging Classifier** | 0.7821 | 0.6667 | 0.6974 | 0.6667 | 0.6609 | 0.7166 | 0.8089 |
| **MLP Classifier (64, 32)** | 0.7026 | 0.6598 | 0.6652 | 0.6598 | 0.6597 | 0.7201 | 0.8094 |
| **AdaBoost Classifier** | 0.6681 | 0.6509 | 0.6736 | 0.6509 | 0.6479 | 1.0174 | 0.7928 |
| **K-Nearest Neighbors (KNN)** | 0.9996 | 0.6283 | 0.6356 | 0.6283 | 0.6292 | 1.0330 | 0.7830 |
| **Decision Tree** | 0.6878 | 0.6304 | 0.6563 | 0.6304 | 0.6273 | 1.1994 | 0.7754 |
| **Naive Bayes (`GaussianNB`)** | 0.5034 | 0.4911 | 0.5105 | 0.4911 | 0.4561 | 7.2441 | 0.6826 |

### C. Clustering, PCA & Association Rules Highlights
- **K-Means (`K=4, init="random"`):** Identified 4 distinct market segments: *Popular High-Engagement Favorites* (`2,584`, avg rating `3.96`), *Premium Fine Dining & Table-Booking* (`951`, avg cost `₹1,334.86`, avg rating `4.12`), *Budget Online-Delivery Spots* (`3,159`, `100%` online delivery, avg rating `3.39`), and *Local Walk-In / Offline Eateries* (`2,813`, `0%` online delivery, avg rating `3.42`).
- **Hierarchical Linkages:** Average (`0.8360`) and Centroid (`0.8356`) linkages achieved the highest cophenetic correlation, outperforming Single (`0.7599`) and Complete (`0.6354`).
- **PCA:** Reduced `95` encoded features to `11` PCs (`80%` variance), `29` PCs (`90%` variance), and `45` PCs (`95%` variance).
- **Association Rules (`mlxtend`):** Top multi-cuisine pairing is `Chinese, North Indian` (`Support = 0.3373`). Cross-attribute rules confirm `Table Booking: Yes -> Price: Premium (>700), Rating: Highly Rated` (`Confidence = 0.6642`, `Lift = 6.7103`).

---

## 14. Model Comparison & Bias-Variance Insights
- **Linear vs. Non-Linear:** Simple Linear Regression (`R² = 0.3406`) exhibits high bias; adding encoded features (`Multiple Linear R² = 0.4209`) and quadratic numeric interactions (`Polynomial R² = 0.4244`) reduces bias.
- **Overfitting & Variance Reduction:** Single `KNN (distance)` (`Train Acc = 0.9996`, `Test Acc = 0.6283`) and deep decision trees overfit training data. **Bagging** and **Random Forest** stabilize variance via bootstrap aggregation, while **Gradient Boosting** achieves the best generalization across both Regression (`RMSE = 0.3220`) and Classification (`F1 = 0.6713`, `ROC-AUC = 0.8194`).
- **Random Forest Top Features:** `log_votes` (`0.331`), `votes` (`0.302`), and `approx_cost` (`0.084`) dominate rating predictions.

---

## 15. Limitations
1. **Unobserved Quality Signals:** Structured metadata cannot observe food taste, hygiene, staff behavior, or ambiance quality directly (excluded `reviews_list` to avoid leakage), creating a natural ceiling around `R² ≈ 0.45` and `Accuracy ≈ 68%`.
2. **Geographic Scope:** The dataset covers Bangalore restaurants only; cost tiers and locality encodings are specific to Bangalore.
3. **Static Snapshot:** Ratings and vote counts reflect a point-in-time snapshot rather than temporal trends.

---

## 16. Future Scope
- Incorporate non-leaky temporal opening metadata, neighborhood socioeconomic indices, or menu-price dispersion.
- Add hyperparameter cross-validation tuning (`GridSearchCV`) within the existing syllabus algorithms.
- Deploy the Streamlit application on a local/institutional server with automated periodic dataset refresh.

---

## 17. Conclusion
This project demonstrates a complete, disciplined, and reproducible Predictive Analytics and Machine Learning lifecycle. Combining rigorous leakage prevention, classical regression and classification benchmarks, unsupervised clustering and association mining, PCA visualization, neural networks, and ensemble variance-reduction methods yields both strong empirical insights and a clean interactive prediction dashboard.

---

## 18. References
1. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, pp. 2825–2830, 2011.
2. Raschka, S., *MLxtend: Providing machine learning and data science utilities and extensions to Python's scientific computing stack*, JOSS, 2018.
3. Seabold, S. & Perktold, J., *Statsmodels: Econometric and statistical modeling with Python*, SciPy Conference, 2010.
4. Virtanen et al., *SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python*, Nature Methods, 2020.
5. Zomato Bangalore Restaurants Public Dataset (`zomato.csv`).
