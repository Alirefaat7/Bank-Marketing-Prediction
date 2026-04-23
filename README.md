# Bank Marketing Term Deposit Prediction

A Big Data Analytics project applying the full data analytics lifecycle to the Bank Marketing Dataset. The goal is to predict whether a client will subscribe to a term deposit based on demographic, financial, and campaign-related attributes. The project covers EDA, outlier handling, hypothesis testing, feature engineering, and three classification models.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Pipeline](#project-pipeline)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Cleaning and Outlier Handling](#data-cleaning-and-outlier-handling)
- [Hypothesis Testing](#hypothesis-testing)
- [Dataset Preparation for Training](#dataset-preparation-for-training)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Results Summary](#results-summary)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)

---

## Project Overview

Financial institutions conduct direct marketing campaigns to promote term deposit products. These campaigns are costly — contacting uninterested clients wastes resources and damages customer experience, while missing likely subscribers is a lost business opportunity.

This project frames the problem as a **binary classification task**: given a client's profile and campaign history, predict whether they will subscribe (yes/no). The analysis identifies which customer segments are most likely to subscribe, statistically validates those patterns, and builds predictive models to support more targeted, efficient campaign targeting.

---

## Dataset

- **Source:** UCI Machine Learning Repository — Bank Marketing Dataset (Full Version)
- **File:** `bank-full.csv`
- **Size:** 45,211 rows, 17 columns
- **Target variable:** `y` — whether the client subscribed to a term deposit (yes/no)
- **Class imbalance:** approximately 88% No / 12% Yes — severe imbalance requiring specific handling

### Variable Groups

**Demographic:** `age`, `job`, `marital`, `education`

**Financial:** `balance` (average yearly account balance), `default` (credit in default), `housing` (housing loan), `loan` (personal loan)

**Campaign-related:** `contact` (communication type), `month`, `duration` (last call duration in seconds), `campaign` (contacts in current campaign), `previous` (contacts in past campaigns), `pdays` (days since last contact, -1 = never contacted), `poutcome` (outcome of previous campaign)

---

## Project Pipeline

```
Raw CSV
  -> Data Loading & Quality Checks
  -> Exploratory Data Analysis (EDA)
  -> Outlier Detection & Handling (Winsorization + Log Transformation)
  -> Hypothesis Testing (Chi-Square + Welch's t-test)
  -> Feature Engineering & Encoding
  -> Scaling & Train/Test Split
  -> Model Training (Logistic Regression, XGBoost, Random Forest)
  -> Evaluation (Accuracy, Precision, Recall, F1, AUC)
```

---

## Exploratory Data Analysis

### Target Distribution

The dataset suffers from severe class imbalance — approximately 40,000 non-subscribers versus only 5,000 subscribers (roughly 8 to 1). This rules out raw accuracy as a meaningful metric and required imbalance-aware approaches during both visualization and modeling.

### Numeric Feature Insights

Density plots were produced for all numeric features, split by subscription outcome (Yes = green, No = red):

- Most numeric features are **heavily right-skewed**, indicating the presence of extreme outliers in balance, duration, campaign, previous, and pdays.
- **Age:** Subscribers are more evenly distributed across age groups, but people above 60 show a noticeably higher subscription rate. The two distributions separate most clearly at the older end.
- **Duration:** Longer calls are strongly associated with subscription. Subscribed clients have a much higher density at larger duration values. This is the most visually separating numeric feature.
- **Balance:** The distributions overlap significantly in raw form. After computing the mean per subscription group, a clear gap emerges — subscribed clients have a higher average balance (~1,685 EUR vs ~1,220 EUR for non-subscribers).
- **Campaign:** Non-subscribers tend to have been contacted more times in the current campaign. Fewer contacts are associated with higher subscription rates, possibly reflecting that over-contacting decreases willingness.
- **Previous and Pdays:** Both are dominated by zero or -1 values (clients never previously contacted), making direct analysis inappropriate without transformation.

### Categorical Feature Insights

Proportion-based bar charts were used rather than raw counts to reduce the visual dominance of the imbalance:

- **Poutcome (previous campaign outcome):** The strongest categorical predictor. Clients whose previous campaign ended in success have a dramatically higher subscription rate in the current campaign.
- **Job:** Retired clients show the highest subscription proportion among job types, consistent with the age observation. Students also show elevated rates.
- **Housing and Loan:** Clients with no housing loan and no personal loan are more likely to subscribe. These two effects intertwine — older clients (who are more likely to subscribe) have had more time to pay off their loans.
- **Default:** Clients without credit defaults are more likely to subscribe.
- **Education:** Subscription rates increase with education level — tertiary > secondary > primary.
- **Month:** Certain months (notably March, September, October, December) show substantially higher subscription proportions than others.
- **Marital:** Single clients are slightly more likely to subscribe than married or divorced clients.
- **Contact:** Cellular contact shows higher subscription rates than telephone or unknown.

### Feature Relationships

Beyond individual distributions, several cross-feature relationships were examined:

- **Age vs. Housing Loan:** Older clients are much less likely to have an active housing loan, explaining why the "no housing loan" and "age above 60" subscription signals align.
- **Balance vs. Age Decade:** Average yearly balance increases with age decade, peaking in the 70s–80s. This links the balance, age, and subscription signals into a consistent demographic profile of the most likely subscriber.
- **Education vs. Balance:** Tertiary-educated clients have a higher median balance and the highest balance peaks. This connects education level, financial stability, and subscription likelihood.
- **Correlation Matrix:** Numeric features are largely uncorrelated with each other, confirming there are no redundant features to remove at the numeric level.

---

## Data Cleaning and Outlier Handling

### Quality Checks

No missing values and no duplicate rows were found in the dataset. Categorical columns contained no inconsistent values.

### Outlier Detection

Boxplots were generated for all six numeric features. Key findings:

- **Balance:** Extreme positive outliers reaching into the tens of thousands. Highly right-skewed with a very compressed IQR relative to the tail.
- **Duration:** Long tail of very long calls. Skewed distribution with many extreme values.
- **Campaign:** Most contacts are 1–3 times, but extreme values reach 60+.
- **Previous:** Dominated by zeros. A small number of observations have very high prior contact counts.
- **Pdays:** Contains -1 as a special value for never-contacted clients, which makes standard outlier analysis inappropriate without preprocessing.
- **Age:** Some high-end outliers but distribution is substantively meaningful — older clients are a key demographic group and should not be removed.

### Handling Strategy

Rather than removing rows, in-place transformations were applied to preserve all 45,211 observations:

**Winsorization (percentile capping)** was applied to count and financial variables where extreme values were judged to be data artifacts or business outliers with no special meaning:
- `balance`: capped at 99th percentile
- `campaign`: capped at 95th percentile
- `previous`: capped at 99th percentile

**Log transformation** was applied to variables exhibiting exponential growth patterns where extreme values have meaningful structure:
- `duration`: transformed as log(duration + 1), producing a much more symmetric distribution
- `pdays`: log-transformed after separating the special -1 values into a new binary feature `was_previously_contacted` (yes/no). This preserves the "never contacted" signal without distorting the continuous distribution.

**Age discretization:** The continuous age variable was binned into decade groups (10s, 20s, ..., 90s) to better capture the non-linear relationship between age and subscription, replacing the raw numeric feature.

After transformations, all affected distributions showed substantially reduced skewness and more compact IQRs, confirming the effectiveness of the approach.

---

## Hypothesis Testing

Formal statistical testing was conducted to validate whether the EDA patterns are statistically supported, rather than arising by chance.

### Categorical Features — Chi-Square Test of Independence

**H0:** The categorical feature is independent of the subscription outcome.
**H1:** The categorical feature is associated with the subscription outcome.

All 9 categorical features tested — `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `poutcome`, and the engineered `was_previously_contacted` — returned p-values of approximately 0.000, leading to rejection of H0 in every case.

This confirms that all categorical features carry statistically significant associations with subscription outcome.

### Numeric Features — Two-Sample Welch's t-test

**H0:** The mean value of the numeric feature is equal across subscribed and non-subscribed groups.
**H1:** The mean value differs between groups.

Welch's t-test was chosen over the standard t-test because it does not assume equal variances between groups, making it more appropriate for real-world financial and behavioral data.

Results for cleaned numeric features:

| Feature | Mean (No) | Mean (Yes) | Conclusion |
|---|---|---|---|
| balance_capped | 1,219.76 | 1,684.70 | Significant |
| duration_logged | 5.057 | 6.040 | Significant |
| campaign_capped | 2.569 | 2.075 | Significant |
| previous_capped | 0.449 | 1.093 | Significant |
| pdays_logged | 0.840 | 1.822 | Significant |

All numeric features showed statistically significant mean differences between the two groups (all p-values effectively 0).

### Considerations on Large-Sample Effects

Due to the dataset's large size (45,211 rows), all tests produced near-zero p-values regardless of effect size. Statistical significance in this context does not necessarily imply practical significance. Results should be interpreted alongside the EDA visualizations and effect sizes rather than p-values alone.

---

## Dataset Preparation for Training

### Target Encoding

The binary target was label-encoded: `yes` → 1, `no` → 0.

### Feature Encoding

- **Binary categorical features** (`default`, `housing`, `loan`): label encoded as 0/1.
- **Multi-category nominal features** (`job`, `marital`, `education`, `contact`, `month`, `poutcome`, `age_decade`): one-hot encoded using `dummyVars`. The original `age` column was dropped in favor of the binned `age_decade` version.

### Scaling

The five transformed numeric features (`balance_capped`, `duration_logged`, `campaign_capped`, `previous_capped`, `pdays_logged`) were standardized to zero mean and unit variance using z-score standardization. This ensures stable convergence for logistic regression and consistent distance-based comparisons.

### Near-Zero Variance Removal

A near-zero variance filter was applied to the encoded feature matrix using `nearZeroVar()` to remove any dummy-encoded categories with extremely low frequency that would add noise without signal.

### Train/Test Split

An 80/20 stratified split was applied using `createDataPartition`, with stratification on the encoded target to ensure both splits maintain the original 88/12 class ratio.

---

## Model Training and Evaluation

Three models were trained and evaluated. AUC (Area Under the ROC Curve) was used as the primary comparison metric because it is threshold-independent and robust to class imbalance.

### Model 1 — Logistic Regression

Used as an interpretable baseline. Trained using `caret` with **SMOTE** (Synthetic Minority Over-sampling Technique) applied during cross-validation to address the class imbalance. SMOTE generates synthetic minority samples via nearest-neighbor interpolation, avoiding simple duplication.

**Training configuration:** 5-fold repeated cross-validation (2 repeats), ROC as the optimization metric.

**Results:**

| Metric | Value |
|---|---|
| Accuracy | 0.8324 |
| Sensitivity (Recall) | 0.8174 |
| Specificity | 0.8344 |
| Precision | 0.3952 |
| AUC | 0.9034 |

Strong recall and AUC indicate the model effectively identifies potential subscribers. However, low precision means a significant number of false positives — clients predicted to subscribe who do not. In a marketing context this translates to wasted campaign contacts, but the model still reduces targeting effort substantially compared to random contact.

### Model 2 — XGBoost

XGBoost (Extreme Gradient Boosting) builds an ensemble of decision trees sequentially, where each tree corrects the errors of the previous ensemble. It natively handles imbalanced data through the `scale_pos_weight` parameter, which was set to the ratio of negative to positive samples to increase the penalty for misclassifying the minority class.

**Configuration:** `max_depth = 6`, `eta = 0.1`, `subsample = 0.8`, `colsample_bytree = 0.8`, 200 boosting rounds, AUC as the evaluation metric.

**Results:**

| Metric | Value |
|---|---|
| Accuracy | 0.8724 |
| Precision | 0.4746 |
| Recall | 0.8562 |
| F1-score | 0.6107 |
| AUC | 0.9332 |

XGBoost delivers meaningfully better precision than logistic regression (+0.08) while maintaining comparable recall, resulting in a substantially improved F1-score. The test AUC of 0.933 is the highest among all three models and confirms excellent generalization to unseen data.

### Model 3 — Random Forest

Random Forest constructs 500 independent decision trees in parallel and aggregates their probability outputs. Unlike boosting, it reduces variance rather than bias, and can capture non-linear interactions that logistic regression misses. Trained using the `ranger` package for efficiency.

**Configuration:** 500 trees, `mtry = floor(sqrt(n_features))`, impurity importance, probability mode enabled.

**Results at default threshold (0.5):**

| Metric | Value |
|---|---|
| Accuracy | 0.9060 |
| Precision | 0.6775 |
| Recall | 0.3737 |
| F1-score | 0.4817 |
| AUC | 0.9308 |

At the default threshold, Random Forest has high accuracy and precision but very low recall — it misses most actual subscribers. This is the classic imbalanced dataset failure mode: the model learns to favor the majority class.

**After threshold tuning (optimal threshold = 0.30):**

| Metric | Value |
|---|---|
| Accuracy | 0.8949 |
| Precision | 0.5386 |
| Recall | 0.7058 |
| F1-score | 0.6110 |
| AUC | 0.9308 |

Lowering the classification threshold from 0.5 to 0.30 significantly improves recall (+0.33) at a moderate cost in precision (-0.14), resulting in a much better F1-score and making the model practically useful for marketing targeting. AUC is unchanged since it is threshold-independent.

---

## Results Summary

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8324 | 0.3952 | 0.8174 | 0.5336 | 0.9034 |
| XGBoost | 0.8724 | 0.4746 | 0.8562 | 0.6107 | **0.9332** |
| Random Forest (default) | 0.9060 | 0.6775 | 0.3737 | 0.4817 | 0.9308 |
| Random Forest (tuned) | 0.8949 | 0.5386 | 0.7058 | **0.6110** | 0.9308 |

**XGBoost** is the strongest overall model, achieving the highest AUC (0.933) and a strong balance between recall and precision without requiring manual threshold tuning. It handles the class imbalance natively through `scale_pos_weight` and benefits from the sequential error-correction mechanism of gradient boosting.

**Logistic Regression** remains a valuable baseline — high recall makes it useful when the priority is to minimize missed subscribers, and its coefficients provide interpretability for business decision-making.

**Random Forest** has the highest raw accuracy but requires threshold tuning to be practically useful on imbalanced data. After tuning it matches XGBoost on F1 with slightly lower recall.

AUC was used as the primary comparison metric throughout because it is threshold-independent and not inflated by the majority class, making it the most honest indicator of model quality in an imbalanced setting.

---

## Technologies Used

| Tool | Purpose |
|---|---|
| R | Core language |
| tidyverse / dplyr | Data manipulation |
| ggplot2 | Visualization |
| caret | Model training, cross-validation, SMOTE |
| xgboost | Gradient boosting model |
| ranger | Fast Random Forest implementation |
| pROC | ROC curve and AUC computation |
| corrplot | Correlation heatmap |

---

## How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/kiwi107/bank-marketing-prediction.git
   cd bank-marketing-prediction
   ```

2. Install required R packages
   ```r
   install.packages(c("tidyverse", "ggplot2", "caret", "xgboost",
                      "ranger", "pROC", "corrplot", "car", "DMwR2"))
   ```

3. Place the dataset in the project root (or update the path in the script):
   ```
   bank-full.csv
   ```

4. Run the script
   ```r
   source("bank-marketing-prediction.R")
   ```

---

> Dataset source: [UCI Machine Learning Repository — Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)

