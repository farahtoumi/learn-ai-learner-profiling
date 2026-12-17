# Evaluation results (xAPI-Edu-Data, 480 students)

Class distribution: {'M': 211, 'H': 142, 'L': 127}

## 1. Do KMeans profiles match actual performance?

Clusters built on the 4 behavioural variables (standardised).

| k | Silhouette | ARI vs Class | NMI vs Class |
|---|---|---|---|
| 3 | 0.361 | 0.206 | 0.267 |
| 4 | 0.334 | 0.166 | 0.228 |

Best k by silhouette (2-6): 2

Cluster x Class (k=4):

| Cluster | L | M | H |
|---|---|---|---|
| 0 | 0 | 54 | 73 |
| 1 | 84 | 38 | 5 |
| 2 | 10 | 85 | 59 |
| 3 | 33 | 34 | 5 |

## 2. Predicting Class from behaviour only

Stratified 5-fold cross-validation.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| majority_class | 0.440 ± 0.004 | 0.204 ± 0.001 |
| logistic_regression | 0.625 ± 0.059 | 0.637 ± 0.057 |
| random_forest | 0.667 ± 0.058 | 0.672 ± 0.058 |

## 3. Predicting Class from behaviour + absences + parent involvement

Stratified 5-fold cross-validation.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| majority_class | 0.440 ± 0.004 | 0.204 ± 0.001 |
| logistic_regression | 0.729 ± 0.067 | 0.738 ± 0.067 |
| random_forest | 0.744 ± 0.053 | 0.751 ± 0.052 |

## 4. SHAP global importance (Random Forest, all 7 features, normalised)

| Feature | Share of mean abs(SHAP) |
|---|---|
| absences_above_7 | 28.5% |
| VisITedResources | 22.3% |
| raisedhands | 18.9% |
| AnnouncementsView | 11.2% |
| parent_answered_survey | 8.3% |
| Discussion | 6.0% |
| parent_satisfied | 4.9% |
