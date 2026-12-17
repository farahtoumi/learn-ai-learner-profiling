# LEARN.AI: Learner Profiling with Explainable Machine Learning

LEARN.AI analyses students' behaviour on a learning platform, groups them into learner profiles, predicts their profile with an explainable model, and suggests pedagogical strategies. It comes with a Streamlit application that also summarises course material and generates quizzes.

This README also reports an **evaluation against students' actual academic performance**, and is explicit about what the current application model does and does not show.

---

## Dataset

[xAPI-Edu-Data](https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data) (Amrieh, Hamtini & Aljarah, 2016): **480 students**, 17 columns, including four recorded behavioural variables (`raisedhands`, `VisITedResources`, `AnnouncementsView`, `Discussion`), absences, parent involvement, and the actual performance level `Class` (L = 127, M = 211, H = 142).

Download `xAPI-Edu-Data.csv` from Kaggle and place it in `data/`. The dataset is not redistributed in this repository.

## What the application does

1. **Feature engineering** (`preprocessing.py`): derived indicators such as engagement, participation, interactive/passive ratio and behavioural diversity (Shannon entropy).
2. **Clustering** (`model.py`): KMeans on the standardised features; clusters are mapped to four profiles (Active, Regular, Passive Reader, Disengaged) by the mean strength of their centroids.
3. **Profile classifier**: a Random Forest trained to predict the profile, with **SHAP** explanations of each prediction.
4. **Recommendations**: a strategy, strengths, areas to improve and resources for each profile.
5. **Streamlit app** (`app.py`): single-student analysis, batch CSV predictions, course summary and quiz generation from TXT/PDF files, prediction history and report export.

## Evaluation against actual performance

`experiments/evaluate.py` asks two questions, using **only variables that exist in the dataset**, with stratified 5-fold cross-validation (seed 42). Full output: `experiments/results.md`.

### 1. Do behavioural clusters match actual performance?

KMeans on the four behavioural variables, compared with `Class`:

| k | Silhouette | ARI vs Class | NMI vs Class |
|---|---|---|---|
| 3 | 0.361 | 0.206 | 0.267 |
| 4 | 0.334 | 0.166 | 0.228 |

With k = 4, one cluster is almost entirely medium/high performers (0 L, 54 M, 73 H), and another mostly low performers (84 L, 38 M, 5 H). The profiles therefore carry real information about performance, but the agreement is **moderate** (ARI ≈ 0.17 to 0.21): behaviour profiles and performance levels are related, not interchangeable.

### 2. How well can actual performance be predicted?

| Features | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| — | Majority class | 0.440 | 0.204 |
| 4 behavioural variables | Logistic regression | 0.625 ± 0.059 | 0.637 ± 0.057 |
| 4 behavioural variables | Random Forest | 0.667 ± 0.058 | 0.672 ± 0.058 |
| + absences + parent involvement | Logistic regression | 0.729 ± 0.067 | 0.738 ± 0.067 |
| + absences + parent involvement | **Random Forest** | **0.744 ± 0.053** | **0.751 ± 0.052** |

### 3. What drives the prediction? (SHAP, Random Forest, 7 features)

| Feature | Share of mean \|SHAP\| |
|---|---|
| Absences above 7 days | 28.5% |
| Visited resources | 22.3% |
| Raised hands | 18.9% |
| Announcements viewed | 11.2% |
| Parent answered survey | 8.3% |
| Discussion | 6.0% |
| Parent satisfied with school | 4.9% |

Absences are the strongest single signal, followed by active use of resources and participation in class.

## Limitations

- **The profile classifier in the app learns the KMeans clusters**, which are computed from the same features. Its high score on held-out data is therefore expected and does not measure predictive validity; the evaluation above against `Class` is the meaningful result.
- **Eight input variables of the app are not in the dataset** (study time, login days, homework punctuality, self-motivation, autonomy, video/text/practice preferences). During training they are filled with a constant default value, so the current model does not use them, even though the app asks for them. They are kept as a placeholder for data collected in a real deployment.
- Small dataset (480 students) from a single platform; results may not transfer to other contexts.
- The cluster-to-profile mapping is a heuristic (mean centroid strength), not validated by educators.

## Roadmap

- Retrain the app's model on real variables only, and predict actual performance directly
- Collect the eight additional variables in a real deployment before using them
- Validate the profiles and recommendations with teachers

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# place xAPI-Edu-Data.csv in data/
python main.py                     # trains and saves the models in models/
streamlit run app.py               # launches the app
python experiments/evaluate.py     # reproduces the evaluation above
```

## Project structure

```
├── app.py                 # Streamlit application
├── main.py                # Training pipeline
├── preprocessing.py       # Loading and feature engineering
├── model.py               # KMeans, Random Forest, SHAP, recommendations
├── experiments/
│   ├── evaluate.py        # Evaluation against actual performance
│   └── results.md         # Results
├── utils/                 # Course text extraction, summary, quiz, history, reports
└── requirements.txt
```

## Tech stack

Python, pandas, NumPy, scikit-learn (KMeans, Random Forest, logistic regression), SHAP, Streamlit, PyPDF2.

---

**Author:** Farah Toumi, Research Master's student in Artificial Intelligence, ISITCOM (University of Sousse), Tunisia
[LinkedIn](https://www.linkedin.com/in/farah-toumi-ia) · toumi.farah@isitc.u-sousse.tn
