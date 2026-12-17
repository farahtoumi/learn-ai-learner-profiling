"""
Honest evaluation of the learner-profiling approach on xAPI-Edu-Data (480 students).

Two questions:
  1. Do the unsupervised KMeans learner profiles relate to actual academic performance?
     -> clusters are built on the 4 recorded behavioural variables only, then compared
        with the real performance level (column `Class`: L / M / H).
  2. How well can actual performance be predicted from behaviour, and which variables matter?
     -> Random Forest trained on the REAL target `Class` (not on cluster labels),
        evaluated with stratified 5-fold cross-validation against simple baselines,
        with SHAP for global feature importance.

Only columns that exist in the dataset are used (no imputed constant features).

Usage:  python experiments/evaluate.py
Output: experiments/results.json and experiments/results.md
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "xAPI-Edu-Data.csv")

BEHAVIOUR = ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"]


def load():
    df = pd.read_csv(DATA)
    df["absences_above_7"] = (df["StudentAbsenceDays"] == "Above-7").astype(int)
    df["parent_answered_survey"] = (df["ParentAnsweringSurvey"] == "Yes").astype(int)
    df["parent_satisfied"] = (df["ParentschoolSatisfaction"] == "Good").astype(int)
    return df


def clustering_vs_performance(df):
    X = StandardScaler().fit_transform(df[BEHAVIOUR])
    sil = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X)
        sil[k] = float(silhouette_score(X, labels))
    out = {"silhouette_by_k": sil, "best_k_silhouette": max(sil, key=sil.get), "per_k": {}}
    for k in (3, 4):  # 3 = number of performance levels, 4 = number of profiles in the app
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X)
        tab = pd.crosstab(labels, df["Class"])[["L", "M", "H"]]
        out["per_k"][k] = {
            "ARI": float(adjusted_rand_score(df["Class"], labels)),
            "NMI": float(normalized_mutual_info_score(df["Class"], labels)),
            "crosstab": tab.to_dict(orient="index"),
            "mean_behaviour_by_cluster": df.groupby(labels)[BEHAVIOUR].mean().round(1).to_dict(orient="index"),
        }
    return out


def supervised(df, features):
    X, y = df[features].values, df["Class"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                random_state=SEED, n_jobs=-1),
    }
    res = {}
    for name, m in models.items():
        s = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
        res[name] = {
            "accuracy_mean": float(s["test_accuracy"].mean()), "accuracy_std": float(s["test_accuracy"].std()),
            "f1_macro_mean": float(s["test_f1_macro"].mean()), "f1_macro_std": float(s["test_f1_macro"].std()),
        }
    return res


def shap_importance(df, features):
    import shap
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    rf.fit(df[features].values, df["Class"].values)
    sv = shap.TreeExplainer(rf).shap_values(df[features].values)
    arr = np.abs(np.array(sv))
    # handle both (classes, n, f) and (n, f, classes) layouts
    if arr.shape[-1] == len(features):
        imp = arr.reshape(-1, len(features)).mean(axis=0)
    else:
        imp = arr.mean(axis=(0, 2))
    imp = imp / imp.sum()
    return dict(sorted(((f, float(v)) for f, v in zip(features, imp)), key=lambda t: -t[1]))


def main():
    df = load()
    all_feats = BEHAVIOUR + ["absences_above_7", "parent_answered_survey", "parent_satisfied"]
    results = {
        "n_students": int(len(df)),
        "class_distribution": df["Class"].value_counts().to_dict(),
        "clustering": clustering_vs_performance(df),
        "prediction_behaviour_only": supervised(df, BEHAVIOUR),
        "prediction_behaviour_plus_context": supervised(df, all_feats),
        "shap_importance_behaviour_plus_context": shap_importance(df, all_feats),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    c = results["clustering"]
    lines = [
        "# Evaluation results (xAPI-Edu-Data, 480 students)", "",
        f"Class distribution: {results['class_distribution']}", "",
        "## 1. Do KMeans profiles match actual performance?", "",
        "Clusters built on the 4 behavioural variables (standardised).", "",
        "| k | Silhouette | ARI vs Class | NMI vs Class |", "|---|---|---|---|",
    ]
    for k in (3, 4):
        lines.append(f"| {k} | {c['silhouette_by_k'][k]:.3f} | {c['per_k'][k]['ARI']:.3f} | {c['per_k'][k]['NMI']:.3f} |")
    lines += ["", f"Best k by silhouette (2-6): {c['best_k_silhouette']}", "",
              "Cluster x Class (k=4):", "", "| Cluster | L | M | H |", "|---|---|---|---|"]
    for cl, row in c["per_k"][4]["crosstab"].items():
        lines.append(f"| {cl} | {row['L']} | {row['M']} | {row['H']} |")
    for title, key in (("2. Predicting Class from behaviour only", "prediction_behaviour_only"),
                       ("3. Predicting Class from behaviour + absences + parent involvement",
                        "prediction_behaviour_plus_context")):
        lines += ["", f"## {title}", "", "Stratified 5-fold cross-validation.", "",
                  "| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
        for m, r in results[key].items():
            lines.append(f"| {m} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} "
                         f"| {r['f1_macro_mean']:.3f} ± {r['f1_macro_std']:.3f} |")
    lines += ["", "## 4. SHAP global importance (Random Forest, all 7 features, normalised)", "",
              "| Feature | Share of mean abs(SHAP) |", "|---|---|"]
    for f, v in results["shap_importance_behaviour_plus_context"].items():
        lines.append(f"| {f} | {v:.1%} |")
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
