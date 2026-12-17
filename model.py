# model.py — Clustering + Classification + SHAP + Recommendations
# encoding: utf-8

import numpy as np
import joblib
import os
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score

try:
    import shap
    SHAP_AVAILABLE = True
except:
    SHAP_AVAILABLE = False

from preprocessing import FEATURE_COLS

# --------------------------------------------------------
# PROFILES
# --------------------------------------------------------
PROFILES = {
    "Apprenant Actif": {"emoji": "🚀", "risk": "faible"},
    "Apprenant Regulier": {"emoji": "📘", "risk": "modéré"},
    "Lecteur Passif": {"emoji": "📖", "risk": "modéré"},
    "Apprenant Decroche": {"emoji": "⚠️", "risk": "élevé"},
}

# --------------------------------------------------------
# CLUSTERING
# --------------------------------------------------------
def find_optimal_k(X):
    best_k, best_score = None, -1
    for k in range(3, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score, best_k = score, k
    print(f"[KMEANS] Optimal k = {best_k} (score={best_score:.3f})")
    return best_k

def apply_clustering(df, X, k, path="models/kmeans.pkl"):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(X)
    os.makedirs("models", exist_ok=True)
    joblib.dump(km, path)
    return df, km

# --------------------------------------------------------
# PROFILE MAPPING (clean & deterministic)
# --------------------------------------------------------
PROFILE_ORDER = [
    "Apprenant Decroche",
    "Lecteur Passif",
    "Apprenant Regulier",
    "Apprenant Actif",
]

def assign_profiles(df, kmeans, path="models/cluster_mapping.pkl"):
    df = df.copy()
    centroids = kmeans.cluster_centers_
    centroid_strength = centroids.mean(axis=1)  # simple global strength score

    sorted_clusters = np.argsort(centroid_strength)
    mapping = {c: PROFILE_ORDER[i] for i, c in enumerate(sorted_clusters)}

    df["profile"] = df["cluster"].map(mapping)
    joblib.dump(mapping, path)
    return df

# --------------------------------------------------------
# CLASSIFIER
# --------------------------------------------------------
def train_classifier(df, X, path="models/rf.pkl"):
    y = df["profile"].values
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(Xtr, ytr)

    print("[RF] Classification Report:")
    print(classification_report(yte, clf.predict(Xte)))

    cv = cross_val_score(clf, X, y, cv=5, scoring="f1_weighted")
    print(f"[RF] F1 CV = {cv.mean():.3f} ± {cv.std():.3f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, path)
    return clf

# --------------------------------------------------------
# PREDICTION + EXPLAINABILITY
# --------------------------------------------------------
_SHAP_CACHE = {}

def get_explainer(clf):
    if not SHAP_AVAILABLE:
        return None
    if clf not in _SHAP_CACHE:
        _SHAP_CACHE[clf] = shap.TreeExplainer(clf)
    return _SHAP_CACHE[clf]

def predict_profile(X, clf):
    pred = clf.predict(X)[0]
    probs = clf.predict_proba(X)[0]
    return pred, {cls: float(p) for cls, p in zip(clf.classes_, probs)}

def explain_prediction(X, clf, profile, top_n=5):
    if not SHAP_AVAILABLE:
        return None

    explainer = get_explainer(clf)
    shap_values = explainer.shap_values(X)

    # -----------------------------------------------------
    # CASE 1: Multi-class SHAP → a list of arrays
    # -----------------------------------------------------
    if isinstance(shap_values, list):
        class_list = list(clf.classes_)
        if profile in class_list:
            class_index = class_list.index(profile)
        else:
            class_index = 0

        sv_raw = shap_values[class_index][0]

    # -----------------------------------------------------
    # CASE 2: Single-array SHAP (newer SHAP versions)
    # -----------------------------------------------------
    else:
        sv_raw = shap_values[0]

    # -----------------------------------------------------
    # FIX: Flatten nested arrays for each feature value
    # -----------------------------------------------------
    def safe_scalar(x):
        """Convert any nested value (array/list/np scalar) into a float."""
        import numpy as np

        if isinstance(x, (list, tuple, np.ndarray)):
            if np.isscalar(x):
                return float(x)
            else:
                return float(np.mean(x))  # flatten multi-dim values
        return float(x)

    sv = [safe_scalar(val) for val in sv_raw]

    # -----------------------------------------------------
    # NORMALIZE VALUES FOR DISPLAY (relative importance)
    # -----------------------------------------------------
    import numpy as np
    abs_values = np.array([abs(v) for v in sv])
    max_val = np.max(abs_values) if np.max(abs_values) > 0 else 1.0
    
    # Normalize to 0-1 scale, then scale to 0-100 range for readability
    normalized = [(v / max_val) * 100 for v in abs_values]

    # -----------------------------------------------------
    # BUILD FINAL EXPLANATIONS
    # -----------------------------------------------------
    explanations = []
    for i, feature in enumerate(FEATURE_COLS):
        explanations.append({
            "feature": feature,
            "impact": normalized[i],  # Relative importance (0-100)
            "raw_impact": abs(sv[i]),  # Raw SHAP value
            "direction": "positif" if sv[i] > 0 else "negatif"
        })

    explanations.sort(key=lambda x: x["impact"], reverse=True)
    return explanations[:top_n]


# ===================================================================
# PEDAGOGICAL RECOMMENDATIONS (needed for history + reporting)
# ===================================================================

RECOMMENDATIONS = {
    "Apprenant Actif": {
        "strategie": "Enrichissement et approfondissement",
        "points_forts": "Engagement élevé, participation forte",
        "axes_amelioration": "Approfondir les sujets complexes, éviter la dispersion",
        "alerte": None,
        "ressources": [
            "Projets pratiques avancés",
            "Lectures scientifiques",
            "Rôle de tuteur pair",
            "Participation à des concours académiques"
        ],
    },

    "Apprenant Regulier": {
        "strategie": "Consolidation et régularité",
        "points_forts": "Comportement stable, bonne assiduité",
        "axes_amelioration": "Renforcer la participation active",
        "alerte": "Surveiller la régularité des connexions",
        "ressources": [
            "Vidéos courtes + exercices interactifs",
            "Quiz hebdomadaires",
            "Fiches de révision",
            "Groupes de travail supervisés"
        ],
    },

    "Lecteur Passif": {
        "strategie": "Activation et interactivité",
        "points_forts": "Bonne autonomie, capacité de lecture",
        "axes_amelioration": "Améliorer interactions et participation",
        "alerte": "Risque de déconnexion si pas de retour rapide",
        "ressources": [
            "Exercices interactifs courts",
            "Forums guidés",
            "Vidéos avec quiz intégrés",
            "Défis hebdomadaires"
        ],
    },

    "Apprenant Decroche": {
        "strategie": "Remédiation et accompagnement intensif",
        "points_forts": "Potentiel à révéler",
        "axes_amelioration": "Engagement, participation, rythme de travail",
        "alerte": "Intervention urgente recommandée",
        "ressources": [
            "Vidéos ultra-courtes (2–3 min)",
            "Objectifs quotidiens simples",
            "Rappels automatiques + récompenses",
            "Suivi pédagogique individuel"
        ],
    },
}

# --------------------------------------------------------
# LOAD MODELS
# --------------------------------------------------------
def load_models():
    clf = joblib.load("models/rf_classifier.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    mapping = joblib.load("models/cluster_mapping.pkl")
    return clf, kmeans, mapping