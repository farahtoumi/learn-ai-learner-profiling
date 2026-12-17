# utils/history.py
import os
import pandas as pd
import datetime

HISTORY_FILE = "data/history.csv"

def save_to_history(
    student_name,
    subject,
    profile,
    probas,
    strategie,
    points_forts,
    axes_amelioration,
    alerte,
    ressources,
):
    """Save full pedagogical data into history.csv"""

    os.makedirs("data", exist_ok=True)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    max_proba = max(probas.values())

    new_row = pd.DataFrame([{
        "Date": now,
        "Étudiant": student_name,
        "Matière": subject,
        "Profil Prédit": profile,
        "Confiance": f"{max_proba:.0%}",
        "Stratégie": strategie,
        "Points forts": points_forts,
        "À améliorer": axes_amelioration,
        "Alerte": alerte,
        "Ressources": ressources
    }])

    # Load or create CSV
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            df = pd.concat([df, new_row], ignore_index=True)
        except pd.errors.EmptyDataError:
            df = new_row
    else:
        df = new_row

    df.to_csv(HISTORY_FILE, index=False)


def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            return pd.read_csv(HISTORY_FILE)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()


def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
