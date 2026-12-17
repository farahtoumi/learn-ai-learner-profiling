# utils/course_summary.py
import re

def generate_course_summary(text, max_sent=15):
    """Medium-length summary: 10–20 lines + key concepts."""

    text = re.sub(r"\s+", " ", text.strip())
    sentences = re.split(r"(?<=[.!?]) +", text)

    if len(sentences) < 3:
        return ["Contenu insuffisant pour générer un résumé."], []

    keywords = [
        "définition", "exemple", "important", "clé",
        "consiste", "désigne", "processus", "méthode",
        "objectif", "notion", "concept"
    ]

    scored = []
    for s in sentences:
        score = sum(s.lower().count(k) for k in keywords)
        scored.append((score, s))

    scored.sort(reverse=True)
    summary = [s for _, s in scored[:max_sent]]

    # Key concept detection (uppercase words)
    words = re.findall(r"\b[A-Z][A-Za-z]{4,}\b", text)
    concepts = list(dict.fromkeys(words))[:10]

    return summary, concepts