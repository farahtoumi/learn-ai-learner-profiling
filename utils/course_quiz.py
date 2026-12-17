# =========================================================
# utils/course_quiz.py — FINAL ADVANCED VERSION (2026)
# Adaptive Difficulty + Clean Sentence Extraction
# =========================================================

import re
import random


# =========================================================
# CLEAN SENTENCES
# =========================================================
def clean_sentences(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\d\))", ". \\1 ", text)
    text = re.sub(r"[•\-–]", ". ", text)

    raw = re.split(r"(?<=[.!?]) +|\d\)\s+|\n+", text)

    cleaned = []
    for s in raw:
        s = s.strip()
        if len(s) < 40:
            continue
        if len(s) > 180:
            parts = re.findall(".{60,140}(?:\s|$)", s)
            cleaned.extend([p.strip() for p in parts])
        else:
            cleaned.append(s)

    if len(cleaned) < 4:
        fallback = re.findall(".{60,140}(?:\s|$)", text)
        cleaned = [f.strip() for f in fallback]

    return cleaned[:20]


# =========================================================
# PROFILE → DIFFICULTY
# =========================================================
def get_difficulty(profile):
    return {
        "Apprenant Actif": "hard",
        "Apprenant Regulier": "medium",
        "Lecteur Passif": "easy",
        "Apprenant Decroche": "very_easy",
    }.get(profile, "medium")


# =========================================================
# GENERATE QUESTIONS
# =========================================================
def generate_quiz_questions(text, profile):
    sentences = clean_sentences(text)
    difficulty = get_difficulty(profile)

    if len(sentences) < 4:
        return []

    random.shuffle(sentences)
    questions = []

    # Q1 — Main theme
    main = sentences[0][:120]
    distractors = random.sample(sentences[1:6], k=2)
    questions.append({
        "question": "Quel est le thème principal du cours ?",
        "options": [
            main,
            distractors[0][:120],
            distractors[1][:120],
            "Un élément non lié",
        ],
        "correct": 0,
    })

    # Q2 — Important detail
    detail = sentences[1][:120]
    questions.append({
        "question": "Quel détail important est mentionné dans le texte ?",
        "options": [
            detail,
            "Une information secondaire",
            "Un élément hors contexte",
            "Un détail non mentionné",
        ],
        "correct": 0,
    })

    # Q3 — True/False
    questions.append({
        "question": "Le texte présente plusieurs notions importantes.",
        "options": ["Vrai", "Faux"],
        "correct": 0,
    })

    # Q4 — Fill in the blank
    questions.append({
        "question": "Complétez : Le concept principal repose sur ______.",
        "options": [
            "les notions expliquées dans le cours",
            "un élément ignoré",
            "une idée incorrecte",
            "une hypothèse non mentionnée",
        ],
        "correct": 0,
    })

    # Medium/Hard → extra Q5
    if difficulty in ["medium", "hard"]:
        correct = sentences[2][:120]
        q = {
            "question": "Quelle application pratique peut être déduite du contenu ?",
            "options": [
                correct,
                sentences[3][:120],
                "Un point hors sujet",
                "Une idée contradictoire",
            ],
            "correct": 0,
        }
        random.shuffle(q["options"])
        q["correct"] = q["options"].index(correct)
        questions.append(q)

    # Hard → extra Q6
    if difficulty == "hard":
        correct = sentences[3][:120]
        q = {
            "question": "Quel concept avancé semble lié au texte ?",
            "options": [
                correct,
                sentences[4][:120],
                "Un concept absent",
                "Une mauvaise interprétation",
            ],
            "correct": 0,
        }
        random.shuffle(q["options"])
        q["correct"] = q["options"].index(correct)
        questions.append(q)

    # Shuffle final questions
    for q in questions:
        corr = q["options"][q["correct"]]
        random.shuffle(q["options"])
        q["correct"] = q["options"].index(corr)

    random.shuffle(questions)
    return questions