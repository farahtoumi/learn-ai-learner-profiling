# =========================================================
# app.py — FINAL GAMIFIED VERSION (Mode B1 + Timer T-A)
# =========================================================

import streamlit as st
import time
import datetime

from preprocessing import transform_single
from model import (
    load_models,
    predict_profile,
    explain_prediction,
    PROFILES,
    RECOMMENDATIONS,
)

from utils.file_extractor import extract_course_text
from utils.course_summary import generate_course_summary
from utils.course_quiz import generate_quiz_questions
from utils.history import save_to_history, load_history, clear_history
from utils.report_builder import build_full_report


# =========================================================
# CSS FOR LIGHT ANIMATIONS (FX1)
# =========================================================
def inject_css():
    st.markdown("""
    <style>
        .slide-in {
            animation: slideIn 0.4s ease-out forwards;
        }
        @keyframes slideIn {
            0% {opacity:0; transform: translateY(10px);}
            100% {opacity:1; transform: translateY(0);}
        }
    </style>
    """, unsafe_allow_html=True)
inject_css()


# =========================================================
# LOAD MODELS
# =========================================================
@st.cache_resource
def init_models():
    clf, kmeans, mapping = load_models()
    import joblib
    scaler = joblib.load("models/scaler.pkl")
    return clf, kmeans, mapping, scaler
clf, kmeans, mapping, scaler = init_models()


# =========================================================
# QUIZ STATE RESET
# =========================================================
def reset_quiz_state():
    for k in list(st.session_state.keys()):
        if k.startswith("quiz"):
            del st.session_state[k]
    
    # Reset quiz-related state
    st.session_state.quiz_step = 0
    st.session_state.quiz_answers = {}
    st.session_state.quiz_done = False
    st.session_state.quiz_questions = None


# =========================================================
# FINAL CORRECTION SCREEN
# =========================================================
def show_quiz_correction(questions):
    st.markdown("## 🎉 Résultats du Quiz")

    answers = st.session_state.quiz_answers
    score = 0

    for i, q in enumerate(questions):
        st.markdown(f"### Question {i+1}")
        st.write(q["question"])

        ans = answers.get(i)
        corr = q["correct"]

        if ans == corr:
            st.success(f"✔ {q['options'][corr]}")
            score += 1
        else:
            if ans is None:
                st.warning("⏳ Pas de réponse (temps écoulé)")
            else:
                st.error(f"✘ Mauvaise réponse : {q['options'][ans]}")
            st.info(f"👉 Bonne réponse : **{q['options'][corr]}**")

    st.success(f"🎯 Score final : {score}/{len(questions)} "
               f"({score/len(questions)*100:.0f}%)")
    return score, len(questions)


# =========================================================
# GAMIFIED QUIZ (NO AUTOPASS)
# =========================================================
def display_quiz_one_question(questions):

    # Initialize ALL required session state at the start
    if "quiz_step" not in st.session_state:
        st.session_state.quiz_step = 0
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}
    if "quiz_start_time" not in st.session_state:
        st.session_state.quiz_start_time = time.time()
    if "quiz_done" not in st.session_state:
        st.session_state.quiz_done = False
    if "show_feedback" not in st.session_state:
        st.session_state.show_feedback = False
    if "feedback_msg" not in st.session_state:
        st.session_state.feedback_msg = ""
    if "feedback_type" not in st.session_state:
        st.session_state.feedback_type = ""
    if "quiz_questions" not in st.session_state:
        st.session_state.quiz_questions = None

    # End
    if st.session_state.quiz_done:
        return show_quiz_correction(questions)

    index = st.session_state.quiz_step
    q = questions[index]

    # TIMER: 40 seconds per question (increased from 60 total)
    TIME_PER_QUESTION = 40
    elapsed = int(time.time() - st.session_state.quiz_start_time)
    remaining = max(0, TIME_PER_QUESTION - elapsed)

    # Dynamic timer display with color coding
    col1, col2 = st.columns([3, 1])
    with col1:
        # Progress bar (0-1 scale)
        progress_value = remaining / TIME_PER_QUESTION
        st.progress(progress_value)
    
    with col2:
        # Time display with color based on remaining time
        if remaining > 20:
            st.success(f"⏱ {remaining}s")
        elif remaining > 10:
            st.warning(f"⏱ {remaining}s")
        else:
            st.error(f"⏱ {remaining}s")

    # TIMEOUT (NO AUTOPASS)
    if remaining == 0 and not st.session_state.show_feedback:
        st.session_state.quiz_answers[index] = None
        st.session_state.feedback_msg = (
            f"⏳ Temps écoulé ! Bonne réponse : {q['options'][q['correct']]}"
        )
        st.session_state.feedback_type = "timeout"
        st.session_state.show_feedback = True

    # QUESTION
    st.markdown(f"### Question {index + 1} / {len(questions)}")
    st.markdown(f"<div class='slide-in'><b>{q['question']}</b></div>",
                unsafe_allow_html=True)

    # RADIO
    answer = st.radio(
        "Votre réponse :",
        list(range(len(q["options"]))),
        format_func=lambda x: q["options"][x],
        index=None,
        key=f"quiz_{index}"
    )

    # SUBMIT
    if st.button("✔ Soumettre la réponse", key=f"quiz_submit_{index}"):
        st.session_state.quiz_answers[index] = answer
        corr = q["correct"]

        if answer == corr:
            st.session_state.feedback_msg = (
                f"🟢 Correct ! ({q['options'][corr]})"
            )
            st.session_state.feedback_type = "correct"
        else:
            if answer is None:
                st.session_state.feedback_msg = (
                    f"⏳ Pas de réponse. Bonne réponse : {q['options'][corr]}"
                )
                st.session_state.feedback_type = "timeout"
            else:
                st.session_state.feedback_msg = (
                    f"🔴 Mauvaise réponse. Bonne réponse : {q['options'][corr]}"
                )
                st.session_state.feedback_type = "wrong"

        st.session_state.show_feedback = True

    # FEEDBACK
    if st.session_state.show_feedback:
        if st.session_state.feedback_type == "correct":
            st.success(st.session_state.feedback_msg)
        elif st.session_state.feedback_type == "wrong":
            st.error(st.session_state.feedback_msg)
        else:
            st.warning(st.session_state.feedback_msg)

        # NEXT QUESTION BUTTON
        if st.button("➡ Question Suivante"):
            st.session_state.quiz_step += 1
            st.session_state.quiz_start_time = time.time()
            st.session_state.show_feedback = False
            st.session_state.feedback_msg = ""

            if st.session_state.quiz_step >= len(questions):
                st.session_state.quiz_done = True

            st.rerun()
    
    # NO AUTO-RERUN - User controls the pace by submitting answers
    return None


# =========================================================
# TOP HISTORY
# =========================================================
st.title("🎓 Assistant IA — Gamified Edition")

st.header("📂 Historique")
hist = load_history()

if hist.empty:
    st.info("Aucun historique.")
else:
    st.dataframe(hist.iloc[::-1], use_container_width=True)
    if st.button("🗑 Effacer l'historique"):
        clear_history()
        st.rerun()

st.markdown("---")


# =========================================================
# SIDEBAR — STUDENT ANALYSIS
# =========================================================
with st.sidebar:
    st.header("🧪 Test de l'Étudiant")

    name = st.text_input("Nom", "Anonyme")
    subject = st.text_input("Matière", "Informatique")

    st.subheader("📊 Paramètres")
    student = {
        "raisedhands": st.slider("Levers de main", 0, 100, 50),
        "VisITedResources": st.slider("Ressources visitées", 0, 100, 50),
        "AnnouncementsView": st.slider("Annonces lues", 0, 100, 50),
        "Discussion": st.slider("Discussions", 0, 100, 30),
        "StudyTimePerDay": st.slider("Heures/jour", 0, 10, 2),
        "LoginDaysPerWeek": st.slider("Connexions/semaine", 0, 7, 3),
        "HomeworksOnTime": st.slider("Devoirs à temps (%)", 0, 100, 70),
        "SelfMotivation": st.slider("🔥 Motivation", 0, 100, 60),
        "Autonomy": st.slider("💡 Autonomie", 0, 100, 50),
        "PrefVideo": 50,
        "PrefText": 50,
        "PrefPractice": 50,
    }

    analyze_btn = st.button("🚀 Analyser")


# =========================================================
# ANALYSIS RESULT
# =========================================================
if analyze_btn:
    X = transform_single(student, scaler)
    profile, probas = predict_profile(X, clf)
    st.session_state.profile = profile

    reco = RECOMMENDATIONS.get(profile, {})
    save_to_history(
        name, subject, profile, probas,
        reco.get("strategie"),
        reco.get("points_forts"),
        reco.get("axes_amelioration"),
        reco.get("alerte"),
        "; ".join(reco.get("ressources", [])),
    )

    st.success(f"Profil : {PROFILES[profile]['emoji']} {profile}")

    st.subheader("🧠 SHAP")
    expl = explain_prediction(X, clf, profile)

    if expl:
        for e in expl:
            val = abs(e["impact"])
            scaled = val / (val + 1)

            emoji = "🟢" if e["direction"] == "positif" else "🔴"
            color = "#4CAF50" if e["direction"] == "positif" else "#E53935"

            st.markdown(
                f"<div style='font-size:18px;font-weight:600;'>{emoji} {e['feature'].replace('_',' ').title()}</div>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<div style='color:{color};'>Impact normalisé : <b>{scaled*100:.1f}%</b></div>",
                unsafe_allow_html=True
            )
            st.progress(scaled)
    else:
        st.info("Aucune explication disponible")

st.markdown("---")


# =========================================================
# COURSE ANALYSIS
# =========================================================
st.header("📘 Analyse du cours")

file = st.file_uploader(
    "📥 Importer un fichier",
    on_change=reset_quiz_state
)

if file:
    # Only reset quiz state on new file upload
    if 'last_file_name' not in st.session_state or st.session_state.last_file_name != file.name:
        reset_quiz_state()
        st.session_state.last_file_name = file.name
        st.session_state.quiz_questions = None  # Force regenerate questions
    
    text = extract_course_text(file)

    if not text:
        st.error("❗ Impossible de lire le fichier.")
    else:
        st.success("📄 Fichier chargé")

        summary, concepts = generate_course_summary(text)

        tab_summary, tab_concepts, tab_quiz = st.tabs(
            ["📝 Résumé", "🔑 Concepts Clés", "🎮 Quiz Gamifié"]
        )

        with tab_summary:
            st.subheader("Résumé")
            st.markdown("<div style='max-height:300px;overflow-y:auto;'>", unsafe_allow_html=True)
            for s in summary:
                st.markdown("- " + s)
            st.markdown("</div>", unsafe_allow_html=True)

        with tab_concepts:
            st.subheader("Concepts Clés")
            for c in concepts:
                st.markdown("- " + c)

        with tab_quiz:
            st.subheader("Quiz Gamifié")

            if "profile" not in st.session_state:
                st.warning("Analysez d'abord l'étudiant.")
            else:
                # Cache questions in session_state to prevent regeneration
                if st.session_state.quiz_questions is None:
                    st.session_state.quiz_questions = generate_quiz_questions(text, st.session_state.profile)
                
                questions = st.session_state.quiz_questions
                result = display_quiz_one_question(questions)

                if result is not None:
                    st.session_state.quiz_score, st.session_state.quiz_total = result

        st.markdown("---")