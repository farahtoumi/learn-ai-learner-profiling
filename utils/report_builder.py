# utils/report_builder.py

def build_full_report(student_name, subject, profile, probas, shap_expl,
                      summary, concepts, quiz_questions, quiz_score, quiz_total):

    report = []
    report.append("===== RAPPORT COMPLET D'APPRENTISSAGE =====\n")

    # ---- Student identity
    report.append(f"Étudiant : {student_name}")
    report.append(f"Matière : {subject}\n")

    # ---- Profile
    report.append(f"Profil détecté : {profile}")
    report.append("Probabilités :")
    for p, v in probas.items():
        report.append(f"  - {p}: {v:.0%}")
    report.append("")

    # ---- SHAP
    report.append("Explication du modèle (SHAP) :")
    if shap_expl:
        for e in shap_expl:
            report.append(f"  - {e['feature']} → {e['impact']:.3f} ({e['direction']})")
    else:
        report.append("  (non disponible)")
    report.append("")

    # ---- Summary
    report.append("Résumé du cours :")
    for line in summary:
        report.append(f"  - {line}")
    report.append("")

    # ---- Key concepts
    if concepts:
        report.append("Concepts clés :")
        for c in concepts:
            report.append(f"  - {c}")
        report.append("")

    # ---- Quiz
    report.append(f"Score au quiz : {quiz_score}/{quiz_total}")
    report.append("")

    # ---- Recommendations
    report.append("Recommandations pédagogiques :")
    if profile == "Apprenant Actif":
        report.append("  - Donner des tâches avancées pour stimuler l'excellence.")
    elif profile == "Apprenant Regulier":
        report.append("  - Renforcer la participation active.")
    elif profile == "Lecteur Passif":
        report.append("  - Encourager l'interaction et la pratique.")
    else:
        report.append("  - Support intensif recommandé.")
    report.append("")

    return "\n".join(report)