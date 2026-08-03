"""Local health assistant logic for common health questions.

This is intentionally rule-based so the project runs offline without API keys.
It provides educational guidance and can include context from saved assessments.
"""

from __future__ import annotations

from typing import Dict, List


EMERGENCY_KEYWORDS = [
    "chest pain",
    "shortness of breath",
    "fainting",
    "stroke",
    "severe bleeding",
    "unconscious",
    "suicide",
    "seizure",
    "blood pressure 180",
    "bp 180",
]


def latest_record_for_person(records: List[Dict[str, str]], person_id: str) -> Dict[str, str] | None:
    """Return the latest record for a person from newest-first records."""
    if not person_id:
        return None
    return next((record for record in records if record.get("person_id") == person_id), None)


def build_person_context(record: Dict[str, str] | None) -> str:
    """Build a compact natural-language summary of the selected person's latest data."""
    if not record:
        return "No saved person assessment is selected, so this answer uses general health guidance."

    return (
        f"Latest saved data for {record.get('person_name', 'this person')}: "
        f"BMI {record.get('bmi')}, BP {record.get('systolic_bp')}/{record.get('diastolic_bp')}, "
        f"blood sugar {record.get('blood_sugar')} mg/dL, temperature {record.get('temperature_c', 'not recorded')} C, "
        f"symptoms {record.get('symptoms', 'not recorded')}, condition {record.get('suspected_disease', 'not recorded')}, "
        f"course {record.get('disease_course', 'not recorded')}, sleep {record.get('sleep_hours', 'not recorded')} hours, "
        f"stress {record.get('stress_level', 'not recorded')}/10, emergency alert {record.get('emergency_alert', 'No')}, "
        f"smoking {record.get('smoking_status')}, exercise {record.get('exercise_frequency')}, current risk {record.get('risk_state')}, "
        f"final forecast most likely state {record.get('twelve_month_state')}."
    )


def answer_health_question(question: str, record: Dict[str, str] | None = None) -> Dict[str, object]:
    """Answer a health question using local health knowledge and optional person context."""
    normalized = question.strip().lower()
    context = build_person_context(record)

    if not normalized:
        return {
            "answer": "Ask a health question such as how to improve BMI, blood pressure, blood sugar, exercise, smoking risk, or forecast meaning.",
            "urgency": "normal",
            "context": context,
            "suggestions": suggested_questions(record),
        }

    if any(keyword in normalized for keyword in EMERGENCY_KEYWORDS):
        return {
            "answer": (
                "This may be urgent. If symptoms are severe, sudden, or worsening, contact local emergency services now. "
                "For chest pain, stroke-like symptoms, fainting, severe breathing trouble, severe bleeding, or suicidal thoughts, do not wait for an app response."
            ),
            "urgency": "urgent",
            "context": context,
            "suggestions": ["What numbers should I monitor after this?", "How do I prepare for a doctor visit?"],
        }

    answer_parts = []
    if any(word in normalized for word in ["bmi", "weight", "obesity", "overweight"]):
        answer_parts.append(
            "For BMI and weight risk, focus on sustainable habits: a balanced plate, fewer sugary drinks, consistent sleep, and weekly activity goals. "
            "A BMI from 18.5 to 24.9 is often considered a healthy adult range, but muscle mass, age, pregnancy, and medical conditions can change interpretation."
        )

    if any(word in normalized for word in ["blood pressure", "bp", "systolic", "diastolic", "hypertension"]):
        answer_parts.append(
            "For blood pressure, common lifestyle steps include reducing sodium, regular walking or aerobic activity, limiting alcohol, avoiding tobacco, and tracking readings at the same time each day. "
            "A reading around 180/120 or higher, especially with symptoms, needs urgent medical attention."
        )

    if any(word in normalized for word in ["sugar", "glucose", "diabetes", "hba1c", "a1c"]):
        answer_parts.append(
            "For blood sugar, useful steps include reducing refined carbohydrates, pairing carbohydrates with protein or fiber, regular movement after meals, and discussing fasting glucose or HbA1c testing with a clinician."
        )

    if any(word in normalized for word in ["smoking", "smoke", "tobacco", "cigarette"]):
        answer_parts.append(
            "Stopping smoking is one of the highest-impact risk reductions. Nicotine replacement, prescription options, counseling, and removing smoking triggers can improve success rates."
        )

    if any(word in normalized for word in ["exercise", "workout", "activity", "walking", "fitness"]):
        answer_parts.append(
            "For exercise, start with a level you can repeat safely. Many adults aim for regular moderate activity plus strength training, but people with symptoms or high risk should ask a clinician before intense activity."
        )

    if any(word in normalized for word in ["food", "diet", "eat", "nutrition", "meal"]):
        answer_parts.append(
            "A practical diet pattern is vegetables, fruits, whole grains, legumes, lean protein, healthy fats, and fewer ultra-processed foods. Keep changes measurable, such as one extra vegetable serving per day."
        )

    if any(word in normalized for word in ["forecast", "markov", "prediction", "probability", "risk"]):
        answer_parts.append(
            "The forecast is probabilistic, not a diagnosis. It uses the current risk state and multiplies it by a transition probability matrix for short-term days or long-term months. The most likely future state is the state with the highest probability."
        )

    if any(word in normalized for word in ["symptom", "disease", "fever", "temperature", "emergency", "urgent"]):
        answer_parts.append(
            "Symptoms and disease duration help choose a short-term or long-term forecast horizon. Red-flag symptoms, very high temperature, crisis-range blood pressure, or very high blood sugar should be treated as urgent."
        )

    if any(word in normalized for word in ["sleep", "stress", "diet", "meal", "food"]):
        answer_parts.append(
            "Sleep, stress, and diet affect risk tracking. A consistent sleep schedule, stress-reduction routine, hydration, balanced meals, and condition-specific nutrition goals can support follow-up monitoring."
        )

    if any(word in normalized for word in ["medicine", "medication", "tablet", "dose", "drug"]):
        answer_parts.append(
            "Medication questions should be reviewed with a licensed clinician or pharmacist. Do not start, stop, or change a dose based only on this app."
        )

    if any(word in normalized for word in ["doctor", "appointment", "visit", "consult"]):
        answer_parts.append(
            "For a doctor visit, bring recent BP or glucose readings, current medicines, symptoms, family history, and the latest HealthGuard assessment. Ask what target numbers are right for you."
        )

    if not answer_parts:
        answer_parts.append(
            "I can help with general questions about BMI, blood pressure, blood sugar, smoking, exercise, diet, saved assessments, and Markov risk forecasts. "
            "For symptoms, diagnosis, or treatment decisions, use this as preparation for a qualified healthcare professional."
        )

    if record:
        answer_parts.append(build_record_specific_tip(record))

    return {
        "answer": " ".join(answer_parts),
        "urgency": "normal",
        "context": context,
        "suggestions": suggested_questions(record),
    }


def build_record_specific_tip(record: Dict[str, str]) -> str:
    """Return one concise tip based on the selected person's latest record."""
    tips = []
    try:
        systolic = float(record.get("systolic_bp", 0))
        diastolic = float(record.get("diastolic_bp", 0))
        sugar = float(record.get("blood_sugar", 0))
        bmi = float(record.get("bmi", 0))
        temperature = float(record.get("temperature_c", 0) or 0)
        stress = float(record.get("stress_level", 0) or 0)
        sleep = float(record.get("sleep_hours", 0) or 0)
    except ValueError:
        return "Use the saved assessment as a trend reference and update it after new measurements."

    if record.get("emergency_alert") == "Yes":
        tips.append("This record triggered an emergency alert, so urgent clinical review should be prioritized if symptoms are severe or worsening.")
    if systolic >= 140 or diastolic >= 90:
        tips.append("Their latest blood pressure is high, so repeated readings and clinical follow-up are important.")
    if sugar >= 140:
        tips.append("Their latest blood sugar is elevated, so glucose follow-up may be useful.")
    if temperature >= 38:
        tips.append("Their latest temperature suggests fever, so symptom duration and worsening signs should be monitored.")
    if stress >= 7:
        tips.append("Stress is elevated and may worsen recovery or chronic-condition control.")
    if sleep and sleep < 6:
        tips.append("Sleep duration is low, which can affect recovery and risk management.")
    if bmi >= 30:
        tips.append("Their latest BMI is in the obesity range, so gradual nutrition and activity changes may lower risk.")
    if record.get("smoking_status", "").lower() == "yes":
        tips.append("Smoking is marked yes, which raises cardiovascular and respiratory risk.")

    return " ".join(tips) if tips else "Their latest saved numbers do not show a major rule trigger, so prevention and routine monitoring are the priority."


def suggested_questions(record: Dict[str, str] | None = None) -> List[str]:
    """Return quick prompts for the assistant UI."""
    if record:
        return [
            "Explain this person's latest risk state",
            "How can this person reduce 12-month risk?",
            "What should we monitor next?",
            "Explain the emergency alert and disease forecast",
        ]
    return [
        "How can I reduce high blood pressure?",
        "What does BMI mean?",
        "Explain the Markov forecast in simple words",
    ]
