"""Flask web application for HealthGuard AI: Personalized Health Risk Forecasting
Using Markov Chains and the Chapman–Kolmogorov Equation.

Routes map user interactions to the health_model module, which classifies the
current wellness state (Excellent / Good / Fair / Needs Attention) and applies
the Chapman–Kolmogorov equation π(n) = π(0) × P^n to forecast state
probabilities across 1, 3, 6, and 12 time periods.
"""

from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime
from typing import Dict, List, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

from assistant_engine import answer_health_question, latest_record_for_person
from health_model import (
    FORECAST_MONTHS,
    HEALTH_STATES,
    LEGACY_STATE_MAP,
    STATE_SEVERITY,
    TRANSITION_MATRIX,
    build_lifestyle_plan,
    build_transition_matrix_for_condition,
    calculate_disease_probabilities,
    calculate_health_score,
    compute_transition_matrix_from_records,
    calculate_bmi,
    classify_risk,
    detect_emergency_alert,
    forecast_all,
    forecast_profile_for_condition,
    fine_probability,
    high_priority_probability,
    most_likely_state,
    one_hot_state_vector,
    parse_exercise_days,
    state_delta,
    scenario_forecasts,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("VERCEL"):
    import shutil
    DATA_DIR = "/tmp/data"
    os.makedirs(DATA_DIR, exist_ok=True)
    orig_csv = os.path.join(BASE_DIR, "data", "health_records.csv")
    CSV_PATH = os.path.join(DATA_DIR, "health_records.csv")
    if not os.path.exists(CSV_PATH) and os.path.exists(orig_csv):
        shutil.copy(orig_csv, CSV_PATH)
else:
    DATA_DIR = os.path.join(BASE_DIR, "data")
    CSV_PATH = os.path.join(DATA_DIR, "health_records.csv")

CSV_FIELDS = [
    "id",
    "person_id",
    "person_name",
    "contact",
    "created_at",
    "age",
    "gender",
    "height_cm",
    "weight_kg",
    "bmi",
    "occupation",
    "systolic_bp",
    "diastolic_bp",
    "blood_sugar",
    "heart_rate",
    "cholesterol_level",
    "smoking_status",
    "alcohol_status",
    "exercise_frequency",
    "water_intake",
    "symptoms",
    "suspected_disease",
    "disease_course",
    "symptom_duration_value",
    "symptom_duration_unit",
    "emergency_contact",
    "diet_preference",
    "sleep_hours",
    "sleep_time",
    "wake_time",
    "sleep_time_hour",
    "meals_per_day",
    "breakfast_regularity",
    "junk_food_frequency",
    "fruit_veg_intake",
    "protein_intake",
    "stress_level",
    "temperature_c",
    "emergency_alert",
    "forecast_unit",
    "forecast_periods",
    "risk_state",
    "risk_score",
    "health_score",
    "heart_disease_probability",
    "diabetes_probability",
    "hypertension_probability",
    "obesity_probability",
    "respiratory_disease_probability",
    "kidney_disease_probability",
    "diabetes_history",
    "bp_history",
    "heart_disease_history",
    "cholesterol_history",
    "family_history",
    "one_month_state",
    "three_month_state",
    "six_month_state",
    "twelve_month_state",
]

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "healthguard-ai-local-secret")
API_NINJAS_BASE_URL = "https://api.api-ninjas.com/v1"


def ensure_csv_exists() -> None:
    """Create or migrate the CSV storage file with the current headers."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
        return

    with open(CSV_PATH, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        existing_fields = reader.fieldnames or []
        rows = list(reader)

    if existing_fields == CSV_FIELDS:
        return

    migrated_rows = []
    for row in rows:
        migrated_row = {field: row.get(field, "") for field in CSV_FIELDS}
        migrated_row["person_id"] = migrated_row["person_id"] or str(uuid4())
        migrated_row["person_name"] = migrated_row["person_name"] or "Unknown Person"
        migrated_rows.append(migrated_row)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(migrated_rows)


def api_ninjas_get(endpoint: str, params: Mapping[str, object]) -> tuple[object | None, str]:
    """Call API Ninjas from the backend using FITNESS_API_KEY."""
    api_key = os.environ.get("FITNESS_API_KEY", "").strip()
    if not api_key:
        return None, "Set FITNESS_API_KEY before starting Flask to enable API Ninjas data."

    query = urlencode({key: value for key, value in params.items() if value not in ("", None)})
    url = f"{API_NINJAS_BASE_URL}/{endpoint}"
    if query:
        url = f"{url}?{query}"

    request_obj = Request(url, headers={"X-Api-Key": api_key})
    try:
        with urlopen(request_obj, timeout=6) as response:
            return json.loads(response.read().decode("utf-8")), ""
    except HTTPError as exc:
        return None, f"API Ninjas request failed with status {exc.code}."
    except (URLError, TimeoutError, json.JSONDecodeError):
        return None, "API Ninjas data is temporarily unavailable."


def build_external_fitness_data(record: Mapping[str, object]) -> Dict[str, object]:
    """Fetch exercise and calories data for the selected person's care plan."""
    weight_kg = safe_float(record.get("weight_kg"), 72.5)
    weight_lb = max(50, min(500, round(weight_kg * 2.20462)))
    activity = "walking"
    exercise_type = "stretching"

    risk_state = str(record.get("risk_state", "Good")).lower()
    if risk_state in {"excellent", "good", "healthy"}:
        activity = "jogging"
        exercise_type = "strength"
    elif risk_state in {"fair", "at risk"}:
        activity = "walking"
        exercise_type = "stretching"

    calories, calories_error = api_ninjas_get(
        "caloriesburned",
        {"activity": activity, "weight": weight_lb, "duration": 30},
    )
    exercises, exercises_error = api_ninjas_get(
        "exercises",
        {"type": exercise_type, "difficulty": "beginner"},
    )

    return {
        "activity": activity,
        "weight_lb": weight_lb,
        "calories": calories[:3] if isinstance(calories, list) else [],
        "exercises": exercises[:3] if isinstance(exercises, list) else [],
        "status": calories_error or exercises_error,
    }


def load_people(records: List[Dict[str, str]] | None = None) -> List[Dict[str, str]]:
    """Return unique people found in assessment records."""
    records = records if records is not None else load_assessments()
    people_by_id = {}
    reusable_fields = [
        "age",
        "gender",
        "height_cm",
        "occupation",
        "emergency_contact",
        "exercise_frequency",
        "diet_preference",
        "diabetes_history",
        "bp_history",
        "heart_disease_history",
        "cholesterol_history",
        "family_history",
    ]
    for record in reversed(records):
        person_id = record.get("person_id", "")
        if not person_id:
            continue
        person = {
            "person_id": person_id,
            "person_name": record.get("person_name", "Unknown Person"),
            "contact": record.get("contact", ""),
        }
        for field in reusable_fields:
            person[field] = record.get(field, "")
        people_by_id[person_id] = person
    return sorted(people_by_id.values(), key=lambda person: person["person_name"].lower())


def parse_assessment_form(form: Mapping[str, str], people: List[Dict[str, str]]) -> Dict[str, object]:
    """Validate and normalize assessment form data."""
    required_fields = [
        "age",
        "gender",
        "height_cm",
        "weight_kg",
        "systolic_bp",
        "diastolic_bp",
    ]
    selected_person_id = form.get("selected_person_id", "").strip()
    selected_person = next(
        (person for person in people if person["person_id"] == selected_person_id),
        None,
    )
    if not selected_person:
        required_fields.append("person_name")

    def form_or_saved(field: str, default: str = "") -> str:
        value = str(form.get(field, "")).strip()
        if value:
            return value
        if selected_person:
            return str(selected_person.get(field, "")).strip() or default
        return default

    missing = [field for field in required_fields if not form_or_saved(field)]
    if missing:
        raise ValueError("Please complete every required field.")

    person_name = form.get("person_name", "").strip()
    contact = form.get("contact", "").strip()

    if selected_person:
        person_id = selected_person["person_id"]
        person_name = person_name or selected_person["person_name"]
        contact = contact or selected_person.get("contact", "")
    else:
        person_id = str(uuid4())

    if len(person_name) < 2:
        raise ValueError("Person name must contain at least 2 characters.")

    try:
        age = int(form_or_saved("age"))
        height_cm = float(form_or_saved("height_cm"))
        weight_kg = float(form_or_saved("weight_kg"))
        systolic_bp = int(form_or_saved("systolic_bp"))
        diastolic_bp = int(form_or_saved("diastolic_bp"))
        heart_rate = int(float(form_or_saved("heart_rate", "72")))
        sleep_hours = float(form_or_saved("sleep_hours", "7"))
        sleep_time_hour = float(form_or_saved("sleep_time_hour", "22"))
        water_intake = float(form_or_saved("water_intake", "2"))
        exercise_frequency = int(parse_exercise_days(form_or_saved("exercise_frequency", "3")))
        meals_per_day = int(float(form_or_saved("meals_per_day", "3")))
        protein_intake = float(form_or_saved("protein_intake", "50") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("Enter valid numeric values for vitals, sleep, exercise, water, meals, and protein.") from exc

    if not 1 <= age <= 120:
        raise ValueError("Age must be between 1 and 120.")
    if not 80 <= height_cm <= 250:
        raise ValueError("Height must be between 80 cm and 250 cm.")
    if not 20 <= weight_kg <= 350:
        raise ValueError("Weight must be between 20 kg and 350 kg.")
    if not 70 <= systolic_bp <= 260:
        raise ValueError("Systolic blood pressure must be between 70 and 260.")
    if not 40 <= diastolic_bp <= 160:
        raise ValueError("Diastolic blood pressure must be between 40 and 160.")
    if not 30 <= heart_rate <= 220:
        raise ValueError("Heart rate must be between 30 and 220 bpm.")
    if diastolic_bp >= systolic_bp:
        raise ValueError("Systolic blood pressure should be higher than diastolic blood pressure.")
    if not 0 <= sleep_hours <= 24:
        raise ValueError("Sleep time must be between 0 and 24 hours.")
    if not 0 <= sleep_time_hour <= 24:
        raise ValueError("Sleep timing must be between 0 and 24.")
    if not 0 <= water_intake <= 12:
        raise ValueError("Water intake must be between 0 and 12 liters.")
    if not 0 <= exercise_frequency <= 7:
        raise ValueError("Exercise frequency must be between 0 and 7 days/week.")
    if not 1 <= meals_per_day <= 8:
        raise ValueError("Meals per day must be between 1 and 8.")
    if not 0 <= protein_intake <= 250:
        raise ValueError("Protein intake must be between 0 and 250 grams.")

    bmi = calculate_bmi(height_cm, weight_kg)

    return {
        "person_id": person_id,
        "person_name": person_name,
        "contact": contact,
        "age": age,
        "gender": form_or_saved("gender"),
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "occupation": form_or_saved("occupation", "Not specified"),
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "blood_sugar": "",
        "heart_rate": heart_rate,
        "cholesterol_level": "",
        "smoking_status": "",
        "alcohol_status": "",
        "exercise_frequency": exercise_frequency,
        "water_intake": water_intake,
        "symptoms": "Wellness assessment",
        "suspected_disease": "General wellness",
        "disease_course": "long_term",
        "symptom_duration_value": "",
        "symptom_duration_unit": "",
        "emergency_contact": form_or_saved("emergency_contact", ""),
        "diet_preference": form_or_saved("diet_preference", "Balanced"),
        "sleep_hours": sleep_hours,
        "sleep_time": form_or_saved("sleep_time", ""),
        "wake_time": form_or_saved("wake_time", ""),
        "sleep_time_hour": sleep_time_hour,
        "meals_per_day": meals_per_day,
        "breakfast_regularity": form_or_saved("breakfast_regularity", "Regular"),
        "junk_food_frequency": form_or_saved("junk_food_frequency", "Sometimes"),
        "fruit_veg_intake": form_or_saved("fruit_veg_intake", "Moderate"),
        "protein_intake": protein_intake,
        "water_intake": water_intake,
        "stress_level": "",
        "temperature_c": "",
        "emergency_alert": "No",
        "diabetes_history": "",
        "bp_history": "",
        "heart_disease_history": "",
        "cholesterol_history": "",
        "family_history": "",
    }


def save_assessment(record: Dict[str, object]) -> None:
    """Append one completed assessment to CSV storage."""
    ensure_csv_exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writerow(record)


def load_assessments() -> List[Dict[str, str]]:
    """Load saved assessments from CSV, newest first."""
    ensure_csv_exists()
    with open(CSV_PATH, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return list(reversed(rows))


def write_assessments(records: List[Dict[str, str]]) -> None:
    """Rewrite CSV storage using chronological records."""
    ensure_csv_exists()
    chronological_records = list(reversed(records))
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(chronological_records)


def delete_assessments(record_ids: List[str]) -> int:
    """Delete selected assessment records by ID and return the deleted count."""
    selected_ids = {record_id for record_id in record_ids if record_id}
    if not selected_ids:
        return 0

    records = load_assessments()
    remaining_records = [
        record for record in records if record.get("id") not in selected_ids
    ]
    deleted_count = len(records) - len(remaining_records)
    if deleted_count:
        write_assessments(remaining_records)
    return deleted_count


def create_prediction_record(data: Dict[str, object], records: List[Dict[str, str]]) -> Dict[str, object]:
    """Calculate and return a complete persisted assessment record."""
    risk_state, risk_score, _triggers, _recommendations = classify_risk(data)
    health_score = calculate_health_score(risk_score, data)
    profile = forecast_profile_for_condition(data)
    condition_matrix = build_transition_matrix_for_condition(data)
    forecast_periods = profile["periods"]
    forecasts = forecast_all(risk_state, condition_matrix, forecast_periods)
    return {
        "id": str(uuid4()),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **data,
        "forecast_unit": profile["unit"],
        "forecast_periods": ",".join(str(period) for period in forecast_periods),
        "risk_state": risk_state,
        "risk_score": risk_score,
        "health_score": health_score,
        "heart_disease_probability": "",
        "diabetes_probability": "",
        "hypertension_probability": "",
        "obesity_probability": "",
        "respiratory_disease_probability": "",
        "kidney_disease_probability": "",
        "one_month_state": most_likely_state(forecasts[forecast_periods[0]]),
        "three_month_state": most_likely_state(forecasts[forecast_periods[1]]),
        "six_month_state": most_likely_state(forecasts[forecast_periods[2]]),
        "twelve_month_state": most_likely_state(forecasts[forecast_periods[3]]),
    }


def random_assessment_data(index: int) -> Dict[str, object]:
    """Create realistic sample input for demos and smoke testing."""
    first_names = ["Aarav", "Meera", "Ishaan", "Ananya", "Rohan", "Diya", "Kabir", "Nisha", "Arjun", "Sara"]
    occupations = ["Student", "Teacher", "Software Engineer", "Nurse", "Designer", "Accountant", "Manager"]
    genders = ["Female", "Male", "Other"]
    height_cm = random.randint(150, 188)
    bmi_target = random.uniform(18.5, 34.5)
    weight_kg = round(bmi_target * ((height_cm / 100) ** 2), 1)
    sleep_hour = random.choice([22, 22.5, 23, 23.5, 0, 1])
    sleep_time = f"{int(sleep_hour) % 24:02d}:{'30' if sleep_hour % 1 else '00'}"
    wake_hour = int((sleep_hour + random.uniform(6, 9)) % 24)
    return {
        "person_id": str(uuid4()),
        "person_name": f"{first_names[(index - 1) % len(first_names)]} Sample {index}",
        "contact": f"DEMO-{index:02d}",
        "age": random.randint(18, 72),
        "gender": random.choice(genders),
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": calculate_bmi(height_cm, weight_kg),
        "occupation": random.choice(occupations),
        "systolic_bp": random.randint(105, 158),
        "diastolic_bp": random.randint(65, 98),
        "blood_sugar": "",
        "heart_rate": random.randint(58, 104),
        "cholesterol_level": "",
        "smoking_status": "",
        "alcohol_status": "",
        "exercise_frequency": random.randint(0, 7),
        "water_intake": round(random.uniform(1.0, 3.5), 1),
        "symptoms": "Random demo wellness assessment",
        "suspected_disease": "General wellness",
        "disease_course": "long_term",
        "symptom_duration_value": "",
        "symptom_duration_unit": "",
        "emergency_contact": "",
        "diet_preference": random.choice(["Balanced", "Vegetarian", "High Protein"]),
        "sleep_hours": round(random.uniform(4.5, 9.0), 1),
        "sleep_time": sleep_time,
        "wake_time": f"{wake_hour:02d}:00",
        "sleep_time_hour": sleep_hour,
        "meals_per_day": random.randint(2, 5),
        "breakfast_regularity": random.choice(["Regular", "Sometimes", "Rarely", "Never"]),
        "junk_food_frequency": random.choice(["Rarely", "Sometimes", "Often", "Daily"]),
        "fruit_veg_intake": random.choice(["Low", "Moderate", "High"]),
        "protein_intake": random.randint(35, 110),
        "stress_level": "",
        "temperature_c": "",
        "emergency_alert": "No",
        "diabetes_history": "",
        "bp_history": "",
        "heart_disease_history": "",
        "cholesterol_history": "",
        "family_history": "",
    }


def generate_random_assessments(count: int = 10) -> List[Dict[str, object]]:
    """Generate and save random demo assessments."""
    records = load_assessments()
    generated_records = []
    for index in range(1, count + 1):
        record = create_prediction_record(random_assessment_data(index), records)
        save_assessment(record)
        records.insert(0, {key: str(value) for key, value in record.items()})
        generated_records.append(record)
    return generated_records


def safe_float(value: object, default: float = 0.0) -> float:
    """Convert CSV values to float for dashboard calculations."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: object, default: int = 0) -> int:
    """Convert CSV values to int for dashboard calculations."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def format_delta(delta: int | None) -> Dict[str, str]:
    """Convert a state severity delta into UI copy."""
    if delta is None:
        return {"label": "No prior assessment", "tone": "neutral"}
    if delta > 0:
        return {"label": f"Worsened by {delta} state{'s' if delta != 1 else ''}", "tone": "worse"}
    if delta < 0:
        return {"label": f"Improved by {abs(delta)} state{'s' if delta != -1 else ''}", "tone": "better"}
    return {"label": "Stable since last assessment", "tone": "stable"}


def build_transition_insights(records: List[Dict[str, str]]) -> Dict[str, object]:
    """Build matrix probabilities and evidence counts from assessment history."""
    counts, matrix = compute_transition_matrix_from_records(records, fallback_matrix=TRANSITION_MATRIX)
    observed_transitions = sum(sum(row) for row in counts)
    return {
        "counts": counts,
        "matrix": matrix,
        "observed_transitions": observed_transitions,
        "matrix_source": "Observed patient history + fallback priors" if observed_transitions else "Clinical prior matrix",
    }


def build_patient_summary(records: List[Dict[str, str]]) -> Dict[str, object] | None:
    """Return a monitoring summary for the newest record in a filtered record set."""
    if not records:
        return None

    newest_first = records
    latest = newest_first[0]
    previous = newest_first[1] if len(newest_first) > 1 else None
    delta = state_delta(latest.get("risk_state", ""), previous.get("risk_state", "") if previous else None)
    profile = forecast_profile_for_condition(latest)
    transition_matrix = build_transition_matrix_for_condition(latest)
    forecasts = forecast_all(latest.get("risk_state", "Good"), transition_matrix, profile["periods"])
    final_period = profile["periods"][-1]
    high_priority_final = high_priority_probability(forecasts[final_period])

    return {
        "record": latest,
        "previous": previous,
        "delta": delta,
        "delta_status": format_delta(delta),
        "severity": STATE_SEVERITY.get(latest.get("risk_state", ""), 0),
        "forecast_final": forecasts[final_period],
        "forecast_unit": profile["unit"],
        "final_period": final_period,
        "high_priority_12m": high_priority_final,
        "next_review": "Lifestyle review" if latest.get("risk_state") in {"Fair", "Needs Attention"} else "Routine follow-up",
    }


def build_prediction_result(record: Dict[str, str], records: List[Dict[str, str]] | None = None) -> Dict[str, object]:
    """Rebuild the complete prediction display context for a saved record."""
    records = records if records is not None else load_assessments()
    risk_state = record.get("risk_state", "Good")
    risk_score = safe_int(record.get("risk_score"))
    health_score = safe_int(record.get("health_score"))
    profile = forecast_profile_for_condition(record)
    condition_matrix = build_transition_matrix_for_condition(record)
    periods = profile["periods"]
    forecasts = forecast_all(risk_state, condition_matrix, periods)
    scenarios = scenario_forecasts(risk_state, periods)
    final_period = periods[-1]
    person_records = [
        item for item in records if item.get("person_id") == record.get("person_id")
    ]
    matrix_records = person_records if len(person_records) >= 2 else records
    transition_insights = build_transition_insights(matrix_records)
    current_distribution = {
        state: round(value * 100, 2)
        for state, value in zip(HEALTH_STATES, one_hot_state_vector(risk_state))
    }
    wellness_factors = {
        "Body Metrics": max(0, min(100, 100 - abs(safe_float(record.get("bmi")) - 22) * 5)),
        "Vitals": max(0, min(100, 100 - max(0, safe_float(record.get("systolic_bp")) - 120) - max(0, safe_float(record.get("diastolic_bp")) - 80))),
        "Sleep": max(0, min(100, 100 - abs(safe_float(record.get("sleep_hours")) - 8) * 12)),
        "Exercise": max(0, min(100, safe_float(record.get("exercise_frequency")) / 7 * 100)),
        "Food Habits": max(0, min(100, 100 - risk_score * 8)),
        "Hydration": max(0, min(100, safe_float(record.get("water_intake")) / 2.5 * 100)),
    }
    triggers, recommendations = classify_risk(record)[2:]
    return {
        "data": record,
        "risk_state": risk_state,
        "risk_score": risk_score,
        "health_score": health_score,
        "wellness_factors": wellness_factors,
        "triggers": triggers,
        "recommendations": recommendations,
        "forecasts": forecasts,
        "scenario_forecasts": scenarios,
        "current_distribution": current_distribution,
        "months": periods,
        "forecast_unit": profile["unit"],
        "forecast_profile": profile["label"],
        "final_period": final_period,
        "states": HEALTH_STATES,
        "transition_matrix": condition_matrix,
        "transition_source": "Lifestyle-adjusted wellness transition matrix",
        "history_transition_source": transition_insights["matrix_source"],
        "observed_transitions": transition_insights["observed_transitions"],
        "high_priority_12m": high_priority_probability(forecasts[final_period]),
        "fine_12m": fine_probability(forecasts[final_period]),
        "lifestyle_plan": build_lifestyle_plan(record, risk_state),
    }


def build_trend_series(records: List[Dict[str, str]], limit: int = 20) -> Dict[str, List[object]]:
    """Build chronological series for charting vital signs and risk states."""
    chronological = list(reversed(records))[-limit:]
    return {
        "labels": [record.get("created_at", "")[:10] for record in chronological],
        "health_score": [safe_int(record.get("health_score")) for record in chronological],
        "bmi": [safe_float(record.get("bmi")) for record in chronological],
        "systolic": [safe_int(record.get("systolic_bp")) for record in chronological],
        "diastolic": [safe_int(record.get("diastolic_bp")) for record in chronological],
        "blood_sugar": [safe_float(record.get("blood_sugar")) for record in chronological],
        "heart_rate": [safe_int(record.get("heart_rate")) for record in chronological],
        "risk_score": [safe_int(record.get("risk_score")) for record in chronological],
        "risk_state": [record.get("risk_state", "") for record in chronological],
    }


def build_dashboard_stats(records: List[Dict[str, str]], people: List[Dict[str, str]]) -> Dict[str, object]:
    """Summarize stored records for dashboard cards."""
    counts = {state: 0 for state in HEALTH_STATES}
    for record in records:
        state = LEGACY_STATE_MAP.get(record.get("risk_state"), record.get("risk_state"))
        if state in counts:
            counts[state] += 1

    latest = records[0] if records else None
    high_priority = counts["Fair"] + counts["Needs Attention"]
    average_score = (
        round(sum(safe_int(record.get("risk_score")) for record in records) / len(records), 1)
        if records else 0
    )

    return {
        "total_assessments": len(records),
        "total_people": len(people),
        "latest": latest,
        "state_counts": counts,
        "high_priority": high_priority,
        "average_score": average_score,
        "critical_count": counts["Needs Attention"],
    }


def latest_context(person_id: str = "") -> Dict[str, object]:
    """Build shared page context around the latest saved assessment."""
    records = load_assessments()
    people = load_people(records)
    filtered_records = [
        record for record in records if record.get("person_id") == person_id
    ] if person_id else records
    latest = filtered_records[0] if filtered_records else None
    selected_person = next((person for person in people if person["person_id"] == person_id), None)
    stats = build_dashboard_stats(filtered_records, people)
    transition_insights = build_transition_insights(filtered_records)
    patient_summary = build_patient_summary(filtered_records)
    trend_series = build_trend_series(filtered_records)
    disease_probabilities = {}
    forecast_series = {}
    if latest:
        disease_probabilities = {
            "BMI Balance": safe_int(latest.get("health_score")),
            "Sleep": safe_int(latest.get("sleep_hours")) * 10,
            "Exercise": safe_int(latest.get("exercise_frequency")) * 14,
            "Hydration": safe_int(latest.get("water_intake")) * 40,
        }
        profile = forecast_profile_for_condition(latest)
        matrix = build_transition_matrix_for_condition(latest)
        forecast_series = forecast_all(latest.get("risk_state", "Good"), matrix, profile["periods"])
    return {
        "records": filtered_records,
        "recent_records": filtered_records[:6],
        "people": people,
        "selected_person": selected_person,
        "selected_person_id": person_id,
        "latest_record": latest,
        "stats": stats,
        "states": HEALTH_STATES,
        "transition_matrix": transition_insights["matrix"],
        "transition_counts": transition_insights["counts"],
        "transition_source": transition_insights["matrix_source"],
        "observed_transitions": transition_insights["observed_transitions"],
        "patient_summary": patient_summary,
        "trend_series": trend_series,
        "disease_probabilities": disease_probabilities,
        "forecast_series": forecast_series,
    }


@app.route("/")
def index():
    """Landing dashboard with project overview and recent stats."""
    context = latest_context(request.args.get("person_id", ""))
    demo_probabilities = {
        "BMI Balance": 86,
        "Vitals": 82,
        "Sleep": 76,
        "Exercise": 70,
        "Food Habits": 78,
        "Hydration": 80,
    }
    context["entry_probabilities"] = context["disease_probabilities"] or demo_probabilities
    context["entry_health_score"] = (
        safe_int(context["latest_record"].get("health_score"), 86)
        if context["latest_record"] else 86
    )
    context["entry_risk_state"] = (
        context["latest_record"].get("risk_state", "Good")
        if context["latest_record"] else "Good"
    )
    context["entry_high_priority"] = (
        context["patient_summary"]["high_priority_12m"]
        if context["patient_summary"] else 18.0
    )
    if context["forecast_series"]:
        first_period = next(iter(context["forecast_series"]))
        context["entry_forecast_cards"] = [
            {
                "label": f"{first_period} Month{'s' if first_period != 1 else ''}",
                "value": f"{context['forecast_series'][first_period]['Excellent']:.1f}% Excellent",
            },
            {
                "label": "6 Months",
                "value": f"{context['forecast_series'].get(6, context['forecast_series'][first_period])['Good']:.1f}% Good",
            },
            {
                "label": "12 Months",
                "value": f"{context['entry_high_priority']:.1f}% Needs Work",
            },
        ]
    else:
        context["entry_forecast_cards"] = [
            {"label": "1 Month", "value": "74.0% Excellent"},
            {"label": "6 Months", "value": "52.0% Good"},
            {"label": "12 Months", "value": "18.0% Needs Work"},
        ]
    return render_template(
        "index.html",
        **context,
    )


@app.route("/dashboard")
def dashboard():
    """Operational dashboard with aggregate assessment metrics."""
    records = load_assessments()
    people = load_people(records)
    selected_person_id = request.args.get("person_id", "")
    filtered_records = [
        record for record in records if record.get("person_id") == selected_person_id
    ] if selected_person_id else records
    selected_person = next(
        (person for person in people if person["person_id"] == selected_person_id),
        None,
    )
    stats = build_dashboard_stats(filtered_records, people)
    recent_records = filtered_records[:5]
    transition_insights = build_transition_insights(filtered_records)
    patient_summary = build_patient_summary(filtered_records)
    trend_series = build_trend_series(filtered_records)
    return render_template(
        "dashboard.html",
        stats=stats,
        records=recent_records,
        people=people,
        selected_person=selected_person,
        selected_person_id=selected_person_id,
        states=HEALTH_STATES,
        transition_matrix=transition_insights["matrix"],
        transition_counts=transition_insights["counts"],
        transition_source=transition_insights["matrix_source"],
        observed_transitions=transition_insights["observed_transitions"],
        patient_summary=patient_summary,
        trend_series=trend_series,
    )


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    """Display assessment form and generated Markov predictions."""
    records = load_assessments()
    people = load_people(records)
    if request.method == "POST":
        try:
            data = parse_assessment_form(request.form, people)
            record = create_prediction_record(data, records)
            save_assessment(record)
            people = load_people()

            flash("Assessment saved successfully.", "success")
            return redirect(url_for("prediction_result", record_id=record["id"]))
        except ValueError as error:
            flash(str(error), "error")
        except Exception:
            app.logger.exception("Unexpected prediction error")
            flash("Something went wrong while calculating the prediction.", "error")

    return render_template(
        "prediction.html",
        people=people,
        states=HEALTH_STATES,
        transition_matrix=TRANSITION_MATRIX,
    )


@app.route("/prediction/result/<record_id>")
def prediction_result(record_id: str):
    """Show a complete prediction result on its own page."""
    records = load_assessments()
    record = next((item for item in records if item.get("id") == record_id), None)
    if not record:
        flash("Prediction record was not found.", "error")
        return redirect(url_for("history"))
    return render_template(
        "prediction_result.html",
        result=build_prediction_result(record, records),
        source="prediction",
    )


@app.route("/history")
def history():
    """Show previous assessments saved in CSV storage."""
    records = load_assessments()
    people = load_people(records)
    selected_person_id = request.args.get("person_id", "")
    filtered_records = [
        record for record in records if record.get("person_id") == selected_person_id
    ] if selected_person_id else records
    return render_template(
        "history.html",
        records=filtered_records,
        people=people,
        selected_person_id=selected_person_id,
        states=HEALTH_STATES,
    )


@app.route("/history/generate-random", methods=["POST"])
def generate_random_history():
    """Create ten random demo assessments for quick testing."""
    generated_records = generate_random_assessments(10)
    flash(f"Generated {len(generated_records)} random health checks.", "success")
    return redirect(url_for("history"))


@app.route("/history/<record_id>")
def history_record(record_id: str):
    """Open one saved assessment with the complete prediction details."""
    records = load_assessments()
    record = next((item for item in records if item.get("id") == record_id), None)
    if not record:
        flash("History record was not found.", "error")
        return redirect(url_for("history"))
    return render_template(
        "prediction_result.html",
        result=build_prediction_result(record, records),
        source="history",
    )


@app.route("/history/delete", methods=["POST"])
def delete_history_records():
    """Delete selected history rows from CSV storage."""
    selected_ids = request.form.getlist("record_ids")
    selected_person_id = request.form.get("person_id", "")
    deleted_count = delete_assessments(selected_ids)

    if deleted_count:
        flash(f"Deleted {deleted_count} selected assessment record.", "success")
    else:
        flash("Select at least one assessment record to delete.", "error")

    if selected_person_id:
        return redirect(url_for("history", person_id=selected_person_id))
    return redirect(url_for("history"))


@app.route("/assistant")
def health_assistant():
    """Interactive local health assistant page."""
    records = load_assessments()
    people = load_people(records)
    selected_person_id = request.args.get("person_id", "")
    latest_record = latest_record_for_person(records, selected_person_id)
    return render_template(
        "assistant.html",
        people=people,
        selected_person_id=selected_person_id,
        latest_record=latest_record,
    )


@app.route("/api/assistant", methods=["POST"])
def assistant_api():
    """Return a local assistant answer for a submitted health question."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    person_id = str(payload.get("person_id", "")).strip()
    records = load_assessments()
    record = latest_record_for_person(records, person_id)
    response = answer_health_question(question, record)
    return jsonify(response)


@app.route("/future")
def future_prediction():
    """Future prediction view using Markov and Chapman-Kolmogorov output."""
    return render_template("future.html", **latest_context(request.args.get("person_id", "")))


@app.route("/recommendations")
def recommendations_page():
    """Lifestyle recommendation page."""
    context = latest_context(request.args.get("person_id", ""))
    latest = context["latest_record"] or {}
    state = latest.get("risk_state", "Good")
    context["lifestyle_plan"] = build_lifestyle_plan(latest, state)
    context["external_fitness"] = build_external_fitness_data(latest)
    return render_template("recommendations.html", **context)


@app.route("/reminders")
def reminders():
    """Medication and health reminder screen."""
    return render_template("reminders.html", **latest_context(request.args.get("person_id", "")))


@app.route("/emergency")
def emergency():
    """Emergency contacts and nearby care guidance."""
    return render_template("emergency.html", **latest_context(request.args.get("person_id", "")))


@app.route("/report")
def report():
    """Printable health report."""
    return render_template("report.html", **latest_context(request.args.get("person_id", "")))


@app.route("/mathematics")
def mathematics():
    """Mathematical explanation page."""
    return render_template(
        "mathematics.html",
        states=HEALTH_STATES,
        transition_matrix=TRANSITION_MATRIX,
    )


@app.route("/admin")
def admin():
    """Admin analytics dashboard."""
    return render_template("admin.html", **latest_context(request.args.get("person_id", "")))


@app.route("/settings")
def settings():
    """User settings screen."""
    return render_template("settings.html", **latest_context(request.args.get("person_id", "")))


if __name__ == "__main__":
    ensure_csv_exists()
    app.run(debug=True)
