"""
HealthGuard AI — Personalized Health Risk Forecasting Using Markov Chains
and the Chapman–Kolmogorov Equation.

Core model logic:
  1. classify_risk()         — rule-based scoring maps vitals/lifestyle → one of
                               four health states (Excellent, Good, Fair, Needs Attention),
                               forming the initial state vector π(0).
  2. one_hot_state_vector()  — encodes the current state as a row probability vector.
  3. matrix_power()          — computes P^n via repeated matrix multiplication,
                               implementing the Chapman–Kolmogorov identity:
                               P^(n+m) = P^n × P^m.
  4. predict_distribution()  — applies the Chapman–Kolmogorov equation:
                               π(n) = π(0) × P^n
                               to return the probability distribution over all states
                               after n time periods.
  5. forecast_all()          — runs predict_distribution() for each configured
                               forecast horizon (1, 3, 6, 12 months).
  6. scenario_forecasts()    — repeats the forecast with a favorable-habit matrix
                               and an unfavorable-habit matrix for what-if comparison.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


HEALTH_STATES = ["Excellent", "Good", "Fair", "Needs Attention"]

TRANSITION_MATRIX = [
    [0.74, 0.20, 0.05, 0.01],
    [0.18, 0.62, 0.17, 0.03],
    [0.05, 0.25, 0.52, 0.18],
    [0.01, 0.09, 0.30, 0.60],
]

FORECAST_MONTHS = [1, 3, 6, 12]
STATE_SEVERITY = {state: index for index, state in enumerate(HEALTH_STATES)}
LEGACY_STATE_MAP = {
    "Healthy": "Excellent",
    "At Risk": "Good",
    "High Risk": "Fair",
    "Critical": "Needs Attention",
}
FAVORABLE_TRANSITION_MATRIX = [
    [0.82, 0.15, 0.03, 0.00],
    [0.28, 0.58, 0.12, 0.02],
    [0.10, 0.34, 0.46, 0.10],
    [0.03, 0.17, 0.35, 0.45],
]
UNFAVORABLE_TRANSITION_MATRIX = [
    [0.58, 0.28, 0.11, 0.03],
    [0.08, 0.50, 0.32, 0.10],
    [0.02, 0.14, 0.50, 0.34],
    [0.00, 0.04, 0.22, 0.74],
]

FORECAST_PROFILES = {
    "short_term": {
        "label": "Short-term illness",
        "unit": "days",
        "periods": [1, 3, 7, 14],
        "matrix": [
            [0.82, 0.15, 0.03, 0.00],
            [0.35, 0.45, 0.15, 0.05],
            [0.08, 0.32, 0.42, 0.18],
            [0.02, 0.10, 0.28, 0.60],
        ],
    },
    "long_term": {
        "label": "Long-term condition",
        "unit": "months",
        "periods": [1, 3, 6, 12],
        "matrix": TRANSITION_MATRIX,
    },
}

EMERGENCY_SYMPTOM_KEYWORDS = [
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "stroke",
    "fainting",
    "unconscious",
    "seizure",
    "severe bleeding",
    "blue lips",
    "suicide",
    "confusion",
]


def parse_exercise_days(value: object) -> float:
    """Convert old labels or new numeric exercise values to days per week."""
    text = str(value or "").strip().lower()
    if text == "low":
        return 1.0
    if text == "medium":
        return 3.0
    if text == "high":
        return 5.0
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    """Calculate BMI from height in centimeters and weight in kilograms."""
    height_m = height_cm / 100
    if height_m <= 0:
        raise ValueError("Height must be greater than zero.")
    return round(weight_kg / (height_m * height_m), 2)


def normalize_disease_course(value: object) -> str:
    """Normalize the user-selected condition time course."""
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return normalized if normalized in FORECAST_PROFILES else "long_term"


def forecast_profile_for_condition(data: Dict[str, object]) -> Dict[str, object]:
    """Return forecast periods based on short-term versus long-term disease context."""
    course = normalize_disease_course(data.get("disease_course"))
    return FORECAST_PROFILES[course]


def detect_emergency_alert(data: Dict[str, object]) -> Tuple[bool, List[str]]:
    """Detect red-flag inputs that should trigger urgent care messaging."""
    symptoms = str(data.get("symptoms", "")).lower()
    systolic = float(data.get("systolic_bp", 0) or 0)
    diastolic = float(data.get("diastolic_bp", 0) or 0)
    temperature = float(data.get("temperature_c", 0) or 0)
    blood_sugar = float(data.get("blood_sugar", 0) or 0)
    reasons: List[str] = []

    for keyword in EMERGENCY_SYMPTOM_KEYWORDS:
        if keyword in symptoms:
            reasons.append(f"Red-flag symptom mentioned: {keyword}")

    if systolic >= 180 or diastolic >= 120:
        reasons.append("Blood pressure is in hypertensive crisis range")
    if temperature >= 40:
        reasons.append("Temperature is very high")
    if blood_sugar >= 300:
        reasons.append("Blood sugar is very high")

    return bool(reasons), reasons


def build_transition_matrix_for_condition(data: Dict[str, object]) -> List[List[float]]:
    """Adjust the wellness transition matrix using lifestyle pressure."""
    matrix = [row[:] for row in TRANSITION_MATRIX]
    sleep_hours = float(data.get("sleep_hours", 0) or 0)
    exercise_days = parse_exercise_days(data.get("exercise_frequency", 0))
    water_intake = float(data.get("water_intake", 0) or 0)
    junk_food = str(data.get("junk_food_frequency", "sometimes")).lower()
    breakfast = str(data.get("breakfast_regularity", "regular")).lower()

    worsening_pressure = 0.0
    if sleep_hours and sleep_hours < 5:
        worsening_pressure += 0.03
    if exercise_days < 2:
        worsening_pressure += 0.03
    if water_intake < 1.5:
        worsening_pressure += 0.02
    if junk_food in {"daily", "often"}:
        worsening_pressure += 0.03
    if breakfast in {"rarely", "never"}:
        worsening_pressure += 0.02

    if worsening_pressure <= 0:
        return matrix

    adjusted_matrix: List[List[float]] = []
    for row_index, row in enumerate(matrix):
        adjusted = row[:]
        shift = min(worsening_pressure, adjusted[row_index] * 0.45)
        adjusted[row_index] -= shift
        target_index = min(row_index + 1, len(HEALTH_STATES) - 1)
        adjusted[target_index] += shift
        row_total = sum(adjusted)
        adjusted_matrix.append([round(value / row_total, 4) for value in adjusted])
    return adjusted_matrix


def classify_risk(data: Dict[str, object]) -> Tuple[str, int, List[str], List[str]]:
    """Classify a user into a wellness state using rule-based scoring."""
    age = float(data["age"])
    bmi = float(data["bmi"])
    systolic = float(data["systolic_bp"])
    diastolic = float(data["diastolic_bp"])
    heart_rate = float(data.get("heart_rate", 72) or 72)
    exercise_days = parse_exercise_days(data.get("exercise_frequency", 0))
    sleep_hours = float(data.get("sleep_hours", 0) or 0)
    sleep_time = float(data.get("sleep_time_hour", 23) or 23)
    water_intake = float(data.get("water_intake", 0) or 0)
    meals = float(data.get("meals_per_day", 3) or 3)
    breakfast = str(data.get("breakfast_regularity", "regular")).lower()
    junk_food = str(data.get("junk_food_frequency", "sometimes")).lower()
    fruits = str(data.get("fruit_veg_intake", "moderate")).lower()
    protein = str(data.get("protein_intake", "moderate")).lower()

    score = 0
    triggers: List[str] = []

    if age >= 65:
        score += 1
        triggers.append("Age increases the need for steady wellness habits")
    elif age >= 45:
        score += 1
        triggers.append("Age is 45 or older")

    if bmi >= 35:
        score += 2
        triggers.append("BMI is in the severe obesity range")
    elif bmi >= 30:
        score += 1
        triggers.append("BMI is in the obesity range")
    elif bmi < 18.5:
        score += 1
        triggers.append("BMI is below the healthy range")

    if systolic >= 180 or diastolic >= 120:
        score += 4
        triggers.append("Blood pressure is in hypertensive crisis range")
    elif systolic >= 140 or diastolic >= 90:
        score += 2
        triggers.append("Blood pressure is high")
    elif systolic >= 130 or diastolic >= 80:
        score += 1
        triggers.append("Blood pressure is elevated")

    if heart_rate >= 100 or heart_rate < 50:
        score += 1
        triggers.append("Resting heart rate is outside the usual resting range")

    if exercise_days < 2:
        score += 2
        triggers.append("Exercise frequency is low")
    elif exercise_days >= 5:
        score -= 1
        triggers.append("Regular exercise supports wellness")

    if sleep_hours and sleep_hours < 5:
        score += 2
        triggers.append("Sleep duration is very low")
    elif sleep_hours and sleep_hours < 6:
        score += 1
        triggers.append("Sleep duration is below the usual adult target")
    elif 7 <= sleep_hours <= 9:
        score -= 1
        triggers.append("Sleep duration is in a healthy range")
    if sleep_time >= 24 or sleep_time < 5:
        score += 1
        triggers.append("Late sleep timing may affect recovery and routine")
    if water_intake < 1.5:
        score += 1
        triggers.append("Daily water intake is low")
    elif water_intake >= 2:
        score -= 1
        triggers.append("Hydration is adequate")
    if meals < 2 or meals > 5:
        score += 1
        triggers.append("Meal pattern is irregular")
    if breakfast in {"rarely", "never"}:
        score += 1
        triggers.append("Breakfast regularity is low")
    if junk_food in {"daily", "often"}:
        score += 2
        triggers.append("Junk food frequency is high")
    elif junk_food == "rarely":
        score -= 1
        triggers.append("Junk food frequency is low")
    if fruits == "low":
        score += 1
        triggers.append("Fruit and vegetable intake is low")
    elif fruits == "high":
        score -= 1
        triggers.append("Fruit and vegetable intake supports wellness")
    if protein == "low":
        score += 1
        triggers.append("Protein intake may be low")

    if score <= 1:
        state = "Excellent"
    elif score <= 4:
        state = "Good"
    elif score <= 7:
        state = "Fair"
    else:
        state = "Needs Attention"

    return state, max(score, 0), triggers, get_recommendations(state)


def calculate_health_score(risk_score: int, data: Dict[str, object]) -> int:
    """Return a 0-100 health score where higher is better."""
    bmi = float(data.get("bmi", 0) or 0)
    exercise = parse_exercise_days(data.get("exercise_frequency", 0))
    sleep_hours = float(data.get("sleep_hours", 0) or 0)
    water_intake = float(data.get("water_intake", 0) or 0)

    score = 100 - min(risk_score * 7, 55)
    if 18.5 <= bmi < 25:
        score += 4
    if exercise >= 5:
        score += 5
    elif exercise < 2:
        score -= 5
    if 7 <= sleep_hours <= 9:
        score += 4
    elif sleep_hours and sleep_hours < 6:
        score -= 5
    if water_intake >= 2:
        score += 3

    return max(0, min(100, int(round(score))))


def calculate_disease_probabilities(data: Dict[str, object], risk_score: int) -> Dict[str, int]:
    """Estimate disease probabilities from clinical inputs and history flags."""
    age = float(data.get("age", 0) or 0)
    bmi = float(data.get("bmi", 0) or 0)
    systolic = float(data.get("systolic_bp", 0) or 0)
    diastolic = float(data.get("diastolic_bp", 0) or 0)
    sugar = float(data.get("blood_sugar", 0) or 0)
    heart_rate = float(data.get("heart_rate", 0) or 0)
    cholesterol = float(data.get("cholesterol_level", 0) or 0)
    disease = str(data.get("suspected_disease", "")).lower()
    smoking = str(data.get("smoking_status", "")).lower() == "yes"
    family_history = str(data.get("family_history", "")).lower() == "yes"
    diabetes_history = str(data.get("diabetes_history", "")).lower() == "yes"
    bp_history = str(data.get("bp_history", "")).lower() == "yes"
    heart_history = str(data.get("heart_disease_history", "")).lower() == "yes"
    cholesterol_history = str(data.get("cholesterol_history", "")).lower() == "yes"

    baseline = min(6 + risk_score * 2.2, 28)
    probabilities = {
        "Heart Disease": baseline
        + (10 if age >= 45 else 0)
        + (8 if age >= 65 else 0)
        + (14 if systolic >= 140 or diastolic >= 90 else 6 if systolic >= 130 or diastolic >= 80 else 0)
        + (14 if cholesterol >= 240 else 7 if cholesterol >= 200 else 0)
        + (10 if heart_history else 0)
        + (8 if smoking else 0)
        + (10 if any(word in disease for word in ["heart", "cardiac", "stroke"]) else 0),
        "Diabetes": baseline
        + (24 if sugar >= 200 else 16 if sugar >= 140 else 8 if sugar >= 100 else 0)
        + (12 if bmi >= 30 else 5 if bmi >= 25 else 0)
        + (12 if diabetes_history else 0)
        + (6 if family_history else 0)
        + (10 if any(word in disease for word in ["diabetes", "glucose", "sugar"]) else 0),
        "Hypertension": baseline
        + (30 if systolic >= 160 or diastolic >= 100 else 22 if systolic >= 140 or diastolic >= 90 else 10 if systolic >= 130 or diastolic >= 80 else 0)
        + (10 if bp_history else 0)
        + (5 if bmi >= 30 else 0)
        + (6 if cholesterol_history else 0)
        + (10 if any(word in disease for word in ["hypertension", "blood pressure", "bp"]) else 0),
        "Obesity": 5
        + (12 if bmi >= 25 else 0)
        + (32 if bmi >= 30 else 0)
        + (18 if bmi >= 35 else 0)
        + (5 if risk_score >= 5 else 0),
        "Respiratory Disease": baseline
        + (26 if smoking else 0)
        + (10 if heart_rate >= 100 else 0)
        + (12 if any(word in disease for word in ["asthma", "respiratory", "lung", "breathing", "cough"]) else 0),
        "Kidney Disease": baseline
        + (14 if sugar >= 140 else 0)
        + (14 if systolic >= 140 or diastolic >= 90 else 0)
        + (8 if diabetes_history else 0)
        + (6 if bp_history else 0)
        + (6 if family_history else 0)
        + (10 if "kidney" in disease else 0),
    }
    return {name: max(1, min(95, int(round(value)))) for name, value in probabilities.items()}


def get_recommendations(state: str) -> List[str]:
    """Return practical recommendations for each wellness state."""
    recommendations = {
        "Excellent": [
            "Maintain regular physical activity and balanced nutrition.",
            "Keep consistent sleep timing, hydration, and preventive checkups.",
            "Continue healthy sleep, hydration, and stress-management habits.",
        ],
        "Good": [
            "Increase exercise frequency gradually and reduce processed foods.",
            "Track sleep timing, water intake, BMI, blood pressure, and heart rate.",
            "Improve one food habit at a time, starting with breakfast or vegetables.",
        ],
        "Fair": [
            "Prioritize regular sleep, exercise, hydration, and balanced meals.",
            "Reduce junk food frequency and increase fruit, vegetable, and protein intake.",
            "Monitor wellness indicators weekly and review persistent abnormal vitals.",
        ],
        "Needs Attention": [
            "Make significant lifestyle changes with guidance from a qualified professional if needed.",
            "Focus first on sleep duration, sleep timing, daily activity, and food quality.",
            "Recheck blood pressure, resting heart rate, and BMI after lifestyle changes.",
        ],
    }
    return recommendations.get(state, recommendations["Good"])


def build_lifestyle_plan(data: Dict[str, object], state: str) -> Dict[str, List[str]]:
    """Build a practical diet, sleep, and stress plan from user inputs."""
    diet_preference = str(data.get("diet_preference", "Balanced")).strip() or "Balanced"
    sleep_hours = float(data.get("sleep_hours", 0) or 0)

    diet_plan = [
        f"Use a {diet_preference.lower()} eating pattern with regular meals, vegetables, protein, fiber, and hydration.",
        "Limit sugary drinks, ultra-processed foods, and excess salt when possible.",
    ]
    diet_plan.append("Keep breakfast regular, reduce junk food frequency, and include fruit or vegetables daily.")

    sleep_plan = [
        "Target a consistent sleep and wake time.",
        "Most adults use 7-9 hours as a general sleep target; individual medical needs can differ.",
    ]
    if sleep_hours and sleep_hours < 6:
        sleep_plan.append("Current sleep is low, so prioritize earlier bedtime, reduced late caffeine, and a wind-down routine.")

    activity_plan = [
        "Aim for repeatable exercise days each week rather than sudden intense activity.",
        "Use water intake and meal regularity as daily habit checkpoints.",
    ]

    return {"diet": diet_plan, "sleep": sleep_plan, "stress": activity_plan}


def one_hot_state_vector(state: str) -> List[float]:
    """Encode the current wellness state as a one-hot row probability vector π(0).

    Example: state="Good" → [0.0, 1.0, 0.0, 0.0]
    (positions map to [Excellent, Good, Fair, Needs Attention])
    This vector is the starting distribution for the Chapman–Kolmogorov equation.
    """
    state = LEGACY_STATE_MAP.get(state, state)
    if state not in HEALTH_STATES:
        raise ValueError(f"Unknown health state: {state}")
    vector = [0.0] * len(HEALTH_STATES)
    vector[HEALTH_STATES.index(state)] = 1.0
    return vector


def vector_matrix_multiply(vector: List[float], matrix: List[List[float]]) -> List[float]:
    """Multiply a row probability vector π by a square matrix M: result = π × M.

    Used in the Chapman–Kolmogorov step: π(0) × P^n → π(n).
    Each element of the result is the dot product of the input vector with one
    column of the matrix, giving the marginal probability for that state.
    """
    if not matrix or any(len(row) != len(vector) for row in matrix):
        raise ValueError("Transition matrix dimensions must match the state vector.")
    result = []
    for col in range(len(matrix[0])):
        value = sum(vector[row] * matrix[row][col] for row in range(len(vector)))
        result.append(round(value, 6))
    return result


def matrix_multiply(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices."""
    if not a or not b or any(len(row) != len(a[0]) for row in a) or any(len(row) != len(b[0]) for row in b) or len(a[0]) != len(b):
        raise ValueError("Matrix dimensions are not compatible for multiplication.")
    rows = len(a)
    cols = len(b[0])
    inner = len(b)
    product = []
    for i in range(rows):
        row = []
        for j in range(cols):
            row.append(round(sum(a[i][k] * b[k][j] for k in range(inner)), 6))
        product.append(row)
    return product


def matrix_power(matrix: List[List[float]], n: int) -> List[List[float]]:
    """Compute the n-step transition matrix P^n for the Chapman–Kolmogorov equation.

    Applies the identity P^n = P × P × … × P (n times).
    The (i, j) entry of P^n is the probability of transitioning from state i
    to state j in exactly n steps.
    """
    if n < 1:
        raise ValueError("Prediction step n must be at least 1.")
    result = matrix
    for _ in range(1, n):
        result = matrix_multiply(result, matrix)
    return result


def validate_transition_matrix(matrix: List[List[float]]) -> None:
    """Validate a square transition matrix for the configured health states."""
    if len(matrix) != len(HEALTH_STATES) or any(len(row) != len(HEALTH_STATES) for row in matrix):
        raise ValueError("Transition matrix must match the number of health states.")
    for row in matrix:
        if any(probability < 0 for probability in row):
            raise ValueError("Transition probabilities cannot be negative.")
        if abs(sum(row) - 1.0) > 0.001:
            raise ValueError("Each transition matrix row must sum to 1.0.")


def predict_distribution(
    current_state: str,
    steps: int,
    transition_matrix: List[List[float]] | None = None,
) -> Dict[str, float]:
    """Apply the Chapman–Kolmogorov equation: π(n) = π(0) × P^n.

    Steps:
      1. Encode current_state as a one-hot vector π(0).
      2. Compute P^n via matrix_power() (n-step transition matrix).
      3. Multiply π(0) × P^n to get the n-step probability distribution π(n).
      4. Return each state's probability as a percentage.
    """
    original_state = current_state
    current_state = LEGACY_STATE_MAP.get(current_state, current_state)
    transition_matrix = transition_matrix or TRANSITION_MATRIX
    validate_transition_matrix(transition_matrix)
    current_vector = one_hot_state_vector(current_state)
    transition_power = matrix_power(transition_matrix, steps)
    future_vector = vector_matrix_multiply(current_vector, transition_power)
    distribution = {
        state: round(probability * 100, 2)
        for state, probability in zip(HEALTH_STATES, future_vector)
    }
    if original_state in LEGACY_STATE_MAP:
        for legacy_state, current_label in LEGACY_STATE_MAP.items():
            distribution[legacy_state] = distribution[current_label]
    return distribution


def forecast_all(
    current_state: str,
    transition_matrix: List[List[float]] | None = None,
    periods: List[int] | None = None,
) -> Dict[int, Dict[str, float]]:
    """Build forecasts for all configured month horizons."""
    periods = periods or FORECAST_MONTHS
    return {
        period: predict_distribution(current_state, period, transition_matrix)
        for period in periods
    }


def most_likely_state(distribution: Dict[str, float]) -> str:
    """Return the state with the highest probability."""
    return max(distribution, key=distribution.get)


def high_priority_probability(distribution: Dict[str, float]) -> float:
    """Return the probability of being Fair or Needs Attention."""
    return round(distribution.get("Fair", 0.0) + distribution.get("Needs Attention", 0.0), 2)


def fine_probability(distribution: Dict[str, float]) -> float:
    """Return probability of being Excellent or Good."""
    return round(distribution.get("Excellent", 0.0) + distribution.get("Good", 0.0), 2)


def scenario_forecasts(current_state: str, periods: List[int] | None = None) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Compare favorable and unfavorable habit scenarios."""
    periods = periods or FORECAST_MONTHS
    return {
        "healthy_habits": forecast_all(current_state, FAVORABLE_TRANSITION_MATRIX, periods),
        "unhealthy_habits": forecast_all(current_state, UNFAVORABLE_TRANSITION_MATRIX, periods),
    }


def state_delta(current_state: str, previous_state: str | None) -> int | None:
    """Return severity movement from a previous state to the current state."""
    current_state = LEGACY_STATE_MAP.get(current_state, current_state)
    previous_state = LEGACY_STATE_MAP.get(previous_state, previous_state)
    if current_state not in STATE_SEVERITY or previous_state not in STATE_SEVERITY:
        return None
    return STATE_SEVERITY[current_state] - STATE_SEVERITY[previous_state]


def compute_transition_matrix_from_records(
    records: List[Dict[str, object]],
    state_field: str = "risk_state",
    person_field: str = "person_id",
    time_field: str = "created_at",
    fallback_matrix: List[List[float]] | None = None,
) -> Tuple[List[List[int]], List[List[float]]]:
    """Compute counts and row-normalized transition probabilities from stored records.

    - If `records` contains multiple people, transitions are computed per-person
      (consecutive records for the same `person_id`) and then aggregated.
    - Returns (counts_matrix, prob_matrix) where both matrices follow the order
      in `HEALTH_STATES`.
    - If a row has no observed transitions, the matching fallback row is used.
    """
    state_index = {s: i for i, s in enumerate(HEALTH_STATES)}
    n = len(HEALTH_STATES)
    counts = [[0 for _ in range(n)] for _ in range(n)]
    fallback_matrix = fallback_matrix or TRANSITION_MATRIX

    persons: Dict[str, List[Dict[str, object]]] = {}
    for r in records:
        pid = str(r.get(person_field, ""))
        if not pid:
            continue
        persons.setdefault(pid, []).append(r)

    for recs in persons.values():
        recs_sorted = sorted(recs, key=lambda x: x.get(time_field, ""))
        states = [
            LEGACY_STATE_MAP.get(r.get(state_field), r.get(state_field))
            for r in recs_sorted
            if LEGACY_STATE_MAP.get(r.get(state_field), r.get(state_field)) in state_index
        ]
        for a, b in zip(states, states[1:]):
            i = state_index.get(a)
            j = state_index.get(b)
            if i is not None and j is not None:
                counts[i][j] += 1

    probs: List[List[float]] = []
    for i in range(n):
        row = counts[i]
        total = sum(row)
        if total == 0:
            probs.append([round(probability, 4) for probability in fallback_matrix[i]])
        else:
            probs.append([round(c / total, 4) for c in row])

    return counts, probs
