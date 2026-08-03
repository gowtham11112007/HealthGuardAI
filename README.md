# HealthGuard AI: Personalized Health Risk Forecasting Using Markov Chains and the Chapman-Kolmogorov Equation

HealthGuard AI is a local Flask web application that classifies a user's current health risk state and forecasts future health-risk probabilities using a Markov chain transition matrix.

## Features

- Dashboard with summary statistics
- Health assessment form with BMI auto calculation
- Rule-based health risk classification
- Markov-chain forecasting for 1, 3, 6, and 12 months
- Chapman-Kolmogorov n-step prediction
- Probability distribution table
- Pie, line, and bar charts with Chart.js
- Risk-based health recommendations
- CSV-based multi-person assessment history
- Add a new person or select an existing person for follow-up assessments
- Filter dashboard and history views by person
- Local HealthGuard AI assistant for common health doubts
- Person-aware assistant answers using the selected person's latest saved assessment
- Responsive sidebar dashboard interface

## Tech Stack

- Frontend: HTML, CSS, JavaScript
- Backend: Python Flask
- Data Storage: CSV file
- Charts: Chart.js

## Project Structure

```text
HealthGuardAI/
├── app.py
├── health_model.py
├── data/
│   └── health_records.csv
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   ├── prediction.html
│   └── history.html
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/
├── requirements.txt
└── README.md
```

## Setup Instructions

1. Open a terminal in the `HealthGuardAI` directory.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Flask application:

```bash
python app.py
```

4. Open the local server shown in the terminal, usually:

```text
http://127.0.0.1:5000
```

## Health States

The system uses four states:

1. Healthy
2. At Risk
3. High Risk
4. Critical

## Rule-Based Risk Classification

The application calculates BMI and scores risk factors from the submitted form:

- Age
- BMI
- Systolic and diastolic blood pressure
- Blood sugar level
- Smoking status
- Exercise frequency

The final score maps to one of the four health states. This rule-based model is intentionally transparent, so users can see which factors influenced the classification.

## Markov Chains

A Markov chain models a system that moves between states over time. In this project, the states are health risk categories. The Markov property means the next state depends on the current state, not the full history of previous states.

Example: if a user is currently `At Risk`, the model uses the `At Risk` row of the transition matrix to estimate the probabilities of moving to `Healthy`, staying `At Risk`, moving to `High Risk`, or moving to `Critical`.

## Transition Matrix

The project uses this transition probability matrix:

```text
P = [
  [0.70, 0.20, 0.10, 0.00],
  [0.10, 0.60, 0.20, 0.10],
  [0.00, 0.20, 0.60, 0.20],
  [0.00, 0.00, 0.10, 0.90]
]
```

Rows represent the current health state. Columns represent the next health state.

Each row sums to 1.0 because the user must transition into one of the possible states.

## Chapman-Kolmogorov Equation

The Chapman-Kolmogorov equation is used to calculate multi-step transition probabilities. Instead of only predicting the next month, the model calculates probabilities after `n` steps:

```text
FutureState = CurrentState × P^n
```

Where:

- `CurrentState` is a one-hot row vector for the user's current risk state.
- `P` is the transition matrix.
- `P^n` is the transition matrix multiplied by itself `n` times.
- `FutureState` is the probability distribution after `n` months.

For example, a 6-month forecast uses:

```text
CurrentState × P^6
```

## Linear Algebra Used

The application uses two linear algebra operations:

- Matrix multiplication: used to compute `P^n`.
- Vector-matrix multiplication: used to multiply the current state vector by `P^n`.

If the current state is `Healthy`, the one-hot vector is:

```text
[1, 0, 0, 0]
```

If the current state is `High Risk`, the one-hot vector is:

```text
[0, 0, 1, 0]
```

The result is a probability vector such as:

```text
[0.12, 0.28, 0.42, 0.18]
```

This means:

- 12% probability of Healthy
- 28% probability of At Risk
- 42% probability of High Risk
- 18% probability of Critical

## Probability Concepts Used

The project uses these probability concepts:

- State probability: the likelihood of being in each health state.
- Transition probability: the likelihood of moving from one state to another.
- Probability distribution: all state probabilities for a forecast horizon.
- Most likely state: the state with the highest probability in the distribution.
- Multi-step probability: the chance of reaching a future state after multiple transitions.

## CSV Storage

Assessments are saved to:

```text
data/health_records.csv
```

Each record stores user inputs, calculated BMI, current risk state, risk score, and the most likely forecast state for 1, 3, 6, and 12 months.

Each assessment row also stores:

- `person_id`
- `person_name`
- `contact`

This keeps different people separated inside the CSV. The dashboard and history pages can be filtered by person, and the prediction form can reuse an existing person for later assessments.

## HealthGuard AI Assistant

The app includes a local rule-based assistant at:

```text
/assistant
```

It can answer general questions about:

- BMI and weight risk
- Blood pressure
- Blood sugar
- Smoking risk
- Exercise
- Diet and nutrition
- Risk forecasts and Markov probabilities
- Preparing for a doctor visit

When a person is selected, the assistant can use that person's latest saved assessment as context, including BMI, blood pressure, blood sugar, smoking status, exercise frequency, current risk state, and 12-month forecast state.

The assistant does not use a paid external AI API, so the project still runs locally with:

```bash
python app.py
```

It is educational only and includes urgent-care warnings for severe symptoms.

## Important Note

This application is an educational forecasting tool. It is not a medical diagnosis system and should not replace professional medical advice.
