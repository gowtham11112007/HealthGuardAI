import os
import sys
import tempfile
import unittest


PROJECT_DIR = os.path.dirname(os.path.dirname(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import app as app_module
from health_model import (
    compute_transition_matrix_from_records,
    forecast_all,
    high_priority_probability,
    one_hot_state_vector,
)


class HealthModelTests(unittest.TestCase):
    def test_sparse_transition_matrix_uses_valid_fallback_rows(self):
        records = [
            {
                "person_id": "person-1",
                "created_at": "2026-01-01 09:00:00",
                "risk_state": "Healthy",
            },
            {
                "person_id": "person-1",
                "created_at": "2026-02-01 09:00:00",
                "risk_state": "At Risk",
            },
        ]

        counts, probabilities = compute_transition_matrix_from_records(records)

        self.assertEqual(counts[0], [0, 1, 0, 0])
        self.assertEqual(probabilities[0], [0.0, 1.0, 0.0, 0.0])
        for row in probabilities:
            self.assertAlmostEqual(sum(row), 1.0, places=4)

    def test_one_hot_rejects_unknown_state(self):
        with self.assertRaises(ValueError):
            one_hot_state_vector("Unknown")

    def test_forecast_accepts_valid_custom_matrix(self):
        custom_matrix = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

        forecasts = forecast_all("High Risk", custom_matrix)

        self.assertEqual(forecasts[12]["High Risk"], 100.0)
        self.assertEqual(high_priority_probability(forecasts[12]), 100.0)


class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_data_dir = app_module.DATA_DIR
        self.original_csv_path = app_module.CSV_PATH
        app_module.DATA_DIR = self.temp_dir.name
        app_module.CSV_PATH = os.path.join(self.temp_dir.name, "health_records.csv")
        app_module.app.config["TESTING"] = True
        app_module.ensure_csv_exists()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module.DATA_DIR = self.original_data_dir
        app_module.CSV_PATH = self.original_csv_path
        self.temp_dir.cleanup()

    def test_routes_render(self):
        for path in ["/", "/dashboard", "/prediction", "/history", "/assistant"]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_existing_person_submission_can_use_saved_name(self):
        person = {
            "person_id": "person-1",
            "person_name": "Saved Person",
            "contact": "MRN-1",
        }
        data = {
            "selected_person_id": "person-1",
            "person_name": "",
            "age": "40",
            "gender": "Female",
            "height_cm": "165",
            "weight_kg": "60",
            "systolic_bp": "120",
            "diastolic_bp": "80",
            "blood_sugar": "90",
            "smoking_status": "No",
            "exercise_frequency": "Medium",
        }

        parsed = app_module.parse_assessment_form(data, [person])

        self.assertEqual(parsed["person_id"], "person-1")
        self.assertEqual(parsed["person_name"], "Saved Person")
        self.assertEqual(parsed["contact"], "MRN-1")

    def test_invalid_blood_pressure_order_is_rejected(self):
        data = {
            "person_name": "New Person",
            "age": "40",
            "gender": "Female",
            "height_cm": "165",
            "weight_kg": "60",
            "systolic_bp": "80",
            "diastolic_bp": "90",
            "blood_sugar": "90",
            "smoking_status": "No",
            "exercise_frequency": "Medium",
        }

        with self.assertRaisesRegex(ValueError, "Systolic"):
            app_module.parse_assessment_form(data, [])

    def test_assistant_api_returns_json(self):
        response = self.client.post(
            "/api/assistant",
            json={"question": "What does BMI mean?", "person_id": ""},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("answer", response.get_json())

    def test_dashboard_stats_include_average_score(self):
        records = [
            {"risk_state": "Healthy", "risk_score": "1"},
            {"risk_state": "Critical", "risk_score": "9"},
        ]

        stats = app_module.build_dashboard_stats(records, [])

        self.assertEqual(stats["average_score"], 5.0)
        self.assertEqual(stats["critical_count"], 1)


if __name__ == "__main__":
    unittest.main()
