import csv
import io
import json
import os
import unittest
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image as PILImage
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")
os.environ.setdefault("JWT_SECRET_KEY", "registration-export-test-secret-key")

from app.core.security import verify_password
from app.database import Base, get_db
from app.main import app
from app.models import (
    AnalysisRun,
    Artifact,
    Image as ImageRecord,
    ImagingCase,
    ModelVersion,
    Patient,
    Report,
    Segment,
    StenosisFinding,
    User,
)


@compiles(JSONB, "sqlite")
def compile_jsonb_for_sqlite(type_, compiler, **kwargs):
    return "JSON"


BASE_DIR = Path(__file__).resolve().parents[1]


class RegistrationAndReportExportTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )

        def override_get_db():
            with self.session_factory() as db:
                yield db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)
        self.created_paths = []

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.clear()
        for path in self.created_paths:
            path.unlink(missing_ok=True)
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def register_payload(self, **overrides):
        payload = {
            "email": f"user-{uuid.uuid4().hex}@example.com",
            "username": f"user-{uuid.uuid4().hex[:12]}",
            "password": "valid-test-password",
            "full_name": "Test Researcher",
        }
        payload.update(overrides)
        return payload

    def register_and_login(self, payload=None):
        payload = payload or self.register_payload()
        response = self.client.post("/auth/register", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login.status_code, 200, login.text)
        return response.json(), {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }

    def test_registration_hashes_password_and_authenticates_new_user(self):
        payload = self.register_payload(username="  Research_User  ")
        response = self.client.post("/auth/register", json=payload)

        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["username"], "research_user")
        self.assertEqual(body["role"], "medical_researcher")
        self.assertEqual(
            body["message"],
            "Registration successful. Please sign in.",
        )
        self.assertNotIn("password", body)

        with self.session_factory() as db:
            user = db.scalar(select(User).where(User.email == payload["email"]))
            self.assertIsNotNone(user)
            self.assertNotEqual(user.password_hash, payload["password"])
            self.assertTrue(verify_password(payload["password"], user.password_hash))

        login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login.status_code, 200, login.text)

    def test_duplicate_email_and_username_return_conflict(self):
        payload = self.register_payload(username="unique_researcher")
        first = self.client.post("/auth/register", json=payload)
        self.assertEqual(first.status_code, 201, first.text)

        duplicate_email = self.register_payload(
            email=payload["email"],
            username="another_researcher",
        )
        email_response = self.client.post("/auth/register", json=duplicate_email)
        self.assertEqual(email_response.status_code, 409)
        self.assertIn("email", email_response.json()["detail"].lower())

        duplicate_username = self.register_payload(
            username="UNIQUE_RESEARCHER",
        )
        username_response = self.client.post(
            "/auth/register",
            json=duplicate_username,
        )
        self.assertEqual(username_response.status_code, 409)
        self.assertIn("username", username_response.json()["detail"].lower())
        self.assertIn("taken", username_response.json()["detail"].lower())

    def test_validation_rejects_bad_fields_and_privileged_role_assignment(self):
        invalid_cases = [
            ({"email": "not-an-email"}, "email"),
            ({"username": "x"}, "username"),
            ({"password": "short"}, "password"),
            ({"full_name": " "}, "full_name"),
            ({"role": "administrator"}, "role"),
        ]
        for changes, expected_field in invalid_cases:
            with self.subTest(field=expected_field):
                response = self.client.post(
                    "/auth/register",
                    json=self.register_payload(**changes),
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertTrue(
                    any(
                        expected_field in issue.get("loc", [])
                        for issue in response.json()["detail"]
                    )
                )
                if expected_field == "password":
                    self.assertNotIn('"input"', response.text)

    def test_database_failure_returns_safe_error_and_rolls_back(self):
        for failure_stage in ("lookup", "persist"):
            with self.subTest(stage=failure_stage):
                failed_session = Mock()
                if failure_stage == "lookup":
                    failed_session.scalar.side_effect = SQLAlchemyError(
                        "private database detail"
                    )
                else:
                    failed_session.scalar.return_value = None
                    failed_session.flush.side_effect = SQLAlchemyError(
                        "private database detail"
                    )

                def override_failed_db():
                    yield failed_session

                app.dependency_overrides[get_db] = override_failed_db
                response = self.client.post(
                    "/auth/register",
                    json=self.register_payload(),
                )

                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.json()["detail"], "Could not register user")
                self.assertNotIn("private database detail", response.text)
                failed_session.rollback.assert_called_once()

    def create_saved_report(self, headers):
        unique_id = uuid.uuid4().hex
        patient_response = self.client.post(
            "/patients",
            headers=headers,
            json={
                "patient_code": f"PAT-{unique_id[:12]}",
                "age": 61,
                "gender": "unknown",
            },
        )
        self.assertEqual(patient_response.status_code, 201, patient_response.text)
        patient_id = patient_response.json()["id"]
        case_response = self.client.post(
            "/cases",
            headers=headers,
            json={
                "patient_id": patient_id,
                "modality": "Angiography",
                "scan_date": date.today().isoformat(),
                "anatomical_region": "Coronary arteries",
            },
        )
        self.assertEqual(case_response.status_code, 201, case_response.text)
        case_id = case_response.json()["id"]

        with self.session_factory() as db:
            user = db.scalar(select(User).where(User.email.like("user-%@example.com")))
            case = db.get(ImagingCase, case_id)
            patient = db.get(Patient, patient_id)
            image = ImageRecord(
                case_id=case.id,
                uploaded_by=user.id,
                original_filename="angiogram.png",
                storage_path="uploads/angiogram.png",
                file_format="png",
                width=512,
                height=512,
            )
            model = ModelVersion(
                model_name="Test segmentation model",
                version="test-v1",
                architecture="U-Net",
                framework="PyTorch",
            )
            db.add_all([image, model])
            db.flush()
            run = AnalysisRun(
                case_id=case.id,
                image_id=image.id,
                model_version_id=model.id,
                started_by=user.id,
                status="completed",
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )
            db.add(run)
            db.flush()
            db.add(
                Segment(
                    analysis_run_id=run.id,
                    label="baseline_unet_artery_mask",
                    confidence=0.87,
                )
            )
            for location, narrowing, severity in (
                ("region-1", 42.5, "Moderate"),
                ("region-2", 73.0, "Severe"),
            ):
                db.add(
                    StenosisFinding(
                        analysis_run_id=run.id,
                        segment_location=location,
                        stenosis_percentage=narrowing,
                        severity=severity,
                        measurement_details={
                            "measurement_available": True,
                            "minimum_diameter_pixels": 2.0,
                            "reference_diameter_pixels": 3.5,
                        },
                    )
                )

            vessel_filename = f"vessel-export-{unique_id}.json"
            vessel_path = BASE_DIR / "processed" / "predictions" / vessel_filename
            vessel_path.parent.mkdir(parents=True, exist_ok=True)
            vessel_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "centerline_pixels": 42,
                        "minimum_width_px": 2.0,
                        "median_width_px": 3.0,
                        "maximum_width_px": 5.0,
                        "measurement_unit": "pixels",
                    }
                ),
                encoding="utf-8",
            )
            self.created_paths.append(vessel_path)
            db.add(
                Artifact(
                    analysis_run_id=run.id,
                    image_id=image.id,
                    artifact_type="vessel_analysis",
                    storage_path=vessel_path.relative_to(BASE_DIR).as_posix(),
                    mime_type="application/json",
                )
            )
            visualization_path = (
                BASE_DIR
                / "processed"
                / "predictions"
                / f"report-overlay-{unique_id}.png"
            )
            PILImage.new("RGB", (16, 16), color=(0, 120, 200)).save(
                visualization_path
            )
            self.created_paths.append(visualization_path)
            db.add(
                Artifact(
                    analysis_run_id=run.id,
                    image_id=image.id,
                    artifact_type="localization_overlay",
                    storage_path=visualization_path.relative_to(BASE_DIR).as_posix(),
                    mime_type="image/png",
                )
            )
            report = Report(
                case_id=case.id,
                analysis_run_id=run.id,
                created_by=user.id,
                summary="Two saved findings for export tests.",
            )
            db.add(report)
            db.commit()
            report_id = report.id
        return report_id, patient_id, case_id

    def test_pdf_csv_and_json_exports_include_saved_results(self):
        _, headers = self.register_and_login()
        report_id, patient_id, case_id = self.create_saved_report(headers)

        pdf = self.client.get(
            f"/reports/{report_id}/export/pdf",
            headers=headers,
        )
        self.assertEqual(pdf.status_code, 200, pdf.text)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf.content[-1024:])

        csv_response = self.client.get(
            f"/reports/{report_id}/export/csv",
            headers=headers,
        )
        self.assertEqual(csv_response.status_code, 200, csv_response.text)
        records = list(csv.DictReader(io.StringIO(csv_response.text)))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["patient_id"], patient_id)
        self.assertEqual(records[0]["case_id"], case_id)
        self.assertEqual(records[0]["detected_region"], "region-1")
        self.assertEqual(records[1]["detected_region"], "region-2")
        self.assertEqual(records[1]["estimated_narrowing_percentage"], "73.00")
        self.assertIn("minimum_diameter_pixels", records[0]["vessel_measurements"])
        self.assertEqual(records[0]["model_version"], "test-v1")

        json_response = self.client.get(
            f"/reports/{report_id}/export/json",
            headers=headers,
        )
        self.assertEqual(json_response.status_code, 200, json_response.text)
        exported = json_response.json()
        self.assertEqual(exported["patient"]["id"], patient_id)
        self.assertEqual(exported["case"]["id"], case_id)
        self.assertEqual(exported["analysis"]["model"]["version"], "test-v1")
        self.assertEqual(exported["analysis"]["vessel_analysis"]["centerline_pixels"], 42)
        self.assertEqual(len(exported["analysis"]["run"]["stenosis_findings"]), 2)
        self.assertNotIn("password", json_response.text.lower())
        self.assertIn("not a standalone clinical diagnosis", exported["disclaimer"])

    def test_empty_report_exports_and_existing_json_route(self):
        _, headers = self.register_and_login()
        patient = self.client.post(
            "/patients",
            headers=headers,
            json={
                "patient_code": f"EMPTY-{uuid.uuid4().hex[:10]}",
                "age": 40,
                "gender": "unknown",
            },
        ).json()
        case = self.client.post(
            "/cases",
            headers=headers,
            json={
                "patient_id": patient["id"],
                "modality": "CT",
                "scan_date": date.today().isoformat(),
            },
        ).json()

        with self.session_factory() as db:
            user = db.scalar(select(User).where(User.email.like("user-%@example.com")))
            report = Report(
                case_id=case["id"],
                created_by=user.id,
                summary=None,
            )
            db.add(report)
            db.commit()
            report_id = report.id

        for export_format in ("pdf", "csv", "json"):
            response = self.client.get(
                f"/reports/{report_id}/export/{export_format}",
                headers=headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
        csv_rows = list(
            csv.DictReader(
                io.StringIO(
                    self.client.get(
                        f"/reports/{report_id}/export/csv",
                        headers=headers,
                    ).text
                )
            )
        )
        self.assertEqual(len(csv_rows), 1)
        self.assertEqual(csv_rows[0]["detected_region"], "")

        compatibility = self.client.get(
            f"/reports/{report_id}/download",
            headers=headers,
        )
        self.assertEqual(compatibility.status_code, 200)
        self.assertIsNone(compatibility.json()["analysis_run"])

    def test_report_exports_require_authentication_and_case_ownership(self):
        _, owner_headers = self.register_and_login()
        report_id, _, _ = self.create_saved_report(owner_headers)
        _, other_headers = self.register_and_login()

        missing_auth = self.client.get(f"/reports/{report_id}/export/json")
        self.assertEqual(missing_auth.status_code, 401)
        forbidden = self.client.get(
            f"/reports/{report_id}/export/pdf",
            headers=other_headers,
        )
        self.assertEqual(forbidden.status_code, 403)


if __name__ == "__main__":
    unittest.main()
