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
from app.core.security import create_access_token
from app.database import Base, get_db
from app.main import app
from app.models import (
    AnalysisRun,
    Artifact,
    Image as ImageRecord,
    ImagingCase,
    ModelVersion,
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
        payload.setdefault("requested_role", "clinician")
        response = self.client.post("/auth/register", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        admin_headers = self.create_admin_headers()
        approval = self.client.post(
            f"/auth/admin/users/{response.json()['id']}/approve",
            headers=admin_headers,
            json={},
        )
        self.assertEqual(approval.status_code, 200, approval.text)
        login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login.status_code, 200, login.text)
        return response.json(), {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }

    def create_admin_headers(self):
        admin = User(
            id=uuid.uuid4().hex,
            email=f"admin-{uuid.uuid4().hex}@example.com",
            username=f"admin-{uuid.uuid4().hex[:12]}",
            password_hash="unused",
            full_name="Test Administrator",
            role="admin",
            account_status="active",
            is_active=True,
        )
        with self.session_factory() as db:
            db.add(admin)
            db.commit()
        token = create_access_token(admin.id, "admin")
        return {"Authorization": f"Bearer {token}"}

    def test_registration_hashes_password_and_authenticates_new_user(self):
        payload = self.register_payload(username="  Research_User  ")
        response = self.client.post("/auth/register", json=payload)

        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["username"], "research_user")
        self.assertEqual(body["role"], "medical_researcher")
        self.assertEqual(body["requested_role"], "medical_researcher")
        self.assertEqual(body["account_status"], "pending")
        self.assertEqual(
            body["message"],
            "Registration submitted. An administrator must approve your account before sign-in.",
        )
        self.assertNotIn("password", body)

        with self.session_factory() as db:
            user = db.scalar(select(User).where(User.email == payload["email"]))
            self.assertIsNotNone(user)
            self.assertNotEqual(user.password_hash, payload["password"])
            self.assertFalse(user.is_active)
            self.assertTrue(verify_password(payload["password"], user.password_hash))

        pending_login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(pending_login.status_code, 403)
        self.assertIn("pending", pending_login.json()["detail"].lower())

        approval = self.client.post(
            f"/auth/admin/users/{body['id']}/approve",
            headers=self.create_admin_headers(),
            json={},
        )
        self.assertEqual(approval.status_code, 200, approval.text)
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
            ({"requested_role": "admin"}, "requested_role"),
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

    def test_registration_requires_admin_approval_and_admin_routes_are_restricted(self):
        payload = self.register_payload(requested_role="data_scientist")
        registration = self.client.post("/auth/register", json=payload)
        self.assertEqual(registration.status_code, 201, registration.text)
        user_id = registration.json()["id"]

        pending_login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(pending_login.status_code, 403)
        self.assertEqual(
            self.client.get("/auth/admin/users").status_code,
            401,
        )

        _, clinician_headers = self.register_and_login()
        forbidden = self.client.get(
            "/auth/admin/users",
            headers=clinician_headers,
        )
        self.assertEqual(forbidden.status_code, 403)

        admin_headers = self.create_admin_headers()
        approved = self.client.post(
            f"/auth/admin/users/{user_id}/approve",
            headers=admin_headers,
            json={},
        )
        self.assertEqual(approved.status_code, 200, approved.text)
        self.assertEqual(approved.json()["role"], "data_scientist")
        self.assertEqual(approved.json()["account_status"], "active")

        login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login.status_code, 200, login.text)
        audit = self.client.get(
            "/auth/admin/audit-logs",
            headers=admin_headers,
        )
        self.assertEqual(audit.status_code, 200, audit.text)
        self.assertIn(
            "registration_approved",
            [entry["action"] for entry in audit.json()],
        )

    def test_case_assignment_research_approval_and_data_scientist_restrictions(self):
        _, owner_headers = self.register_and_login()
        _, assigned_headers = self.register_and_login()
        _, researcher_headers = self.register_and_login(
            self.register_payload(requested_role="medical_researcher")
        )
        _, data_scientist_headers = self.register_and_login(
            self.register_payload(requested_role="data_scientist")
        )

        patient = self.client.post(
            "/patients",
            headers=owner_headers,
            json={
                "patient_code": f"RBAC-{uuid.uuid4().hex[:12]}",
                "age": 55,
                "gender": "unknown",
            },
        )
        self.assertEqual(patient.status_code, 201, patient.text)
        case = self.client.post(
            "/cases",
            headers=owner_headers,
            json={
                "patient_id": patient.json()["id"],
                "modality": "Angiography",
                "scan_date": date.today().isoformat(),
                "anatomical_region": "Coronary arteries",
            },
        )
        self.assertEqual(case.status_code, 201, case.text)
        case_id = case.json()["id"]

        self.assertEqual(
            self.client.get(f"/cases/{case_id}", headers=assigned_headers).status_code,
            403,
        )
        assigned_user = self.client.get(
            "/auth/me",
            headers=assigned_headers,
        ).json()
        admin_headers = self.create_admin_headers()
        grant = self.client.post(
            f"/cases/{case_id}/access-grants",
            headers=admin_headers,
            json={"user_id": assigned_user["id"]},
        )
        self.assertEqual(grant.status_code, 201, grant.text)
        self.assertEqual(
            self.client.get(f"/cases/{case_id}", headers=assigned_headers).status_code,
            200,
        )

        approval = self.client.patch(
            f"/cases/{case_id}/research-approval",
            headers=admin_headers,
            json={"approved": True},
        )
        self.assertEqual(approval.status_code, 200, approval.text)
        self.assertEqual(
            self.client.get(
                f"/patients/{patient.json()['id']}",
                headers=researcher_headers,
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(
                f"/cases/{case_id}",
                headers=data_scientist_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                f"/patients/{patient.json()['id']}",
                headers=data_scientist_headers,
            ).status_code,
            403,
        )

    def test_role_and_status_changes_take_effect_and_last_admin_is_protected(self):
        payload = self.register_payload(requested_role="clinician")
        registration = self.client.post("/auth/register", json=payload)
        self.assertEqual(registration.status_code, 201, registration.text)
        admin_a = self.create_admin_headers()
        admin_b = self.create_admin_headers()
        approval = self.client.post(
            f"/auth/admin/users/{registration.json()['id']}/approve",
            headers=admin_a,
            json={},
        )
        self.assertEqual(approval.status_code, 200, approval.text)
        login = self.client.post(
            "/auth/login",
            json={"email": payload["email"], "password": payload["password"]},
        )
        self.assertEqual(login.status_code, 200, login.text)
        user_headers = {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }
        user = self.client.get("/auth/me", headers=user_headers).json()

        role_update = self.client.patch(
            f"/auth/admin/users/{user['id']}/role",
            headers=admin_a,
            json={"role": "data_scientist"},
        )
        self.assertEqual(role_update.status_code, 200, role_update.text)
        self.assertEqual(
            self.client.get("/patients", headers=user_headers).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/cases", headers=user_headers).status_code,
            403,
        )

        user_id_a = self.client.get("/auth/me", headers=admin_a).json()["id"]
        user_id_b = self.client.get("/auth/me", headers=admin_b).json()["id"]
        remove_second_admin = self.client.patch(
            f"/auth/admin/users/{user_id_b}/status",
            headers=admin_a,
            json={"status": "suspended"},
        )
        self.assertEqual(remove_second_admin.status_code, 200)
        last_admin_change = self.client.patch(
            f"/auth/admin/users/{user_id_a}/status",
            headers=admin_a,
            json={"status": "suspended"},
        )
        self.assertEqual(last_admin_change.status_code, 409)

        suspend_user = self.client.patch(
            f"/auth/admin/users/{user['id']}/status",
            headers=admin_a,
            json={"status": "suspended"},
        )
        self.assertEqual(suspend_user.status_code, 200, suspend_user.text)
        inactive_profile = self.client.get("/auth/me", headers=user_headers)
        self.assertEqual(inactive_profile.status_code, 403)
        self.assertEqual(
            inactive_profile.headers.get("x-account-status"),
            "suspended",
        )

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
        patient_code = f"PAT-{unique_id[:12]}"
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
                    artery_name="Left anterior descending",
                    confidence=0.87,
                )
            )
            db.add(
                Segment(
                    analysis_run_id=run.id,
                    label="right_coronary_artery_mask",
                    artery_name="Right coronary artery",
                    confidence=0.91,
                )
            )
            for vessel, location, narrowing, severity in (
                ("Left anterior descending", "region-1", 42.5, "Moderate"),
                ("Right coronary artery", "region-2", 73.0, "Severe"),
            ):
                db.add(
                    StenosisFinding(
                        analysis_run_id=run.id,
                        artery_name=vessel,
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
        return report_id, patient_code

    def test_pdf_csv_and_json_exports_include_saved_results(self):
        _, headers = self.register_and_login()
        report_id, patient_code = self.create_saved_report(headers)

        pdf = self.client.get(
            f"/reports/{report_id}/export/pdf",
            headers=headers,
        )
        self.assertEqual(pdf.status_code, 200, pdf.text)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf.content[-1024:])
        self.assertIn(b"/Subtype /Image", pdf.content)

        csv_response = self.client.get(
            f"/reports/{report_id}/export/csv",
            headers=headers,
        )
        self.assertEqual(csv_response.status_code, 200, csv_response.text)
        records = list(
            csv.DictReader(
                io.StringIO(csv_response.content.decode("utf-8-sig"))
            )
        )
        self.assertEqual(len(records), 1)
        csv_report = records[0]
        required_fields = [
            "Patient/Case ID",
            "Imaging modality",
            "Analysis date",
            "Segmentation results",
            "Detected vessels",
            "Stenosis locations",
            "Estimated narrowing percentage",
            "Severity classification",
            "Model confidence",
            "Visualization",
            "Model version",
        ]
        self.assertEqual(list(csv_report)[:-1], required_fields)
        self.assertEqual(csv_report["Patient/Case ID"], patient_code)
        self.assertEqual(csv_report["Imaging modality"], "Angiography")
        self.assertEqual(csv_report["Model version"], "test-v1")
        self.assertEqual(
            json.loads(csv_report["Detected vessels"])["vessels"],
            ["Left anterior descending", "Right coronary artery"],
        )
        self.assertEqual(
            len(json.loads(csv_report["Stenosis locations"])["findings"]),
            2,
        )
        self.assertEqual(
            csv_report["Disclaimer"],
            "AI-assisted analysis for research support only. These experimental "
            "results are not clinically validated and are not a standalone "
            "clinical diagnosis.",
        )

        json_response = self.client.get(
            f"/reports/{report_id}/export/json",
            headers=headers,
        )
        self.assertEqual(json_response.status_code, 200, json_response.text)
        exported = json_response.json()
        self.assertEqual(set(exported), {"report", "disclaimer"})
        report_data = exported["report"]
        self.assertEqual(list(report_data), required_fields)
        self.assertEqual(report_data["Patient/Case ID"], patient_code)
        self.assertEqual(report_data["Model version"], "test-v1")
        self.assertEqual(
            report_data["Detected vessels"]["vessels"],
            ["Left anterior descending", "Right coronary artery"],
        )
        self.assertEqual(
            [finding["percentage"] for finding in report_data[
                "Estimated narrowing percentage"
            ]["findings"]],
            [42.5, 73.0],
        )
        self.assertEqual(
            [
                finding["percentage"]
                for finding in json.loads(
                    csv_report["Estimated narrowing percentage"]
                )["findings"]
            ],
            [42.5, 73.0],
        )
        self.assertEqual(
            report_data["Stenosis locations"]["status"],
            "findings_recorded",
        )
        self.assertEqual(
            len(report_data["Visualization"]),
            1,
        )
        self.assertEqual(
            report_data["Model confidence"]["segmentation"][0]["confidence"],
            0.87,
        )
        self.assertNotIn("password", json_response.text.lower())
        self.assertNotIn("age", report_data)
        self.assertNotIn("gender", report_data)
        self.assertNotIn("original_filename", json_response.text.lower())
        self.assertEqual(csv_report["Patient/Case ID"], report_data["Patient/Case ID"])
        self.assertEqual(csv_report["Model version"], report_data["Model version"])
        self.assertEqual(csv_report["Disclaimer"], exported["disclaimer"])

        compatibility = self.client.get(
            f"/reports/{report_id}/download",
            headers=headers,
        )
        self.assertEqual(compatibility.status_code, 200)
        self.assertEqual(compatibility.json(), exported)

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
                    ).content.decode("utf-8-sig")
                )
            )
        )
        self.assertEqual(len(csv_rows), 1)
        self.assertEqual(
            csv_rows[0]["Stenosis locations"],
            '{"status":"analysis_unavailable","findings":[]}',
        )
        self.assertEqual(csv_rows[0]["Model confidence"], "Unavailable")

        compatibility = self.client.get(
            f"/reports/{report_id}/download",
            headers=headers,
        )
        self.assertEqual(compatibility.status_code, 200)
        self.assertEqual(
            compatibility.json()["report"]["Stenosis locations"]["status"],
            "analysis_unavailable",
        )

        with self.session_factory() as db:
            user = db.scalar(select(User).where(User.email.like("user-%@example.com")))
            completed_run = AnalysisRun(
                case_id=case["id"],
                started_by=user.id,
                status="completed",
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )
            db.add(completed_run)
            db.flush()
            completed_report = Report(
                case_id=case["id"],
                analysis_run_id=completed_run.id,
                created_by=user.id,
            )
            db.add(completed_report)
            db.commit()
            completed_report_id = completed_report.id

        no_findings = self.client.get(
            f"/reports/{completed_report_id}/export/json",
            headers=headers,
        ).json()["report"]
        self.assertEqual(
            no_findings["Stenosis locations"]["status"],
            "no_findings_recorded",
        )
        self.assertEqual(
            no_findings["Estimated narrowing percentage"]["status"],
            "no_findings_recorded",
        )

    def test_report_exports_require_authentication_and_case_ownership(self):
        _, owner_headers = self.register_and_login()
        report_id, _ = self.create_saved_report(owner_headers)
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
