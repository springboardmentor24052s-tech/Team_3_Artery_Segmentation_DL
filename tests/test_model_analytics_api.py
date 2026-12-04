import uuid
import unittest
from datetime import date

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.security import create_access_token
from app.database import Base, get_db
from app.main import app
from app.models import (
    AnalysisRun,
    Artifact,
    Image,
    ImagingCase,
    Patient,
    StenosisFinding,
    User,
)


@compiles(JSONB, "sqlite")
def compile_jsonb_for_sqlite(type_, compiler, **kwargs):
    return "JSON"


class ModelAnalyticsApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=cls.engine)
        cls.session_factory = sessionmaker(
            bind=cls.engine,
            autoflush=False,
            expire_on_commit=False,
        )

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(bind=cls.engine)
        cls.engine.dispose()

    def setUp(self):
        def override_get_db():
            with self.session_factory() as db:
                yield db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)
        self.user_id = uuid.uuid4().hex
        self.patient_id = uuid.uuid4().hex
        self.case_id = uuid.uuid4().hex
        self.image_id = uuid.uuid4().hex
        self.run_id = uuid.uuid4().hex
        with self.session_factory() as db:
            db.add_all(
                [
                    User(
                        id=self.user_id,
                        email=f"scientist-{self.user_id}@example.com",
                        username=f"scientist-{self.user_id[:12]}",
                        password_hash="unused",
                        full_name="Analytics Scientist",
                        role="data_scientist",
                        account_status="active",
                        is_active=True,
                    ),
                    Patient(
                        id=self.patient_id,
                        patient_code="PATIENT-PRIVATE",
                        age=61,
                        gender="unknown",
                        created_by=self.user_id,
                    ),
                    ImagingCase(
                        id=self.case_id,
                        patient_id=self.patient_id,
                        created_by=self.user_id,
                        modality="Angiography",
                        scan_date=date(2026, 1, 1),
                        anatomical_region="Coronary arteries",
                    ),
                    Image(
                        id=self.image_id,
                        case_id=self.case_id,
                        uploaded_by=self.user_id,
                        original_filename="private.png",
                        storage_path="uploads/private.png",
                    ),
                    AnalysisRun(
                        id=self.run_id,
                        case_id=self.case_id,
                        image_id=self.image_id,
                        started_by=self.user_id,
                        status="completed",
                    ),
                    Artifact(
                        analysis_run_id=self.run_id,
                        image_id=self.image_id,
                        artifact_type="stenosis_mask",
                        storage_path="processed/predictions/mask.png",
                    ),
                    StenosisFinding(
                        analysis_run_id=self.run_id,
                        severity="Mild",
                        stenosis_percentage=32.5,
                    ),
                    StenosisFinding(
                        analysis_run_id=self.run_id,
                        severity="Unavailable",
                        stenosis_percentage=None,
                    ),
                ]
            )
            db.commit()

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.clear()
        with self.session_factory() as db:
            for model in (StenosisFinding, Artifact, AnalysisRun, Image, ImagingCase, Patient, User):
                db.query(model).delete()
            db.commit()

    def test_requires_authentication_and_data_scientist_role(self):
        self.assertEqual(self.client.get("/model-analytics").status_code, 401)

        denied_users = [
            User(
                id=uuid.uuid4().hex,
                email=f"{role}-{uuid.uuid4().hex}@example.com",
                username=f"{role}-{uuid.uuid4().hex[:12]}",
                password_hash="unused",
                full_name=f"Test {role}",
                role=role,
                account_status="active",
                is_active=True,
            )
            for role in ("clinician", "admin", "medical_researcher")
        ]
        with self.session_factory() as db:
            db.add_all(denied_users)
            db.commit()
        for user in denied_users:
            headers = {
                "Authorization": (
                    f"Bearer {create_access_token(user.id, user.role)}"
                )
            }
            with self.subTest(role=user.role):
                self.assertEqual(
                    self.client.get("/model-analytics", headers=headers).status_code,
                    403,
                )

    def test_returns_aggregate_metrics_without_patient_identifiers(self):
        headers = {
            "Authorization": (
                f"Bearer {create_access_token(self.user_id, 'data_scientist')}"
            )
        }
        response = self.client.get("/model-analytics", headers=headers)

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["stenosis"]["totalAnalyzedImages"], 1)
        self.assertEqual(payload["stenosis"]["successfulPredictions"], 1)
        self.assertEqual(payload["stenosis"]["successfulMeasurements"], 1)
        self.assertEqual(payload["stenosis"]["unavailableMeasurements"], 1)
        self.assertEqual(payload["stenosis"]["severityDistribution"]["Mild"], 1)
        self.assertEqual(payload["stenosis"]["severityDistribution"]["Unavailable"], 1)
        self.assertEqual(
            payload["stenosis"]["narrowingPercentage"]["distribution"][1],
            {"range": "20-40%", "count": 1},
        )
        self.assertIsNone(payload["stenosis"]["failedPredictions"])
        self.assertNotIn("PATIENT-PRIVATE", response.text)
        self.assertTrue(payload["comparison"]["available"])

        models = {model["name"]: model for model in payload["models"]}
        baseline = models["Baseline U-Net artery segmentation"]
        self.assertTrue(
            baseline["checkpoint"].endswith("unet_baseline_round2_best.pth")
        )
        self.assertEqual(baseline["evaluation"]["epoch"], 11)
        self.assertEqual(baseline["evaluation"]["threshold"], 0.4)
        self.assertAlmostEqual(baseline["evaluation"]["metrics"]["dice"], 0.5208)
        for key, expected in {
            "precision": 0.462052,
            "recall": 0.592214,
            "specificity": 0.994131,
            "pixelAccuracy": 0.990739,
            "meanImageDice": 0.488088,
            "hausdorffDistance": 111.864632,
            "surfaceDistance": 31.938071,
        }.items():
            self.assertEqual(baseline["evaluation"]["metrics"][key], expected)

        attention = models["Attention U-Net"]
        self.assertTrue(
            attention["checkpoint"].endswith("attention_unet_round2_best.pth")
        )
        self.assertEqual(attention["evaluation"]["epoch"], 9)
        self.assertEqual(attention["evaluation"]["threshold"], 0.3)
        for key, expected in {
            "dice": 0.4862,
            "precision": 0.430184,
            "recall": 0.561914,
            "specificity": 0.993664,
            "pixelAccuracy": 0.990020,
            "meanImageDice": 0.451219,
            "hausdorffDistance": 121.248615,
            "surfaceDistance": 31.404698,
        }.items():
            self.assertEqual(attention["evaluation"]["metrics"][key], expected)


if __name__ == "__main__":
    unittest.main()
