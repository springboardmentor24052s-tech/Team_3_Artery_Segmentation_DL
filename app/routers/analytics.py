from pathlib import Path
from statistics import mean

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.baseline_segmentation import (
    CHECKPOINT_PATH as BASELINE_CHECKPOINT_PATH,
    EXPECTED_EPOCH,
    EXPECTED_VALIDATION_DICE,
)
from app.core.permissions import require_roles
from app.database import get_db
from app.models import AnalysisRun, Artifact, ModelVersion, StenosisFinding, User
from app.stenosis_inference import (
    CHECKPOINT_PATH as STENOSIS_CHECKPOINT_PATH,
    THRESHOLD as STENOSIS_THRESHOLD,
)


router = APIRouter(tags=["model analytics"])
BASE_DIR = Path(__file__).resolve().parents[2]
ATTENTION_CHECKPOINT_PATH = (
    BASE_DIR
    / "app"
    / "checkpoints"
    / "segmentation"
    / "attention_unet_round2_best.pth"
)

BASELINE_VALIDATION_METRICS = {
    "iou": None,
    "precision": 0.462052,
    "recall": 0.592214,
    "specificity": 0.994131,
    "pixelAccuracy": 0.990739,
    "meanImageDice": 0.488088,
    "hausdorffDistance": 111.864632,
    "surfaceDistance": 31.938071,
}
ATTENTION_VALIDATION_METRICS = {
    "dice": 0.4862,
    "iou": None,
    "precision": 0.430184,
    "recall": 0.561914,
    "specificity": 0.993664,
    "pixelAccuracy": 0.990020,
    "meanImageDice": 0.451219,
    "hausdorffDistance": 121.248615,
    "surfaceDistance": 31.404698,
}


def _stenosis_analytics(db: Session) -> dict:
    stenosis_run_ids = select(Artifact.analysis_run_id).where(
        Artifact.artifact_type == "stenosis_mask"
    ).distinct()
    run_ids = db.scalars(stenosis_run_ids).all()

    findings = []
    if run_ids:
        findings = db.execute(
            select(
                StenosisFinding.severity,
                StenosisFinding.stenosis_percentage,
            ).where(StenosisFinding.analysis_run_id.in_(run_ids))
        ).all()

    severity_distribution = {
        "Mild": 0,
        "Moderate": 0,
        "Severe": 0,
        "Unavailable": 0,
        "Other": 0,
    }
    narrowing_values = []
    successful_measurements = 0
    narrowing_distribution = [
        {"range": f"{lower}-{lower + 20}%", "count": 0}
        for lower in range(0, 100, 20)
    ]
    narrowing_distribution.append(
        {"range": "Outside 0-100%", "count": 0}
    )

    for severity, percentage in findings:
        normalized_severity = severity if severity in severity_distribution else "Other"
        severity_distribution[normalized_severity] += 1
        if percentage is not None and severity != "Unavailable":
            narrowing = float(percentage)
            narrowing_values.append(narrowing)
            bucket = (
                int(narrowing // 20)
                if 0 <= narrowing <= 100
                else len(narrowing_distribution) - 1
            )
            narrowing_distribution[bucket]["count"] += 1
            successful_measurements += 1

    unavailable_measurements = len(findings) - successful_measurements

    return {
        "successfulPredictions": len(run_ids),
        "failedPredictions": None,
        "failureDataAvailable": False,
        "failureDataNote": (
            "Failed runs are not marked with a pipeline type, so stenosis "
            "failures cannot be separated from other failed analyses."
        ),
        "totalAnalyzedImages": len(
            {
                image_id
                for image_id in db.scalars(
                    select(AnalysisRun.image_id).where(
                        AnalysisRun.id.in_(run_ids),
                        AnalysisRun.image_id.is_not(None),
                    )
                ).all()
            }
        ) if run_ids else 0,
        "successfulMeasurements": successful_measurements,
        "unavailableMeasurements": unavailable_measurements,
        "severityDistribution": severity_distribution,
        "narrowingPercentage": {
            "count": len(narrowing_values),
            "minimum": min(narrowing_values) if narrowing_values else None,
            "mean": mean(narrowing_values) if narrowing_values else None,
            "maximum": max(narrowing_values) if narrowing_values else None,
            "distribution": narrowing_distribution,
        },
        "inferenceTimeAvailable": False,
        "executionDeviceAvailable": False,
    }


@router.get("/model-analytics")
def get_model_analytics(
    db: Session = Depends(get_db),
    _: User = Depends(require_roles("data_scientist")),
):
    baseline_available = BASELINE_CHECKPOINT_PATH.is_file()
    attention_available = ATTENTION_CHECKPOINT_PATH.is_file()
    stenosis_available = STENOSIS_CHECKPOINT_PATH.is_file()

    versions = db.scalars(
        select(ModelVersion).order_by(ModelVersion.created_at.desc())
    ).all()

    return {
        "models": [
            {
                "name": "Baseline U-Net artery segmentation",
                "architecture": "Baseline U-Net",
                "task": "Artery segmentation",
                "checkpoint": BASELINE_CHECKPOINT_PATH.relative_to(
                    BASE_DIR
                ).as_posix(),
                "checkpointPresent": baseline_available,
                "loadingStatus": "Not probed by analytics",
                "version": "round2-best",
                "evaluation": {
                    "dataset": None,
                    "split": "Validation",
                    "threshold": 0.4,
                    "epoch": EXPECTED_EPOCH,
                    "metrics": {
                        "dice": EXPECTED_VALIDATION_DICE,
                        **BASELINE_VALIDATION_METRICS,
                    },
                    "source": "Verified validation metrics",
                },
                "trainingHistoryAvailable": False,
            },
            {
                "name": "FrozenFineTuned MultiScaleResidualUNet",
                "architecture": "MultiScaleResidualUNet",
                "task": "Stenosis detection and localization",
                "checkpoint": STENOSIS_CHECKPOINT_PATH.relative_to(
                    BASE_DIR
                ).as_posix(),
                "checkpointPresent": stenosis_available,
                "loadingStatus": "Not probed by analytics",
                "version": "frozen-finetuned-best",
                "evaluation": {
                    "dataset": None,
                    "split": None,
                    "threshold": STENOSIS_THRESHOLD,
                    "epoch": None,
                    "metrics": None,
                    "source": None,
                },
                "trainingHistoryAvailable": False,
            },
            {
                "name": "Attention U-Net",
                "architecture": "Attention U-Net",
                "task": "Artery segmentation",
                "checkpoint": ATTENTION_CHECKPOINT_PATH.relative_to(
                    BASE_DIR
                ).as_posix(),
                "checkpointPresent": attention_available,
                "loadingStatus": "Not deployed",
                "version": "round2-best",
                "evaluation": {
                    "dataset": None,
                    "split": "Validation",
                    "threshold": 0.3,
                    "epoch": 9,
                    "metrics": ATTENTION_VALIDATION_METRICS,
                    "source": "Verified validation metrics",
                },
                "trainingHistoryAvailable": False,
            },
        ],
        "comparison": {
            "available": True,
            "dataset": None,
            "split": "Validation",
            "threshold": None,
            "note": (
                "Validation metrics are shown at each checkpoint's reported "
                "prediction threshold."
            ),
        },
        "trainingHistoryAvailable": False,
        "modelVersions": [
            {
                "name": version.model_name,
                "version": version.version,
                "architecture": version.architecture,
                "framework": version.framework,
                "createdAt": version.created_at,
                "metrics": {
                    key: value
                    for key, value in (version.metrics or {}).items()
                    if key in {
                        "validation_dice",
                        "best_epoch",
                        "state_dict_entries",
                    }
                },
            }
            for version in versions
        ],
        "stenosis": _stenosis_analytics(db),
    }
