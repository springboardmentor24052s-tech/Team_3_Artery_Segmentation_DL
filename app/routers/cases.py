
import csv
import html
import io
import json
import math
from pathlib import Path
from typing import Literal

from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.permissions import (
    canonical_role,
    check_patient_access,
    get_accessible_case,
    get_accessible_cases_query,
    record_collection_access,
    require_roles,
)
from app.core.audit import add_audit_event
from app.database import get_db
from app.models import (
    AnalysisRun,
    Artifact,
    CaseAccessGrant,
    Image as ImageRecord,
    ImagingCase,
    ModelVersion,
    Patient,
    Report,
    Segment,
    StenosisFinding,
    User,
)
from app.routers.auth import get_current_user
from app.schemas import (
    CaseAccessGrantCreate,
    CaseCreate,
    CaseResponse,
    ResearchApprovalUpdate,
)

router = APIRouter(tags=["Case Management"])


@router.post(
    "/cases",
    response_model=CaseResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_case(
    data: CaseCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("clinician", "admin")),
):
    patient = db.get(Patient, data.patient_id)

    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found",
        )

    if patient.created_by != current_user.id and canonical_role(current_user.role) != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the patient owner or an administrator can create a case",
        )

    case = ImagingCase(
        patient_id=patient.id,
        created_by=current_user.id,
        modality=data.modality,
        scan_date=data.scan_date,
        anatomical_region=data.anatomical_region,
    )

    db.add(case)
    try:
        db.flush()
        db.refresh(case)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Could not create imaging case because a related record conflicts",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create imaging case",
        ) from exc

    return case


@router.get("/cases", response_model=list[CaseResponse])
def list_cases(
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_roles("clinician", "medical_researcher", "admin")
    ),
):
    cases = db.scalars(
        get_accessible_cases_query(current_user).order_by(
            ImagingCase.created_at.desc()
        )
    ).all()
    record_collection_access(
        db,
        current_user,
        entity_type="imaging_case",
        entity_ids=[case.id for case in cases],
    )
    return cases


@router.get(
    "/cases/{case_id}",
    response_model=CaseResponse,
)
def get_case(
    case_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return get_accessible_case(db, case_id, current_user)


@router.get(
    "/patients/{patient_id}/cases",
    response_model=list[CaseResponse],
)
def list_patient_cases(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = db.get(Patient, patient_id)

    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found",
        )

    check_patient_access(db, patient, current_user)

    cases = db.scalars(
        get_accessible_cases_query(current_user)
        .where(ImagingCase.patient_id == patient_id)
        .order_by(ImagingCase.created_at.desc())
    ).all()
    record_collection_access(
        db,
        current_user,
        entity_type="imaging_case",
        entity_ids=[case.id for case in cases],
    )
    return cases


@router.patch("/cases/{case_id}/research-approval")
def update_research_approval(
    case_id: str,
    data: ResearchApprovalUpdate,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    case = db.get(ImagingCase, case_id)
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Imaging case not found",
        )
    previous_value = case.research_approved
    case.research_approved = data.approved
    add_audit_event(
        db,
        user_id=current_admin.id,
        action="case_research_approval_changed",
        entity_type="imaging_case",
        entity_id=case.id,
        details={
            "previous_value": previous_value,
            "approved": data.approved,
        },
    )
    try:
        db.commit()
        db.refresh(case)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update case research approval",
        ) from exc
    return {
        "case_id": case.id,
        "research_approved": case.research_approved,
    }


@router.post(
    "/cases/{case_id}/access-grants",
    status_code=status.HTTP_201_CREATED,
)
def grant_case_access(
    case_id: str,
    data: CaseAccessGrantCreate,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    case = db.get(ImagingCase, case_id)
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Imaging case not found",
        )
    target_user = db.get(User, data.user_id)
    if target_user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    if (
        not target_user.is_active
        or target_user.account_status != "active"
        or canonical_role(target_user.role) != "clinician"
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Case access can only be granted to active clinician accounts",
        )

    grant = CaseAccessGrant(
        case_id=case.id,
        user_id=target_user.id,
        granted_by=current_admin.id,
    )
    db.add(grant)
    add_audit_event(
        db,
        user_id=current_admin.id,
        action="case_access_granted",
        entity_type="imaging_case",
        entity_id=case.id,
        details={"granted_to": target_user.id},
    )
    try:
        db.commit()
        db.refresh(grant)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This clinician already has access to the case",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not grant case access",
        ) from exc
    return {
        "id": grant.id,
        "case_id": grant.case_id,
        "user_id": grant.user_id,
        "granted_by": grant.granted_by,
        "created_at": grant.created_at,
    }


@router.get("/cases/{case_id}/access-grants")
def list_case_access_grants(
    case_id: str,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    if db.get(ImagingCase, case_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Imaging case not found",
        )
    grants = db.execute(
        select(CaseAccessGrant, User)
        .join(User, User.id == CaseAccessGrant.user_id)
        .where(CaseAccessGrant.case_id == case_id)
        .order_by(CaseAccessGrant.created_at.desc())
    ).all()
    add_audit_event(
        db,
        user_id=current_admin.id,
        action="case_access_grants_listed",
        entity_type="imaging_case",
        entity_id=case_id,
        details={"grant_count": len(grants)},
    )
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not record case access review",
        ) from exc
    return [
        {
            "id": grant.id,
            "case_id": grant.case_id,
            "user_id": target.id,
            "username": target.username,
            "full_name": target.full_name,
            "role": canonical_role(target.role),
            "granted_by": grant.granted_by,
            "created_at": grant.created_at,
        }
        for grant, target in grants
    ]


@router.delete("/cases/{case_id}/access-grants/{user_id}")
def revoke_case_access(
    case_id: str,
    user_id: str,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    grant = db.scalar(
        select(CaseAccessGrant).where(
            CaseAccessGrant.case_id == case_id,
            CaseAccessGrant.user_id == user_id,
        )
    )
    if grant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case access grant not found",
        )
    db.delete(grant)
    add_audit_event(
        db,
        user_id=current_admin.id,
        action="case_access_revoked",
        entity_type="imaging_case",
        entity_id=case_id,
        details={"revoked_from": user_id},
    )
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not revoke case access",
        ) from exc
    return {"case_id": case_id, "user_id": user_id, "revoked": True}


def analysis_run_payload(db: Session, run: AnalysisRun) -> dict:
    segments = db.scalars(
        select(Segment).where(Segment.analysis_run_id == run.id)
    ).all()
    findings = db.scalars(
        select(StenosisFinding).where(StenosisFinding.analysis_run_id == run.id)
    ).all()
    artifacts = db.scalars(
        select(Artifact).where(Artifact.analysis_run_id == run.id)
    ).all()
    reports = db.scalars(
        select(Report).where(Report.analysis_run_id == run.id)
    ).all()

    return {
        "id": run.id,
        "case_id": run.case_id,
        "image_id": run.image_id,
        "model_version_id": run.model_version_id,
        "started_by": run.started_by,
        "status": run.status,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "error_message": run.error_message,
        "segments": [
            {
                "id": item.id,
                "label": item.label,
                "artery_name": item.artery_name,
                "mask_path": item.mask_path,
                "confidence": item.confidence,
                "created_at": item.created_at,
            }
            for item in segments
        ],
        "stenosis_findings": [
            {
                "id": item.id,
                "artery_name": item.artery_name,
                "segment_location": item.segment_location,
                "stenosis_percentage": item.stenosis_percentage,
                "severity": item.severity,
                "measurement_details": item.measurement_details,
                "created_at": item.created_at,
            }
            for item in findings
        ],
        "artifacts": [
            {
                "id": item.id,
                "image_id": item.image_id,
                "artifact_type": item.artifact_type,
                "storage_path": item.storage_path,
                "mime_type": item.mime_type,
                "created_at": item.created_at,
            }
            for item in artifacts
        ],
        "reports": [
            {
                "id": item.id,
                "report_path": item.report_path,
                "summary": item.summary,
                "generated_at": item.generated_at,
            }
            for item in reports
        ],
    }


def _prediction_artifact_path(storage_path: str) -> Path | None:
    base_dir = Path(__file__).resolve().parents[2]
    predictions_dir = (base_dir / "processed" / "predictions").resolve()
    path = (base_dir / storage_path).resolve()
    if predictions_dir not in path.parents or not path.is_file():
        return None
    return path


def _valid_confidence(value) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return confidence if math.isfinite(confidence) and 0 <= confidence <= 1 else None


def _build_report_export_data(
    db: Session,
    report: Report,
    current_user: User,
) -> tuple[dict, list[tuple[str, Path]]]:
    case = get_accessible_case(db, report.case_id, current_user)
    patient = db.get(Patient, case.patient_id)
    run = db.get(AnalysisRun, report.analysis_run_id) if report.analysis_run_id else None
    if run is not None and run.case_id != case.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report analysis not found",
        )

    image = db.get(ImageRecord, run.image_id) if run and run.image_id else None
    model_version = (
        db.get(ModelVersion, run.model_version_id)
        if run and run.model_version_id
        else None
    )
    run_data = analysis_run_payload(db, run) if run else None
    if run_data:
        for segment in run_data["segments"]:
            segment.pop("mask_path", None)
            confidence = _valid_confidence(segment.get("confidence"))
            if confidence is None:
                segment.pop("confidence", None)
            else:
                segment["confidence"] = confidence
        for finding in run_data["stenosis_findings"]:
            details = finding.get("measurement_details")
            if isinstance(details, dict) and "mean_probability" in details:
                probability = _valid_confidence(details["mean_probability"])
                if probability is None:
                    details.pop("mean_probability", None)
                else:
                    details["mean_probability"] = probability
        for artifact in run_data["artifacts"]:
            artifact.pop("storage_path", None)

    vessel_analysis = None
    visualization_files = []
    if run:
        artifacts = db.scalars(
            select(Artifact).where(Artifact.analysis_run_id == run.id)
        ).all()
        for artifact in artifacts:
            path = _prediction_artifact_path(artifact.storage_path)
            if path is None:
                continue
            if artifact.artifact_type == "vessel_analysis":
                try:
                    loaded_vessel_analysis = json.loads(
                        path.read_text(encoding="utf-8")
                    )
                    vessel_analysis = (
                        loaded_vessel_analysis
                        if isinstance(loaded_vessel_analysis, dict)
                        else None
                    )
                except (OSError, json.JSONDecodeError):
                    vessel_analysis = None
            elif artifact.mime_type == "image/png":
                visualization_files.append((artifact.artifact_type, path))

    data = {
        "report": {
            "id": report.id,
            "summary": report.summary,
            "generated_at": report.generated_at,
        },
        "patient": (
            {
                "id": patient.id,
                "patient_code": patient.patient_code,
                "age": patient.age,
                "gender": patient.gender,
            }
            if patient
            else None
        ),
        "case": {
            "id": case.id,
            "patient_id": case.patient_id,
            "modality": case.modality,
            "scan_date": case.scan_date,
            "anatomical_region": case.anatomical_region,
            "analysis_status": case.analysis_status,
            "model_version": case.model_version,
        },
        "image": (
            {
                "id": image.id,
                "original_filename": image.original_filename,
                "file_format": image.file_format,
                "file_size_bytes": image.file_size_bytes,
                "width": image.width,
                "height": image.height,
                "uploaded_at": image.uploaded_at,
            }
            if image
            else None
        ),
        "analysis": {
            "run": run_data,
            "model": (
                {
                    "name": model_version.model_name,
                    "version": model_version.version,
                    "architecture": model_version.architecture,
                    "framework": model_version.framework,
                }
                if model_version
                else (
                    {"name": case.model_version, "version": None}
                    if case.model_version
                    else None
                )
            ),
            "vessel_analysis": vessel_analysis,
            "confidence_scores": (
                [
                    score
                    for segment in run_data["segments"]
                    if (score := _valid_confidence(segment.get("confidence")))
                    is not None
                ]
                if run_data
                else []
            ),
        },
        "disclaimer": (
            "Research-support output only. These experimental results are not "
            "clinically validated and are not a standalone clinical diagnosis."
        ),
    }
    return data, visualization_files


def _csv_report_response(data: dict, report_id: str) -> Response:
    run = (data.get("analysis") or {}).get("run") or {}
    findings = run.get("stenosis_findings") or []
    model = (data.get("analysis") or {}).get("model") or {}
    confidence_scores = (data.get("analysis") or {}).get("confidence_scores") or []
    confidence = confidence_scores[0] if confidence_scores else ""
    vessel = (data.get("analysis") or {}).get("vessel_analysis")
    headers = [
        "patient_id",
        "patient_code",
        "case_id",
        "image_id",
        "analysis_date",
        "detected_region",
        "estimated_narrowing_percentage",
        "severity",
        "vessel_measurements",
        "model_name",
        "model_version",
        "model_confidence",
    ]
    patient = data.get("patient") or {}
    image = data.get("image") or {}
    analysis_date = (
        run.get("completed_at")
        or run.get("started_at")
        or data.get("report", {}).get("generated_at")
        or ""
    )
    if hasattr(analysis_date, "isoformat"):
        analysis_date = analysis_date.isoformat()

    rows = []
    for finding in findings or [{}]:
        finding_measurements = finding.get("measurement_details") or {}
        available_measurements = {
            "vessel_analysis": vessel,
            "finding_measurements": finding_measurements,
        }
        rows.append(
            [
                patient.get("id", ""),
                patient.get("patient_code", ""),
                (data.get("case") or {}).get("id", ""),
                image.get("id", ""),
                analysis_date,
                finding.get("segment_location") or "",
                finding.get("stenosis_percentage")
                if finding.get("stenosis_percentage") is not None
                else "",
                finding.get("severity") or "",
                (
                    json.dumps(available_measurements, ensure_ascii=True)
                    if vessel is not None or finding_measurements
                    else ""
                ),
                model.get("name") or "",
                model.get("version") or "",
                confidence,
            ]
        )

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(headers)
    writer.writerows(rows)
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="artery-analysis-{report_id}.csv"'
            )
        },
    )


def _pdf_report_response(
    data: dict,
    visualizations: list[tuple[str, Path]],
    report_id: str,
) -> Response:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image as PDFImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"Artery analysis report {report_id}",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#075985"),
        )
    )
    story = [
        Paragraph("Artery Analysis Report", styles["ReportTitle"]),
        Spacer(1, 8),
        Paragraph(html.escape(data["disclaimer"]), styles["Italic"]),
        Spacer(1, 12),
    ]

    def add_section(title: str, values: list[tuple[str, object]]) -> None:
        story.append(Paragraph(html.escape(title), styles["Heading2"]))
        table_data = [
            [
                Paragraph(f"<b>{html.escape(label)}</b>", styles["BodyText"]),
                Paragraph(
                    html.escape(str(value if value is not None else "Unavailable")),
                    styles["BodyText"],
                ),
            ]
            for label, value in values
        ]
        if table_data:
            table = Table(table_data, colWidths=[1.6 * inch, 5.3 * inch])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf4f8")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.extend([table, Spacer(1, 8)])

    patient = data.get("patient") or {}
    case = data.get("case") or {}
    image = data.get("image") or {}
    analysis = data.get("analysis") or {}
    model = analysis.get("model") or {}
    run = analysis.get("run") or {}
    add_section(
        "Patient",
        [
            ("Patient ID", patient.get("id")),
            ("Patient code", patient.get("patient_code")),
            ("Age", patient.get("age")),
            ("Gender", patient.get("gender")),
        ],
    )
    add_section(
        "Imaging case",
        [
            ("Case ID", case.get("id")),
            ("Modality", case.get("modality")),
            ("Scan date", case.get("scan_date")),
            ("Anatomical region", case.get("anatomical_region")),
        ],
    )
    image_analysis_rows = [
        ("Image ID", image.get("id")),
        ("Image filename", image.get("original_filename")),
        (
            "Analysis date",
            run.get("completed_at")
            or run.get("started_at")
            or data.get("report", {}).get("generated_at"),
        ),
        ("Report generated", data.get("report", {}).get("generated_at")),
        ("Analysis status", run.get("status")),
        ("Model", model.get("name")),
        ("Model version", model.get("version")),
    ]
    if analysis.get("confidence_scores"):
        image_analysis_rows.append(
            (
                "Model confidence (saved segment scores)",
                ", ".join(str(score) for score in analysis["confidence_scores"]),
            )
        )
    add_section("Image and analysis", image_analysis_rows)

    story.append(Paragraph("Segmentation results", styles["Heading2"]))
    segments = run.get("segments") or []
    if segments:
        for segment in segments:
            confidence = _valid_confidence(segment.get("confidence"))
            story.append(
                Paragraph(
                    html.escape(
                        f"{segment.get('label') or 'Saved segment'}"
                        f" — confidence: {confidence if confidence is not None else 'Unavailable'}"
                    ),
                    styles["BodyText"],
                )
            )
    else:
        story.append(Paragraph("No segmentation results are saved.", styles["BodyText"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Vessel analysis", styles["Heading2"]))
    vessel = analysis.get("vessel_analysis")
    if vessel:
        add_section(
            "Vessel measurements",
            [
                ("Status", vessel.get("status")),
                ("Centerline pixels", vessel.get("centerline_pixels")),
                ("Minimum width (pixels)", vessel.get("minimum_width_px")),
                ("Median width (pixels)", vessel.get("median_width_px")),
                ("Maximum width (pixels)", vessel.get("maximum_width_px")),
                ("Measurement unit", vessel.get("measurement_unit")),
            ],
        )
    else:
        story.append(Paragraph("Vessel measurements are unavailable.", styles["BodyText"]))
        story.append(Spacer(1, 8))

    story.append(Paragraph("Stenosis findings", styles["Heading2"]))
    findings = run.get("stenosis_findings") or []
    if findings:
        finding_rows = [["Region", "Narrowing (%)", "Severity", "Measurements"]]
        for index, finding in enumerate(findings, start=1):
            details = finding.get("measurement_details") or {}
            if not isinstance(details, dict):
                details = {}
            measurements = "; ".join(
                f"{label}: {details[key]} px"
                for label, key in (
                    ("Minimum diameter", "minimum_diameter_pixels"),
                    ("Reference diameter", "reference_diameter_pixels"),
                )
                if details.get(key) is not None
            ) or "Unavailable"
            finding_rows.append(
                [
                    finding.get("segment_location") or f"Region {index}",
                    str(finding.get("stenosis_percentage"))
                    if finding.get("stenosis_percentage") is not None
                    else "Unavailable",
                    finding.get("severity") or "Unavailable",
                    measurements,
                ]
            )
        finding_table = Table(
            [
                [
                    Paragraph(html.escape(str(cell)), styles["BodyText"])
                    for cell in row
                ]
                for row in finding_rows
            ],
            colWidths=[1.25 * inch, 1.15 * inch, 1.05 * inch, 3.45 * inch],
            repeatRows=1,
        )
        finding_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf4f8")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([finding_table, Spacer(1, 10)])
    else:
        story.append(Paragraph("No stenosis findings are saved.", styles["BodyText"]))
        story.append(Spacer(1, 8))

    available_images = 0
    for artifact_type, path in visualizations:
        try:
            visual = PDFImage(str(path), width=5.8 * inch, height=3.8 * inch)
            visual._restrictSize(5.8 * inch, 3.8 * inch)
        except (OSError, ValueError):
            continue
        story.extend(
            [
                Paragraph(
                    html.escape(artifact_type.replace("_", " ").title()),
                    styles["Heading2"],
                ),
                visual,
                Spacer(1, 8),
            ]
        )
        available_images += 1
    if not available_images:
        story.append(Paragraph("No saved visualization files are available.", styles["BodyText"]))

    summary = data.get("report", {}).get("summary")
    if summary:
        story.extend(
            [
                Spacer(1, 6),
                Paragraph("Saved report summary", styles["Heading2"]),
                Paragraph(html.escape(str(summary)), styles["BodyText"]),
            ]
        )
    document.build(story)
    return Response(
        content=output.getvalue(),
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="artery-analysis-{report_id}.pdf"'
            )
        },
    )


@router.get(
    "/cases/{case_id}/analysis-runs",
)
def list_case_analysis_runs(
    case_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    get_accessible_case(db, case_id, current_user)
    runs = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.case_id == case_id)
        .order_by(AnalysisRun.started_at.desc())
    ).all()
    return [analysis_run_payload(db, run) for run in runs]


@router.get(
    "/analysis-runs/{analysis_run_id}",
)
def get_analysis_run(
    analysis_run_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    run = db.get(AnalysisRun, analysis_run_id)

    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis run not found",
        )

    get_accessible_case(db, run.case_id, current_user)
    return analysis_run_payload(db, run)


@router.get("/analysis-runs/{analysis_run_id}/artifacts/{artifact_type}")
def get_analysis_artifact(
    analysis_run_id: str,
    artifact_type: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    run = db.get(AnalysisRun, analysis_run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis run not found",
        )

    get_accessible_case(db, run.case_id, current_user)
    artifact = db.scalar(
        select(Artifact).where(
            Artifact.analysis_run_id == run.id,
            Artifact.artifact_type == artifact_type,
        )
    )
    if artifact is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis artifact not found",
        )

    base_dir = Path(__file__).resolve().parents[2]
    predictions_dir = (base_dir / "processed" / "predictions").resolve()
    path = (base_dir / artifact.storage_path).resolve()
    if predictions_dir not in path.parents or not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis artifact file not found",
        )

    return FileResponse(
        path,
        media_type=artifact.mime_type or "application/octet-stream",
        filename=path.name,
    )


@router.get("/reports/{report_id}/download")
def download_report(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found",
        )

    get_accessible_case(db, report.case_id, current_user)
    export_data, _ = _build_report_export_data(db, report, current_user)
    payload = {
        "report_id": report.id,
        "case_id": report.case_id,
        "analysis_run": export_data["analysis"]["run"],
        "summary": report.summary,
        "generated_at": report.generated_at,
        "disclaimer": export_data["disclaimer"],
        "patient": export_data["patient"],
        "case": export_data["case"],
        "image": export_data["image"],
        "model": export_data["analysis"]["model"],
        "vessel_analysis": export_data["analysis"]["vessel_analysis"],
    }
    return JSONResponse(
        content=jsonable_encoder(payload),
        headers={
            "Content-Disposition": (
                f'attachment; filename="artery-analysis-{report.id}.json"'
            )
        },
    )


@router.get("/reports/{report_id}/export/{export_format}")
def export_report(
    report_id: str,
    export_format: Literal["pdf", "csv", "json"],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found",
        )

    data, visualizations = _build_report_export_data(db, report, current_user)
    if export_format == "json":
        return JSONResponse(
            content=jsonable_encoder(data),
            headers={
                "Content-Disposition": (
                    f'attachment; filename="artery-analysis-{report.id}.json"'
                )
            },
        )
    if export_format == "csv":
        return _csv_report_response(data, report.id)
    return _pdf_report_response(data, visualizations, report.id)
