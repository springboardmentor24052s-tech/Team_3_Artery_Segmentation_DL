
import csv
import html
import io
import json
import math
from pathlib import Path
from typing import Literal

from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response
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


REPORT_DISCLAIMER = (
    "AI-assisted analysis for research support only. These experimental results "
    "are not clinically validated and are not a standalone clinical diagnosis."
)


def _report_date(value) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else "Unavailable"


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

    model_version = (
        db.get(ModelVersion, run.model_version_id)
        if run and run.model_version_id
        else None
    )
    run_data = analysis_run_payload(db, run) if run else None
    analysis_available = bool(run and run.status == "completed")
    segments = (
        (run_data or {}).get("segments", [])
        if analysis_available
        else []
    )
    findings = (
        (run_data or {}).get("stenosis_findings", [])
        if analysis_available
        else []
    )
    if not analysis_available:
        finding_status = "analysis_unavailable"
    elif findings:
        finding_status = "findings_recorded"
    else:
        finding_status = "no_findings_recorded"

    stenosis_locations = {
        "status": finding_status,
        "findings": [
            {
                "vessel": finding.get("artery_name") or "Unavailable",
                "location": finding.get("segment_location") or "Unavailable",
            }
            for finding in findings
        ],
    }
    narrowing_values = {
        "status": finding_status,
        "findings": [
            {
                "location": finding.get("segment_location") or "Unavailable",
                "percentage": (
                    float(finding["stenosis_percentage"])
                    if finding.get("stenosis_percentage") is not None
                    else "Unavailable"
                ),
            }
            for finding in findings
        ],
    }
    severity_values = {
        "status": finding_status,
        "findings": [
            {
                "location": finding.get("segment_location") or "Unavailable",
                "classification": finding.get("severity") or "Unavailable",
            }
            for finding in findings
        ],
    }

    vessel_names = []
    for item in [*segments, *findings]:
        name = item.get("artery_name")
        if name and name not in vessel_names:
            vessel_names.append(name)

    if not analysis_available:
        segmentation_results = "Unavailable"
    elif segments:
        segmentation_results = [
            {
                "segment": segment.get("label") or "Unavailable",
                "vessel": segment.get("artery_name") or "Unavailable",
            }
            for segment in segments
        ]
    else:
        segmentation_results = "No segmentation results recorded"
    if not analysis_available:
        detected_vessels = {"status": "analysis_unavailable", "vessels": []}
    else:
        detected_vessels = {
            "status": "vessels_recorded" if vessel_names else "not_recorded",
            "vessels": vessel_names,
        }

    confidence_values = []
    stenosis_confidence_values = []
    for segment in segments:
        confidence = _valid_confidence(segment.get("confidence"))
        confidence_values.append(
            {
                "source": segment.get("label") or "Segmentation",
                "confidence": (
                    confidence if confidence is not None else "Unavailable"
                ),
            }
        )
    for finding in findings:
        details = finding.get("measurement_details")
        probability = (
            _valid_confidence(details.get("mean_probability"))
            if isinstance(details, dict)
            else None
        )
        stenosis_confidence_values.append(
            {
                "source": finding.get("segment_location") or "Stenosis finding",
                "confidence": (
                    probability if probability is not None else "Unavailable"
                ),
            }
        )
    confidence_report = (
        {
            **({"segmentation": confidence_values} if confidence_values else {}),
            **(
                {"stenosis": stenosis_confidence_values}
                if stenosis_confidence_values
                else {}
            ),
        }
        if any(
            entry["confidence"] != "Unavailable"
            for entry in [*confidence_values, *stenosis_confidence_values]
        )
        else "Unavailable"
    )

    visualization_files = []
    if run:
        artifacts = db.scalars(
            select(Artifact).where(Artifact.analysis_run_id == run.id)
        ).all()
        for artifact in artifacts:
            path = _prediction_artifact_path(artifact.storage_path)
            if path is not None and artifact.mime_type == "image/png":
                visualization_files.append((artifact.artifact_type, path))

    visualization_values = [
        {
            "type": artifact_type,
            "label": artifact_type.replace("_", " ").title(),
            "url": (
                f"/analysis-runs/{run.id}/artifacts/{artifact_type}"
                if run
                else ""
            ),
        }
        for artifact_type, _ in visualization_files
    ]
    analysis_date = (
        (run.completed_at or run.started_at)
        if analysis_available and run
        else None
    )
    if model_version and model_version.version:
        model_version_value = model_version.version
    elif run and not run.model_version_id and case.model_version:
        model_version_value = case.model_version
    else:
        model_version_value = "Unavailable"

    data = {
        "report": {
            "Patient/Case ID": patient.patient_code if patient else case.id,
            "Imaging modality": case.modality or "Unavailable",
            "Analysis date": _report_date(analysis_date),
            "Segmentation results": segmentation_results,
            "Detected vessels": detected_vessels,
            "Stenosis locations": stenosis_locations,
            "Estimated narrowing percentage": narrowing_values,
            "Severity classification": severity_values,
            "Model confidence": confidence_report,
            "Visualization": visualization_values or "Unavailable",
            "Model version": model_version_value,
        },
        "disclaimer": REPORT_DISCLAIMER,
    }
    return data, visualization_files


def _csv_report_response(data: dict, report_id: str) -> Response:
    report_fields = data["report"]
    headers = [*report_fields, "Disclaimer"]
    values = [
        json.dumps(
            jsonable_encoder(value),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if isinstance(value, (dict, list))
        else value
        for value in report_fields.values()
    ]
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(headers)
    writer.writerow([*values, data["disclaimer"]])
    return Response(
        content="\ufeff" + output.getvalue(),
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
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"Artery segmentation and stenosis report {report_id}",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#164e63"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="FieldLabel",
            parent=styles["BodyText"],
            textColor=colors.HexColor("#164e63"),
            fontName="Helvetica-Bold",
        )
    )
    report = data["report"]
    story = [
        Paragraph(
            "Artery Segmentation and Stenosis Analysis Report",
            styles["ReportTitle"],
        ),
        Spacer(1, 6),
    ]

    def paragraph(value: object, style_name: str = "BodyText") -> Paragraph:
        return Paragraph(html.escape(str(value)), styles[style_name])

    def add_rows(
        rows: list[list[object]],
        widths: list[float],
        has_header: bool = True,
    ) -> None:
        table = Table(rows, colWidths=widths, repeatRows=1 if has_header else 0)
        table_styles = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]
        if has_header:
            table_styles.extend(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf4f8")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#164e63")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        else:
            table_styles.append(
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf4f8"))
            )
        table.setStyle(TableStyle(table_styles))
        story.append(table)
        story.append(Spacer(1, 9))

    segmentation = report["Segmentation results"]
    if isinstance(segmentation, list):
        segmentation_text = "<br/>".join(
            html.escape(f"{item['segment']} — {item['vessel']}")
            for item in segmentation
        )
        segmentation_cell = Paragraph(segmentation_text, styles["BodyText"])
    else:
        segmentation_cell = paragraph(segmentation)

    detected = report["Detected vessels"]
    if isinstance(detected, dict):
        detected_text = (
            "<br/>".join(html.escape(name) for name in detected["vessels"])
            if detected["vessels"]
            else "Unavailable"
            if detected["status"] in {"analysis_unavailable", "not_recorded"}
            else "No vessels recorded"
        )
        detected_cell = Paragraph(detected_text, styles["BodyText"])
    else:
        detected_cell = paragraph(detected)

    initial_fields = [
        ("Patient/Case ID", report["Patient/Case ID"]),
        ("Imaging modality", report["Imaging modality"]),
        ("Analysis date", report["Analysis date"]),
        ("Segmentation results", segmentation_cell),
        ("Detected vessels", detected_cell),
    ]
    add_rows(
        [
            [
                paragraph("Report field", "FieldLabel"),
                paragraph("Result", "FieldLabel"),
            ]
        ]
        + [
            [
                paragraph(label, "FieldLabel"),
                value if isinstance(value, Paragraph) else paragraph(value),
            ]
            for label, value in initial_fields
        ],
        [2.05 * inch, 5.15 * inch],
    )

    location_data = report["Stenosis locations"]
    narrowing_data = report["Estimated narrowing percentage"]
    severity_data = report["Severity classification"]
    if location_data["status"] == "analysis_unavailable":
        finding_rows = [["Unavailable", "Unavailable", "Unavailable"]]
    elif location_data["status"] == "no_findings_recorded":
        finding_rows = [
            ["No stenosis findings recorded", "Unavailable", "Unavailable"]
        ]
    else:
        finding_rows = []
        for location, narrowing, severity in zip(
            location_data["findings"],
            narrowing_data["findings"],
            severity_data["findings"],
        ):
            finding_rows.append(
                [
                    f"{location['vessel']} — {location['location']}",
                    (
                        f"{narrowing['percentage']}%"
                        if narrowing["percentage"] != "Unavailable"
                        else "Unavailable"
                    ),
                    severity["classification"],
                ]
            )
    add_rows(
        [
            [
                paragraph("Stenosis locations", "FieldLabel"),
                paragraph("Estimated narrowing percentage", "FieldLabel"),
                paragraph("Severity classification", "FieldLabel"),
            ],
            *[[paragraph(value) for value in row] for row in finding_rows],
        ],
        [3.0 * inch, 2.15 * inch, 2.05 * inch],
    )

    confidence = report["Model confidence"]
    if isinstance(confidence, dict):
        confidence_parts = []
        for source_type, entries in confidence.items():
            confidence_parts.extend(
                f"{source_type.title()} — {entry['source']}: "
                f"{entry['confidence']}"
                for entry in entries
            )
        confidence_text = "<br/>".join(
            html.escape(value) for value in confidence_parts
        ) or "Unavailable"
    else:
        confidence_text = html.escape(confidence)
    add_rows(
        [
            [
                paragraph("Model confidence", "FieldLabel"),
                Paragraph(confidence_text, styles["BodyText"]),
            ]
        ],
        [2.05 * inch, 5.15 * inch],
        has_header=False,
    )

    story.append(Paragraph("Visualization", styles["Heading2"]))
    available_images = 0
    for artifact_type, path in visualizations:
        try:
            visual = PDFImage(
                str(path),
                width=5.8 * inch,
                height=3.8 * inch,
                kind="bound",
            )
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
        story.append(paragraph("Unavailable"))
    story.append(Spacer(1, 3))
    add_rows(
        [[
            paragraph("Model version", "FieldLabel"),
            paragraph(report["Model version"]),
        ]],
        [2.05 * inch, 5.15 * inch],
        has_header=False,
    )
    story.append(
        Paragraph(html.escape(data["disclaimer"]), styles["Italic"])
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


def _json_report_response(data: dict, report_id: str) -> Response:
    return Response(
        content=json.dumps(jsonable_encoder(data), ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": (
                f'attachment; filename="artery-analysis-{report_id}.json"'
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
    return _json_report_response(export_data, report.id)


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
        return _json_report_response(data, report.id)
    if export_format == "csv":
        return _csv_report_response(data, report.id)
    return _pdf_report_response(data, visualizations, report.id)
