from fastapi import Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.audit import add_audit_event
from app.models import CaseAccessGrant, Image, ImagingCase, Patient, User


ROLE_ALIASES = {
    "radiologist_clinician": "clinician",
    "data_scientist_ml_engineer": "data_scientist",
    "administrator": "admin",
}


def canonical_role(role: str | None) -> str | None:
    if role is None:
        return None
    return ROLE_ALIASES.get(role, role)


def _record_sensitive_access(
    db: Session,
    user: User,
    *,
    entity_type: str,
    entity_id: str,
    action: str,
    details: dict | None = None,
) -> None:
    add_audit_event(
        db,
        user_id=user.id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        details={"role": canonical_role(user.role), **(details or {})},
    )
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not record access audit event",
        ) from exc


def check_patient_access(
    db: Session,
    patient: Patient,
    user: User,
) -> None:
    role = canonical_role(user.role)
    if role == "admin":
        _record_sensitive_access(
            db,
            user,
            entity_type="patient",
            entity_id=patient.id,
            action="patient_record_access",
            details={"access_basis": "administrator"},
        )
        return

    if role in {"clinician", "medical_researcher"}:
        if patient.created_by == user.id:
            _record_sensitive_access(
                db,
                user,
                entity_type="patient",
                entity_id=patient.id,
                action="patient_record_access",
                details={"access_basis": "owner"},
            )
            return
        if role == "clinician":
            grant = db.scalar(
                select(CaseAccessGrant.id)
                .join(ImagingCase, ImagingCase.id == CaseAccessGrant.case_id)
                .where(
                    ImagingCase.patient_id == patient.id,
                    CaseAccessGrant.user_id == user.id,
                )
            )
            if grant is not None:
                _record_sensitive_access(
                    db,
                    user,
                    entity_type="patient",
                    entity_id=patient.id,
                    action="patient_record_access",
                    details={"access_basis": "case_assignment"},
                )
                return

    if role == "medical_researcher":
        approved_case = db.scalar(
            select(ImagingCase.id).where(
                ImagingCase.patient_id == patient.id,
                ImagingCase.research_approved.is_(True),
            )
        )
        if approved_case is not None:
            _record_sensitive_access(
                db,
                user,
                entity_type="patient",
                entity_id=patient.id,
                action="patient_record_access",
                details={"access_basis": "research_approval"},
            )
            return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You cannot access this patient record",
    )


def check_case_access(
    db: Session,
    case: ImagingCase,
    user: User,
) -> None:
    role = canonical_role(user.role)
    if role == "admin":
        return

    if role in {"clinician", "medical_researcher"}:
        if case.created_by == user.id:
            return
        if role == "clinician":
            grant = db.scalar(
                select(CaseAccessGrant.id).where(
                    CaseAccessGrant.case_id == case.id,
                    CaseAccessGrant.user_id == user.id,
                )
            )
            if grant is not None:
                return

    if role == "medical_researcher" and case.research_approved:
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You cannot access this imaging case",
    )


def get_accessible_case(
    db: Session,
    case_id: str,
    user: User,
) -> ImagingCase:
    case = db.get(ImagingCase, case_id)

    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Imaging case not found",
        )

    check_case_access(db, case, user)
    role = canonical_role(user.role)
    access_basis = (
        "administrator"
        if role == "admin"
        else "owner"
        if case.created_by == user.id
        else "research_approval"
        if role == "medical_researcher"
        else "case_assignment"
    )
    _record_sensitive_access(
        db,
        user,
        entity_type="imaging_case",
        entity_id=case.id,
        action="imaging_case_access",
        details={"access_basis": access_basis},
    )
    return case


def get_accessible_image(
    db: Session,
    image_id: str,
    user: User,
) -> Image:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found",
        )

    get_accessible_case(db, image.case_id, user)
    return image


def require_roles(*allowed_roles: str):
    allowed = {canonical_role(role) for role in allowed_roles}

    from app.routers.auth import get_current_user

    def role_checker(
        user: User = Depends(get_current_user),
    ) -> User:
        if canonical_role(user.role) not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource",
            )
        return user

    return role_checker


def get_accessible_cases_query(user: User):
    query = select(ImagingCase)
    role = canonical_role(user.role)
    if role == "admin":
        return query
    if role == "clinician":
        grant_exists = (
            select(CaseAccessGrant.id)
            .where(
                CaseAccessGrant.case_id == ImagingCase.id,
                CaseAccessGrant.user_id == user.id,
            )
            .exists()
        )
        return query.where(
            (ImagingCase.created_by == user.id) | grant_exists
        )
    if role == "medical_researcher":
        return query.where(
            (ImagingCase.created_by == user.id)
            | ImagingCase.research_approved.is_(True)
        )
    return query.where(ImagingCase.id == "")


def get_accessible_patients_query(user: User):
    query = select(Patient)
    role = canonical_role(user.role)
    if role == "admin":
        return query
    if role == "clinician":
        grant_exists = (
            select(CaseAccessGrant.id)
            .join(ImagingCase, ImagingCase.id == CaseAccessGrant.case_id)
            .where(
                ImagingCase.patient_id == Patient.id,
                CaseAccessGrant.user_id == user.id,
            )
            .exists()
        )
        return query.where((Patient.created_by == user.id) | grant_exists)
    if role == "medical_researcher":
        approved_exists = (
            select(ImagingCase.id)
            .where(
                ImagingCase.patient_id == Patient.id,
                ImagingCase.research_approved.is_(True),
            )
            .exists()
        )
        return query.where((Patient.created_by == user.id) | approved_exists)
    return query.where(Patient.id == "")


def record_collection_access(
    db: Session,
    user: User,
    *,
    entity_type: str,
    entity_ids: list[str],
) -> None:
    if not entity_ids:
        return
    _record_sensitive_access(
        db,
        user,
        entity_type=entity_type,
        entity_id="collection",
        action=f"{entity_type}_list_access",
        details={
            "record_count": len(entity_ids),
            "record_ids": entity_ids[:100],
            "record_ids_truncated": len(entity_ids) > 100,
        },
    )
