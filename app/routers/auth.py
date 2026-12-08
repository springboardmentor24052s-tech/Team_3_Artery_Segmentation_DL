
import jwt
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.core.audit import add_audit_event
from app.database import get_db
from app.models import User
from app.core.permissions import canonical_role, require_roles
from app.schemas import (
    TokenResponse,
    UserApproval,
    UserLogin,
    UserRegister,
    UserRejection,
    UserRoleUpdate,
    UserStatusUpdate,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)


def public_user(user: User) -> dict:
    account_status = user.account_status or "active"
    if not user.is_active and account_status == "active":
        account_status = "inactive"
    return {
        "id": user.id,
        "email": user.email,
        "username": user.username,
        "full_name": user.full_name,
        "role": canonical_role(user.role),
        "requested_role": canonical_role(user.requested_role),
        "account_status": account_status,
        "is_active": user.is_active,
        "created_at": user.created_at,
    }


def _commit_audit_event(db, **event_details) -> None:
    add_audit_event(db, **event_details)
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not record authentication audit event",
        ) from exc


def _login_status_error(account_status: str) -> str:
    return {
        "pending": "Registration is pending administrator approval",
        "rejected": "Registration was rejected",
        "suspended": "Account is suspended",
        "inactive": "Account is inactive",
    }.get(account_status, "Account is inactive")


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(
    data: UserRegister,
    db: Session = Depends(get_db),
):
    email = str(data.email).lower()
    username = data.username.lower()

    try:
        existing_email = db.scalar(
            select(User).where(func.lower(User.email) == email)
        )
        existing_username = db.scalar(
            select(User).where(User.username == username)
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not register user",
        ) from exc

    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered",
        )
    if existing_username:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username is already taken",
        )

    user = User(
        email=email,
        username=username,
        password_hash=hash_password(data.password),
        full_name=data.full_name,
        requested_role=data.requested_role.value,
        role="medical_researcher",
        account_status="pending",
        is_active=False,
    )

    db.add(user)

    try:
        db.flush()
        db.refresh(user)
        add_audit_event(
            db,
            user_id=user.id,
            action="registration_requested",
            entity_type="user",
            entity_id=user.id,
            details={"requested_role": data.requested_role.value},
        )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email or username is already registered",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not register user",
        ) from exc

    return {
        **public_user(user),
        "message": "Registration submitted. An administrator must approve your account before sign-in.",
    }


@router.post("/login", response_model=TokenResponse)
def login(
    data: UserLogin,
    db: Session = Depends(get_db),
):
    email = str(data.email).lower()

    try:
        user = db.scalar(
            select(User).where(func.lower(User.email) == email)
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not authenticate user",
        ) from exc

    if not user or not verify_password(data.password, user.password_hash):
        _commit_audit_event(
            db,
            user_id=user.id if user else None,
            action="login_failed",
            entity_type="user",
            entity_id=user.id if user else None,
            details={"reason": "invalid_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    account_status = user.account_status or "active"
    if not user.is_active and account_status == "active":
        account_status = "inactive"
    if not user.is_active or account_status != "active":
        _commit_audit_event(
            db,
            user_id=user.id,
            action="login_failed",
            entity_type="user",
            entity_id=user.id,
            details={"reason": account_status},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=_login_status_error(account_status),
            headers={"X-Account-Status": account_status},
        )

    role = canonical_role(user.role) or "medical_researcher"
    _commit_audit_event(
        db,
        user_id=user.id,
        action="login_succeeded",
        entity_type="user",
        entity_id=user.id,
        details={"role": role},
    )
    token = create_access_token(
        user_id=user.id,
        role=role,
    )

    return TokenResponse(access_token=token)



def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload.get("sub") if isinstance(payload, dict) else None

        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token",
            )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None

    user = db.get(User, user_id)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    account_status = user.account_status or "active"
    if not user.is_active and account_status == "active":
        account_status = "inactive"
    if not user.is_active or account_status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=_login_status_error(account_status),
            headers={"X-Account-Status": account_status},
        )

    return user
     


@router.get("/me")
def get_profile(user: User = Depends(get_current_user)):
    return public_user(user)


def _get_admin_user(db, user_id: str) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    return user


def _save_admin_user_change(db, actor: User, target: User, action: str, details: dict):
    add_audit_event(
        db,
        user_id=actor.id,
        action=action,
        entity_type="user",
        entity_id=target.id,
        details=details,
    )
    try:
        db.commit()
        db.refresh(target)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update user account",
        ) from exc
    return public_user(target)


def _active_admin_count(db) -> int:
    return db.scalar(
        select(func.count(User.id)).where(
            User.role.in_(("admin", "administrator")),
            User.is_active.is_(True),
            User.account_status == "active",
        )
    ) or 0


def _protect_last_admin(db, target: User, next_role: str, next_status: str) -> None:
    removing_admin_access = (
        canonical_role(target.role) == "admin"
        and (next_role != "admin" or next_status != "active")
    )
    if removing_admin_access and _active_admin_count(db) <= 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The last active administrator cannot be demoted or deactivated",
        )


@router.get("/admin/users")
def list_users(
    account_status: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    query = select(User).order_by(User.created_at.desc()).limit(limit)
    if account_status:
        query = query.where(User.account_status == account_status)
    _commit_audit_event(
        db,
        user_id=current_admin.id,
        action="admin_list_users",
        entity_type="user",
        details={"account_status_filter": account_status},
    )
    try:
        return [public_user(user) for user in db.scalars(query).all()]
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not list user accounts",
        ) from exc


@router.post("/admin/users/{user_id}/approve")
def approve_registration(
    user_id: str,
    data: UserApproval,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    target = _get_admin_user(db, user_id)
    if target.account_status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending registrations can be approved",
        )
    approved_role = canonical_role(
        (data.role.value if data.role else target.requested_role)
        or "medical_researcher"
    )
    if approved_role not in {
        "clinician",
        "medical_researcher",
        "data_scientist",
    }:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Public registrations cannot be approved as administrators",
        )
    previous_status = target.account_status
    target.role = approved_role
    target.account_status = "active"
    target.is_active = True
    return _save_admin_user_change(
        db,
        current_admin,
        target,
        "registration_approved",
        {
            "previous_status": previous_status,
            "approved_role": approved_role,
        },
    )


@router.post("/admin/users/{user_id}/reject")
def reject_registration(
    user_id: str,
    data: UserRejection,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    target = _get_admin_user(db, user_id)
    if target.account_status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending registrations can be rejected",
        )
    target.account_status = "rejected"
    target.is_active = False
    return _save_admin_user_change(
        db,
        current_admin,
        target,
        "registration_rejected",
        {"reason": data.reason},
    )


@router.patch("/admin/users/{user_id}/role")
def update_user_role(
    user_id: str,
    data: UserRoleUpdate,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    target = _get_admin_user(db, user_id)
    if target.account_status in {"pending", "rejected"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Pending or rejected registrations must use the approval workflow",
        )
    next_role = canonical_role(data.role.value)
    current_status = target.account_status or "active"
    _protect_last_admin(db, target, next_role, current_status)
    old_role = canonical_role(target.role)
    target.role = next_role
    return _save_admin_user_change(
        db,
        current_admin,
        target,
        "user_role_changed",
        {"old_role": old_role, "new_role": next_role},
    )


@router.patch("/admin/users/{user_id}/status")
def update_user_status(
    user_id: str,
    data: UserStatusUpdate,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    target = _get_admin_user(db, user_id)
    next_status = data.status
    if target.account_status in {"pending", "rejected"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Pending or rejected registrations must use the approval workflow",
        )
    next_role = canonical_role(target.role) or "medical_researcher"
    _protect_last_admin(db, target, next_role, next_status)
    old_status = target.account_status
    target.account_status = next_status
    target.is_active = next_status == "active"
    return _save_admin_user_change(
        db,
        current_admin,
        target,
        "user_status_changed",
        {"old_status": old_status, "new_status": next_status},
    )


@router.get("/admin/audit-logs")
def list_audit_logs(
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_roles("admin")),
):
    from app.models import AuditLog

    _commit_audit_event(
        db,
        user_id=current_admin.id,
        action="admin_view_audit_logs",
        entity_type="audit_log",
    )
    try:
        return db.scalars(
            select(AuditLog)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
        ).all()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not list audit logs",
        ) from exc
