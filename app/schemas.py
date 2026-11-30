
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserRole(str, Enum):
    CLINICIAN = "clinician"
    MEDICAL_RESEARCHER = "medical_researcher"
    DATA_SCIENTIST = "data_scientist"
    ADMIN = "admin"


class UserRegister(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr = Field(max_length=254)
    username: str = Field(
        min_length=3,
        max_length=32,
        pattern=r"^[a-zA-Z0-9_.-]+$",
    )
    requested_role: UserRole = UserRole.MEDICAL_RESEARCHER
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=2, max_length=150)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("username", mode="before")
    @classmethod
    def normalize_username(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("full_name", mode="before")
    @classmethod
    def normalize_full_name(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("requested_role")
    @classmethod
    def public_registration_cannot_request_admin(cls, value):
        if value == UserRole.ADMIN:
            raise ValueError("Administrator registration is not allowed")
        return value

    @field_validator("password")
    @classmethod
    def reject_blank_password(cls, value):
        if not value.strip():
            raise ValueError("Password cannot be blank")
        return value


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: EmailStr
    username: str | None = None
    full_name: str
    role: UserRole
    requested_role: UserRole | None = None
    account_status: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


from pydantic import Field


class PatientCreate(BaseModel):
    patient_code: str = Field(min_length=3, max_length=50)
    age: int = Field(ge=0, le=120)
    gender: str = Field(min_length=1, max_length=30)
    medical_history: str | None = None
    risk_factors: str | None = None
    clinical_notes: str | None = None


class PatientResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_code: str
    age: int
    gender: str
    medical_history: str | None
    risk_factors: str | None
    clinical_notes: str | None
    created_by: str


class PatientUpdate(BaseModel):
    patient_code: str | None = Field(default=None, min_length=3, max_length=50)
    age: int | None = Field(default=None, ge=0, le=120)
    gender: str | None = Field(default=None, min_length=1, max_length=30)
    medical_history: str | None = None
    risk_factors: str | None = None
    clinical_notes: str | None = None


class CaseCreate(BaseModel):
    patient_id: str
    modality: str = Field(default="CT", max_length=30)
    scan_date: date
    anatomical_region: str = Field(
        default="Coronary arteries",
        min_length=1,
        max_length=100,
    )


class CaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_id: str
    created_by: str
    modality: str
    scan_date: date
    anatomical_region: str
    analysis_status: str
    model_version: str | None
    research_approved: bool


class UserApproval(BaseModel):
    role: UserRole | None = None


class UserRejection(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class UserRoleUpdate(BaseModel):
    role: UserRole


class UserStatusUpdate(BaseModel):
    status: str = Field(pattern=r"^(active|inactive|suspended)$")


class ResearchApprovalUpdate(BaseModel):
    approved: bool


class CaseAccessGrantCreate(BaseModel):
    user_id: str = Field(min_length=1, max_length=36)


class ImageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: str
    uploaded_by: str
    original_filename: str
    file_format: str | None
    file_size_bytes: int | None
    width: int | None
    height: int | None
    uploaded_at: datetime

