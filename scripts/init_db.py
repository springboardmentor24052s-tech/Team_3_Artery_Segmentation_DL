"""
Initialize missing database tables from the existing project models and the
Milestone 2/3 models.

Run from the repository root:
    python -m scripts.init_db

This uses SQLAlchemy create_all: it creates missing tables but does NOT alter
existing tables. Inspect the current database schema and back it up first.

After applying reviewed migrations, create the first administrator with:
    python -m scripts.init_db --bootstrap-admin
"""
import argparse
from getpass import getpass

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from app.core.audit import add_audit_event
from app.core.security import hash_password
from app.database import Base, SessionLocal, engine
from app import models  # existing users, patients, imaging_cases
from app import models_milestone2_3  # register the new model classes
from app.models import User
from app.schemas import UserRegister


def bootstrap_admin() -> None:
    db = SessionLocal()
    try:
        existing_admin = db.scalar(
            select(func.count(User.id)).where(
                User.role.in_(("admin", "administrator")),
                User.is_active.is_(True),
                User.account_status == "active",
            )
        )
        if existing_admin:
            raise RuntimeError("An active administrator already exists.")

        email = input("Administrator email: ").strip().lower()
        username = input("Administrator username: ").strip().lower()
        full_name = input("Administrator full name: ").strip()
        password = getpass("Administrator password: ")
        password_confirmation = getpass("Confirm administrator password: ")
        if password != password_confirmation:
            raise ValueError("Passwords do not match.")

        registration = UserRegister(
            email=email,
            username=username,
            full_name=full_name,
            password=password,
        )
        normalized_email = str(registration.email).lower()
        normalized_username = registration.username.lower()
        existing_user = db.scalar(
            select(User).where(
                (func.lower(User.email) == normalized_email)
                | (User.username == normalized_username)
            )
        )
        if existing_user:
            raise RuntimeError("The email or username is already registered.")

        user = User(
            email=normalized_email,
            username=normalized_username,
            password_hash=hash_password(registration.password),
            full_name=registration.full_name,
            role="admin",
            account_status="active",
            is_active=True,
        )
        db.add(user)
        db.flush()
        add_audit_event(
            db,
            user_id=user.id,
            action="admin_bootstrapped",
            entity_type="user",
            entity_id=user.id,
        )
        db.commit()
        print("Administrator account created.")
    except SQLAlchemyError:
        db.rollback()
        raise
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize the artery database.")
    parser.add_argument(
        "--bootstrap-admin",
        action="store_true",
        help="Create the first active administrator using secure prompts.",
    )
    arguments = parser.parse_args()

    Base.metadata.create_all(bind=engine)
    print("Database table initialization completed.")
    print("Existing tables were not altered.")
    if arguments.bootstrap_admin:
        bootstrap_admin()

if __name__ == "__main__":
    main()
