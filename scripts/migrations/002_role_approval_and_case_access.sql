BEGIN;

ALTER TABLE users
    ADD COLUMN IF NOT EXISTS requested_role VARCHAR(50);

ALTER TABLE users
    ADD COLUMN IF NOT EXISTS account_status VARCHAR(20) NOT NULL DEFAULT 'active';

ALTER TABLE imaging_cases
    ADD COLUMN IF NOT EXISTS research_approved BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS case_access_grants (
    id VARCHAR(36) PRIMARY KEY,
    case_id VARCHAR(36) NOT NULL REFERENCES imaging_cases(id) ON DELETE CASCADE,
    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    granted_by VARCHAR(36) NOT NULL REFERENCES users(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_case_access_grants_case_user UNIQUE (case_id, user_id)
);

CREATE INDEX IF NOT EXISTS ix_case_access_grants_case_id
    ON case_access_grants (case_id);

CREATE INDEX IF NOT EXISTS ix_case_access_grants_user_id
    ON case_access_grants (user_id);

COMMIT;
