# Artery Segmentation Database Additions (Milestones 2 and 3)

For the full project architecture, user flows, model boundaries, API routes,
local setup, and current limitations, see [PROJECT_OVERVIEW.md](./PROJECT_OVERVIEW.md).

## Included
- `app/models_milestone2_3.py`: additive SQLAlchemy models for segmentation, vessel analysis, stenosis candidate extraction, classification, localization, model evaluation, artifacts and reports.
- `scripts/init_db.py`: registers the existing and new models and creates missing tables.
- `.env.example`: local PostgreSQL configuration template.

## Setup
1. Create a project-specific virtual environment and install `requirements.txt`.
2. Copy `.env.example` to `.env`.
3. Set `DATABASE_URL` to your local PostgreSQL database:
   `postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/artery_stenosis_db`
4. Set `JWT_SECRET_KEY` to a unique random value.
5. For an existing database, back it up and review/apply the additive
   migrations in order: `scripts/migrations/001_add_usernames.sql`, then
   `scripts/migrations/002_role_approval_and_case_access.sql`. Existing users
   retain their active state and role; the new account status defaults to
   `active`, and research approval defaults to `false`. For a new database,
   skip the migrations; the initializer creates the current schema.
6. Initialize missing tables, then securely bootstrap the first administrator:
   `python -m scripts.init_db --bootstrap-admin`. The command prompts for
   credentials without echoing the password; it refuses to create another
   administrator when an active one already exists.
7. From the repository root, start the database-integrated API with:
   `uvicorn app.main:app --reload`

The canonical application is `app.main:app`. `backend.main:app` is a separate
experimental image-processing application and is not the database-integrated
API; do not run both applications behind the same API base URL.

## Database-backed API
- Authentication: `POST /auth/register` (email, username, full name, password,
  requested role), `POST /auth/login`, `GET /auth/me`.
- Administrator account management: `GET /auth/admin/users`,
  `POST /auth/admin/users/{id}/approve`, `POST /auth/admin/users/{id}/reject`,
  `PATCH /auth/admin/users/{id}/role`, `PATCH /auth/admin/users/{id}/status`,
  and `GET /auth/admin/audit-logs`.
- Saved report downloads: `GET /reports/{id}/export/pdf`, `/csv`, or `/json`.
  All formats and the JSON compatibility route
  (`GET /reports/{id}/download`) use the same saved analysis data and contain
  the 11 report fields: Patient/Case ID, Imaging modality, Analysis date,
  Segmentation results, Detected vessels, Stenosis locations, Estimated
  narrowing percentage, Severity classification, Model confidence,
  Visualization, and Model version. The disclaimer is included separately;
  JSON uses arrays/objects for multiple findings, CSV serializes those values
  in cells, and PDF includes available saved visualization images. Missing
  values are marked `Unavailable`, while completed analyses with no recorded
  stenosis findings are identified separately.
- Patient records: `POST /patients`, `GET /patients`, `GET /patients/{id}`,
  and `PATCH /patients/{id}`.
- Cases: `POST /cases`, `GET /cases`, `GET /cases/{id}`, and
  `GET /patients/{id}/cases`. Administrators can approve research access with
  `PATCH /cases/{id}/research-approval`, and manage clinician assignments with
  the `/cases/{id}/access-grants` routes.
- Images: upload with `POST /images` using `case_id` and `file` form fields;
  list with `GET /images?case_id={id}`; retrieve metadata/content with
  `GET /images/{id}` and `GET /images/{id}/content`.
- Image processing: `POST /images/{id}/preprocess` followed by
  `POST /images/{id}/predict`. Successful predictions are recorded in the
  existing `analysis_runs`, `segments`, `stenosis_findings`, `artifacts`, and
  `reports` tables and can be retrieved from
  `GET /cases/{id}/analysis-runs` or `GET /analysis-runs/{id}`.
- Baseline U-Net artery segmentation: upload with `POST /images` and then call
  `POST /images/{id}/segment`. The selected round-2 checkpoint is a separate
  pipeline from stenosis detection; mask, probability map, overlay, input
  preview, and model metadata use the existing analysis-run, model-version,
  segment, artifact, and report tables. Retrieve saved results through the same
  case analysis-run endpoints and authorized artifact route.
- Patient, case, image, and analysis endpoints require a bearer token.
  Registrations remain pending until an administrator approves them.
  Clinicians can access records they own or cases explicitly assigned to them;
  medical researchers can access their own records and cases explicitly
  approved for research; administrators can access all records. Data-scientist
  accounts cannot access patient or image APIs until a verified
  de-identification workflow is implemented.
- `backend.main:app` prototype analysis routes require an application bearer
  token and administrator role because they do not enforce case-level
  permissions. Configure `CORS_ALLOWED_ORIGINS` for the intended frontend
  origins. These routes remain stateless and do not associate scans with cases;
  use the authenticated `/images` API for the case-backed workflow.

## Important safety notes
- Never commit `.env` or real patient data.
- Back up the database before initialization.
- The database-integrated API does not run schema creation at startup.
  `scripts.init_db` uses SQLAlchemy `create_all()`, which creates missing tables
  only; it does not migrate or alter existing tables. Back up the database and
  review the live schema before running it.
- These additions use `ml_`-prefixed names for shared analysis tables to reduce collisions with legacy tables. Confirm the actual database schema and agree on table names with the team before production integration.
- Large masks, scans, overlays and model files belong in object storage. Store only their URI/path and metadata in PostgreSQL.
- Candidate coordinates and contour/centerline points are represented as JSON metadata; use a versioned coordinate convention agreed with the imaging/AI team.
- Model outputs are not clinical diagnoses. Keep review status and human-review workflows in place.
