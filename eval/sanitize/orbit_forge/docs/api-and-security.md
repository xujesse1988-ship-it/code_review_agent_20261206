# API Contracts & Security Controls

## Authentication & Authorization
- All API routes authenticate via `Authorization: Bearer <hmac-token>` verified by `TokenAuth`.
- Project routes verify membership in `project_members` and enforce role privileges.
- Artifact downloads verify both project membership and that the artifact belongs to the requested project.

## Key Endpoints
- `POST /api/v1/projects`: Create a project with the caller as `admin`.
- `GET /api/v1/projects/{project_id}/variables/{name}`: Fetch variable metadata/value (secrets masked for `reader`).
- `POST /api/v1/projects/{project_id}/runs`: Submit a pipeline run.
- `GET /api/v1/projects/{project_id}/runs`: Paginated run history returning `{"items": [...], "next_cursor": str | null}` with integer `duration_ms`.
- `GET /api/v1/projects/{project_id}/runs/{run_id}`: Fetch run and step statuses.
- `GET /api/v1/projects/{project_id}/artifacts/{artifact_id}/content`: Stream raw artifact bytes.
- `POST /api/v1/workers/steps/complete`: Report worker step completion (`exit_code: int`, `outputs: dict` defaulting to `{}`).

## Archive & Storage Security
- Tar extraction blocks symlinks/hardlinks and rejects entries that resolve outside `dest_root`.
- Streaming artifact uploads write to staging files.
