# Deployment compatibility and controlled release procedure

## What was actually inspected

Repository review found `backend/runtime.txt` declaring `python-3.12.11`, but **no render.yaml, vercel.json, cloud-project export, deploy workflow, .python-version or dashboard settings**. Do not infer current roots, commands, environment values, auto-deploy branches, health checks, plan resources or retention from the README alone. No authenticated Render/Vercel account configuration was available in this session.

A read-only GET of the existing Vercel HTML and main JavaScript bundle confirmed that its built API origin is `https://histology-backend.onrender.com`. No production prediction was submitted, no deployment hook was called, and no dashboard settings were changed. The clone's `origin/main` remains at c787f3a; all work is on a local development branch.

## Local compatibility evidence

- Windows/Python 3.13.2: TensorFlow 2.21.0, Keras 3.16.0; 12 backend tests pass, including saved-model warm-up and direct/API parity.
- **Linux amd64 / Python 3.12.16 / Debian bookworm:** a clean Docker environment installed the pinned inference requirements and passed the same **12 tests, zero skips, 7.073 s**. This is a realistic platform check, not a test on Render's actual instance, resource limits or exact older Python 3.12.11 patch.
- The Linux source checkout was mounted read-only and monitoring used temporary storage. Model bytes were not converted or modified. `requirements-verified-linux-py312.txt` records resolved packages; the optional training stack was not installed or run.
- Node 22.18.0/npm 10.9.3: production static build and 3 React tests pass with the reviewed lockfile. No inference package runs on Vercel; the browser calls FastAPI over HTTPS.

## Proposed settings to verify before any release

These are proposed settings, not confirmed dashboard configuration and not applied changes.

| Service / setting | Value or action |
|---|---|
| Render source | Confirm repository, desired commit and service root. Use `backend` as root for the commands below. |
| Render Python | Explicit `PYTHON_VERSION=3.12.16` to match the tested Linux patch, subject to owner approval. [Render's current version docs](https://render.com/docs/python-version) prioritize PYTHON_VERSION and .python-version; do not rely only on the old runtime.txt file. |
| Render build | Upgrade pip to a reviewed patched version (local audit used 26.3), then `python -m pip install -r requirements.txt`. Training requirements are unnecessary. |
| Render start | `python -m uvicorn backend_app:app --host 0.0.0.0 --port $PORT`; bind $PORT supplied by Render. A single worker avoids duplicating model memory until resources are measured. |
| Render health | `/health`, allowing model deserialization and warm-up during startup. 503 means unready. Confirm timeout, startup grace and memory on a private staging service. |
| Render origins | `CORS_ORIGINS=https://cancer-histology-detection.vercel.app` plus exact approved staging origins when needed. Do not use a wildcard for preview hosts. |
| Render monitoring | A new dedicated `MONITORING_DB` path with correct write permissions. Use a new database for corrected score semantics; choose retention and durable storage or clearly accept ephemeral reset. Do not reuse legacy monitoring.db. |
| Render ingress | Total request size limit allowing multipart overhead above 8 MiB; timeouts, rate and concurrency controls. Endpoint limits apply after multipart parsing. |
| Vercel root | `cancer-histology-frontend`. |
| Vercel install / build | `npm ci --include=dev`, then `npm run build`; output directory `build`. Do not run `npm start` as the production service. [Vercel build configuration](https://vercel.com/docs/builds/configure-a-build). |
| Vercel Node | Confirm a supported Node 22.x environment and npm lockfile handling. Local tests used 22.18.0/10.9.3; cloud defaults are not verified. |
| Vercel API | Build-time `REACT_APP_API_URL=https://histology-backend.onrender.com` or the dedicated staging API. Changing it requires a rebuild. These REACT_APP values are public and must never contain secrets. |
| Both services | Export current production settings and immutable deployment IDs; confirm automatic deployment behavior before any future push. Do not push merely to test whether auto-deploy is enabled. |

Direct runtime dependency versions are pinned; the model and legacy constructor compatibility shim load successfully with those versions. Transitive dependencies remain recorded snapshots rather than a cross-platform lock. Monitor upstream security changes before release. The browser `confidence` field now means predicted-class score instead of the old malignant probability, so frontend/backend releases must be coordinated.

## Safe staging, promotion and rollback — owner action only after approval

1. Resolve the publication blockers in PUBLICATION_REVIEW.md, especially data/model rights. Save the current deployment IDs, commit, roots, commands and environment settings in an operator-controlled record. Never commit secrets or a deploy-hook URL.
2. Confirm/disable automatic production deploys in **both dashboards before an approved push**. Review whether branch pushes create public Vercel previews; use protected/private staging. No production-bound configuration or deploy hook is included in this change.
3. After explicit approval to push, publish only the reviewed development branch. Deploy a protected staging backend at the exact reviewed commit with the pinned stack and a fresh monitoring DB; then stage the frontend against it. Verify model hash, readiness, sample/upload parity, score semantics, malformed uploads, CORS, monitoring and screenshots. Do not expose a public dev server.
4. Obtain separate deployment approval. Promote the verified backend and frontend as a coordinated pair; verify the same contract immediately. Keep the previous versions available and avoid model/database migration.
5. If readiness, inference or UI contract fails, roll back **both** services to their captured prior immutable deployments. [Render rollback](https://render.com/docs/rollbacks) reuses a previous successful build; [Vercel Instant Rollback](https://vercel.com/docs/instant-rollback) restores an earlier deployment. Check plan/retention availability beforehand. Confirm whether environment variables, disks and auto-deploy settings roll back separately; do not assume artifact rollback restores them. Preserve the new monitoring DB for inspection and restore the recorded settings as needed.
6. Recheck health and the old frontend/backend score contract together. Keep automatic production deploys paused until the failure is understood and a new reviewed release is approved.

None of these publication actions was executed. Docker verification and loopback browser checks do not create a cloud deployment.
