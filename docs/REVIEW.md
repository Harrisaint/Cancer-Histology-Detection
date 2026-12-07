> Source-publication scope: new screenshots are excluded at every new commit. The prior local capture review below remains historical verification context. Current branch/push readiness is in SOURCE_PUBLICATION.md.

﻿# Security, privacy and publication review

## Implemented protections

Sample selection is limited to two categories, a single basename, supported extensions, existing files and a resolved path inside the selected directory. Upload MIME type and decoded format are checked, with byte, dimension, pixel and single-frame limits. Verification and actual RGB decoding both run before model inference. CORS is restricted to explicit origins without credentials. API errors use fixed client-facing messages; stack traces stay server-side. Readiness requires successful startup warm-up. Stale prediction responses cannot replace a newer selection.

## Remaining operational risks

- FastAPI parses multipart requests before the endpoint's bounded read. Configure an ingress total body limit (allowing small multipart overhead above the 8 MiB image limit), request timeouts and concurrency/rate limits before public traffic. Endpoint validation alone does not bound network ingress or temporary multipart spooling.
- CORS is a browser policy, not authentication. The inference and aggregate monitoring APIs remain public. Add abuse controls and restrict monitoring if operational metadata should be private.
- Upload bytes are not deliberately saved by application code, but framework temporary files, hosting access logs, exception logs and infrastructure retention need deployment-specific review. Do not upload patient data or identifiable slide annotations.
- SQLite retains image-derived numerical metadata and timestamps indefinitely unless operators remove or rotate it. No encryption, access-control layer, retention job, durable volume or centralized telemetry is configured. Logging failures can undercount successful predictions.
- Outlier reference provenance is unverified. Intensity alone cannot validate histology, magnification, stain quality, patient domain or safe use. Scores are uncalibrated.
- The inherited compatibility shim removes legacy layer constructor keywords only during model loading, then restores constructors. Real deserialization and warm-up passed with TensorFlow 2.21.0 and Keras 3.16.0 on Windows/Python 3.13.2; Linux/Python 3.12.16 also passed all 12 tests in a clean container; the actual managed service settings/resources are not verified. Do not deserialize untrusted model artifacts.
- Direct backend inference packages are pinned and training packages separated; a frontend lockfile and Windows Python snapshot are now recorded. The frontend audit reports 55 development-only entries, with zero critical and zero production-only npm findings (see DEPENDENCIES.md); the final installed Python environment audit found no known vulnerabilities. Rights are reviewed separately in RIGHTS.md. The existing react-scripts toolchain is retained within scope.
- Public sample names contain source dataset specimen/patient-style identifiers, and previews come from an external host. Review source-data permissions and identifier policy before redistribution. Local sample images should be the source of truth when checking preview consistency.
- The extraction script moves source images; training overwrites model artifacts. Neither was run. Never run them against the preserved portfolio model merely to start the app.

## Publication readiness

Completed locally: original repository history integration, isolated dependency installation, real saved-model loading/warm-up, 12 passing backend tests with no skips on Windows and Linux/Python 3.12.16, 3 passing frontend tests, production build, and desktop/mobile browser verification against the production bundle. Screenshots and actual monitoring responses are included. Historical metrics and model artifacts were not changed.

Before public deployment:

1. Review the development branch and obtain owner approval before pushing, merging or deploying. This work did not perform those actions.
2. Accept the documented remaining tooling restrictions for a trusted static build or remediate the remaining advisories in a separate change. Refresh audits at release; resolve the blocking rights review. See DEPENDENCIES.md. Never expose the development server publicly.
3. Verify the same tests and model on the intended deployment platform (runtime.txt declares Python 3.12.11; verification covered Windows/Python 3.13.2 and Linux/Python 3.12.16). The Python freeze is an environment record, not a portable deployment lock.
4. Check dataset/model redistribution rights and source specimen identifiers in screenshots; select a project license only after ownership and terms are established. Retain patient-overlap and historical-validation disclosures.
5. Configure ingress body limits, timeouts, concurrency/rate controls, explicit CORS and monitoring retention/storage. Publish frontend and backend together because `confidence` changed meaning. Use a fresh monitoring database and keep rollback artifacts.

The primary screenshot is now correctly classified; a separate false-positive example is retained; the synthetic white image also receives a class score. Both are disclosed, demonstrating why research-only framing and advisory warnings matter. No new evaluation metrics were computed.

Retraining, patient-disjoint evaluation and calibration remain future research work. They are required before making stronger performance claims, not prerequisites for honestly presenting this locally verified research engineering demo.

The final blocking/nonblocking decision is in [PUBLICATION_REVIEW.md](PUBLICATION_REVIEW.md); the controlled release procedure is in [DEPLOYMENT.md](DEPLOYMENT.md). No cloud release is authorized by these documents.
