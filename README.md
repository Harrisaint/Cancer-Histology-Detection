# Cancer Histology Detection

A computer vision engineering portfolio project: a saved MobileNetV2 classifier served through FastAPI, with a React interface, bounded image decoding, explicit decision semantics, regression tests, and SQLite inference telemetry.

**Research and education only. Not clinically validated. Do not use for diagnosis or upload patient data.**

The existing deployment is https://cancer-histology-detection.vercel.app/. These development changes have **not** been published there. This source-publication branch, `publication/portfolio-source`, starts from the original GitHub history and preserves all 33 upstream commits. The fully verified local development branch remains `development/portfolio-readiness`. The improved archive and a separate backup remain untouched. See [repository integration](docs/INTEGRATION.md).

## Engineering focus

For computer vision and ML engineering interviews, the strongest walkthrough is the inference contract: converting an image into a reproducible tensor, distinguishing a model score from a thresholded decision, rejecting unsafe inputs, and exposing operational behavior. These are transferable skills for perception systems at Simbe Robotics and research engineering at Draper; this project does not demonstrate robotics integration, real-time hardware operation, or clinical deployment.

## Implemented architecture

```mermaid
flowchart LR
    U[React 19 / Material UI 7] -->|multipart upload or sample selection| A[FastAPI]
    A --> V[Validate path / bytes / format / dimensions]
    V --> P[EXIF orientation / RGB / 224x224 bilinear / scale to -1..1]
    P --> M[Saved MobileNetV2 Keras model]
    T[optimal_threshold.txt] --> D[Probability > saved threshold]
    M --> D
    D --> R[Label / malignant probability / predicted-class score / outlier flag]
    R --> U
    D --> S[(SQLite aggregate telemetry)]
    S --> H[/health and /stats]
    H --> U
```

- `backend/backend_app.py`: API, model loading and warm-up, CORS, telemetry.
- `backend/inference.py`: threshold parsing, safe sample resolution, decoding, preprocessing and decision semantics shared with the optional Streamlit viewer (`backend/app.py`).
- `backend/train.py`: historical two-stage MobileNetV2 training and validation threshold search. Training is not run by the API.
- `cancer-histology-frontend/src/App.js`: actual API predictions, request cancellation and generation checks, advisory input warnings, historical plots.
- `holdout_test_set/`: 50 demonstration samples. The frontend index references existing external image previews; inference opens local sample bytes, not remote URLs.

## Run locally

Backend requirement: Python compatible with `tensorflow==2.21.0`; the existing deployment runtime declares Python 3.12.11. React dependencies declare React 19.1, Material UI 7.2, Framer Motion 12 and react-scripts 5.0.1. Earlier README references to TensorFlow 2.19 and Material UI 5 were inaccurate. The frontend lockfile records resolved packages. Build/test tooling is in devDependencies and must be installed during builds. Direct inference packages are pinned; optional scikit-learn/matplotlib training dependencies are in requirements-training.txt. Local verification uses Python 3.13 on Windows; the inherited runtime.txt declares Python 3.12.11; actual dashboard selection is unverified. Linux/Python 3.12.16 also passed the full backend suite. This is not a deployment-platform compatibility guarantee.

```powershell
# A short environment path avoids Windows TensorFlow header path limits.
python -m venv C:/tmp/chd-venv-20261207
C:/tmp/chd-venv-20261207/Scripts/python -m pip install --upgrade pip
C:/tmp/chd-venv-20261207/Scripts/python -m pip install -r backend/requirements-dev.txt
C:/tmp/chd-venv-20261207/Scripts/python -m uvicorn backend_app:app --app-dir backend --port 8000
```

In another terminal:

```powershell
cd cancer-histology-frontend
npm ci --include=dev
npm start
```

Set `REACT_APP_API_URL` at frontend build time when the backend is elsewhere. `CORS_ORIGINS` accepts comma-separated origins and defaults to localhost:3000 and the existing Vercel origin. Optional Streamlit requires a separate `pip install streamlit` and `streamlit run backend/app.py`.

## Inference contract

`POST /api/predict` accepts exactly one of an `image` file or `filename` plus `category` (`benign` or `malignant`). Both sample and upload inputs use the same decoder and preprocessing.

- Accepts decoded single-frame PNG/JPEG only, 1 byte to 8 MiB, 32–8192 pixels per side, maximum 16 million pixels. MIME allowlisting is supplemented by actual decoding, verification and decompression-bomb checks.
- Sample paths must resolve within the allowed category, including symlink resolution; absolute paths, separators, alternate data streams and missing files are rejected.
- EXIF orientation is applied, RGB is enforced, and Pillow bilinear resizing produces a float32 `[1,224,224,3]` tensor scaled to `[-1,1]`, equivalent to MobileNetV2 scaling. Training uses TensorFlow bilinear resizing; the libraries can differ numerically. Historical metrics were not re-evaluated under the corrected inference pipeline.
- The saved threshold is `0.5500000000000002`. Malignant means `p > threshold`, matching the historical optimization code, including equality behavior.
- `malignantProbability` is the sigmoid output `p`. `confidence` is the predicted-class score: `p` for malignant and `1-p` for benign. These are **uncalibrated scores**, not probabilities of diagnostic correctness. A benign decision can have a score below 0.5 when `0.5 < p <= threshold`.

Illustrative response (not a measured result):

```json
{"predictedLabel":"benign","malignantProbability":0.52,"confidence":0.48,"decisionThreshold":0.5500000000000002,"actualLabel":"uploaded","input_flagged_as_outlier":true}
```

Invalid inputs return 400/413/415; unavailable models return 503; unexpected prediction failures return sanitized 500 responses. `GET /api/images` lists local sample metadata. `GET /api/plots/{plot_name}` permits only the two existing plot names.

## Monitoring and readiness

`GET /health` returns 200 only after model deserialization, threshold validation and startup warm-up inference succeed; otherwise it returns 503. It reports model state, threshold, uptime and logged prediction count. This is a startup readiness check, not continuous model revalidation.

`GET /stats` reports logged prediction count, predicted-class distribution, mean predicted-class score, mean model inference latency and outlier count. The compact frontend section refreshes at mount and after predictions. Latency excludes upload, decoding and preprocessing; these aggregates do not measure accuracy, calibration or drift over time.

The outlier heuristic flags per-image mean or standard deviation outside 2.5 standard deviations of stored historical intensity constants. Their generation script and dataset membership are unavailable, so their provenance is unverified. This is an advisory statistical check, not a validated out-of-distribution detector.

The new default `backend/monitoring-v2.db` avoids mixing corrected score semantics with older `monitoring.db` records. Set `MONITORING_DB` to a dedicated writable path; do not point it at the old database. No uploaded image bytes, filenames, IP addresses or patient identifiers are intentionally persisted in prediction rows. Rows contain UTC time, class, score, dimensions, intensity summaries, outlier flag and latency. Logging failures do not fail predictions, so counts can under-report. SQLite is per deployment filesystem, has no retention job and can reset on ephemeral hosts.

## Evaluation limitations

The original README reported roughly 0.91 malignant F1, 0.94 malignant recall and 0.935 AUC. These are historical claims, not independently reproduced results for this branch. The threshold artifact records F1 `0.9054812257229176`; the original plots remain available as historical artifacts.

`image_dataset_from_directory(validation_split=0.2, seed=42)` splits **images**, without grouping patients. Multiple images or magnifications from the same patient may occur across training and validation. The demonstration holdout extraction script also samples images, not patients. Patient independence has not been established. Threshold tuning uses validation data, so that score is not an unbiased final test estimate. Validation is shuffled in the historical code, and some evaluation loops iterate the dataset separately; label/prediction alignment also needs auditing before reusing metrics.

No prospective, external, patient-disjoint or clinical validation is claimed. [Rights review](docs/RIGHTS.md) found conflicting noncommercial/CC BY 4.0 statements at the original provider; image/screenshot redistribution and model artifact clearance remain unresolved. New affected binaries are excluded here; inherited upstream assets are retained without asserting new permission. [Third-party attribution](THIRD_PARTY_NOTICES.md) is prepared without claiming a blanket license. No repository LICENSE file was supplied; the earlier unsupported MIT claim has been removed.

## Tests and presentation

```powershell
python -m unittest discover -s backend/tests -v
python -m compileall -q backend
cd cancer-histology-frontend
npm test -- --watchAll=false --runInBand
npm run build
```

Local verification passed: 12 backend tests with zero skips on Windows and Linux/Python 3.12, 3 frontend tests, a production build, WebSocket compatibility smoke and real browser checks. See [verification record](docs/VERIFICATION.md) and [security and publication review](docs/REVIEW.md). Backend API tests include a real saved-model load/warm-up assertion and skip explicitly when required packages are absent. Frontend tests cover score semantics, outlier/disclaimer display, stale responses and failure handling.

### Verified demonstration evidence

New screenshots are withheld from this publication branch while image redistribution rights remain unresolved. There are no new or modified dataset images, model weights or screenshot binaries in its publication commits. The original upstream assets remain unchanged in the preserved public history; this is not a claim that their rights have been resolved.

[Text-only browser evidence](docs/screenshots/browser-verification.json) records actual API responses from a local production-build browser run. One selected benign example was correctly classified: malignant probability `0.5175201892852783` falls below the saved 0.55 threshold and the benign score is `0.4824798107147217`. The first benign example was a false positive (`0.6029807925224304`, malignant). Both remain disclosed; selecting an illustrative correct example is not a new evaluation or a performance estimate.

The synthetic white input triggered the statistical warning. Its class output has no medical interpretation. Screenshots and their original commits are retained only on the unpublished development branch; deleting them in a later commit on that branch would not exclude them from a push.

The optional capture helper generates local PNGs, which are ignored by Git on this branch. The Mermaid architecture diagram above remains directly viewable as source documentation.

See [publication scope and exact commands](docs/SOURCE_PUBLICATION.md). A branch push can trigger hosting; no push or PR is authorized by this document.

## Deferred work

Patient-grouped evaluation, retraining, calibration, model ablations, a supported frontend build tool migration, production traffic controls and durable monitoring require follow-up. The [dependency audit](docs/DEPENDENCIES.md) now reports 55 development-only affected-package entries, no critical findings and zero production-only npm findings after targeted security fixes. Those results are not a guarantee of safety. A frontend lockfile and verified Windows and Linux/Python 3.12 snapshots are included. See the [controlled deployment and rollback procedure](docs/DEPLOYMENT.md) and [final publication review](docs/PUBLICATION_REVIEW.md). Model bytes, threshold artifact and production deployment are preserved. No push, merge or redeploy was performed.
