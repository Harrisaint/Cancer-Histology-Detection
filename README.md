# Cancer Histology Detection

## Project overview

A computer vision application that classifies breast histopathology images as benign or malignant using a saved MobileNetV2 model. FastAPI validates and preprocesses uploaded or sample images; a React interface displays predictions, model scores, statistical input warnings, and inference monitoring.

**Research and education only. Not clinically validated. Do not use for diagnosis or upload patient data.**

The current implementation has been verified locally. An updated hosted demonstration is pending deployment verification.

The older hosted application does not include the verified improvements in this public source branch.

## Engineering highlights

- **Consistent inference pipeline:** shared image preprocessing across API and local inference, with explicit decision thresholds and prediction score semantics.
- **Robust input handling:** image format, size, and dimension validation, secure sample resolution, and sanitized errors.
- **Inference monitoring:** SQLite-backed telemetry tracking prediction distributions, inference latency, and statistical input outliers.
- **Automated verification:** 12 backend and 3 frontend tests covering inference, validation, and error handling.
- **Reproducibility:** pinned dependencies and verified backend execution on Windows and Linux.

## System architecture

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
    S --> H["/health and /stats"]
    H --> U
```

- `backend/backend_app.py` serves inference, readiness, sample metadata, and monitoring endpoints.
- `backend/inference.py` defines the decoder, preprocessing, threshold parsing, and score contract shared with the optional Streamlit viewer in `backend/app.py`.
- `cancer-histology-frontend/src/App.js` calls the API, ignores stale prediction responses, and displays results and monitoring summaries.
- `backend/train.py` contains the historical training and threshold-search pipeline. It is not run by the API.

## Technology stack

| Layer | Implementation and verified versions |
|---|---|
| Model | MobileNetV2, TensorFlow 2.21.0, Keras 3.16.0 |
| API and image processing | FastAPI 0.165.2, Uvicorn 0.55.0, Pillow 13.0.0, NumPy 2.5.5 |
| Frontend | React 19.3.1, Material UI 7.3.11, Framer Motion, react-scripts 5.0.1 |
| Monitoring | Python SQLite, per-request numerical telemetry |
| Verification | Python unittest, React Testing Library/Jest, Playwright browser checks |

Direct inference dependencies are pinned in [requirements.txt](backend/requirements.txt); the frontend [lockfile](cancer-histology-frontend/package-lock.json) records resolved versions. Build and test tooling is in `devDependencies`. Optional training packages are separate in [requirements-training.txt](backend/requirements-training.txt). Environment snapshots record the verified [Windows](backend/requirements-verified-windows.txt) and [Linux/Python 3.12](backend/requirements-verified-linux-py312.txt) installations; they are not universal deployment locks.

## Getting started

Use Python 3.12 or 3.13 and Node.js 22. Backend verification covered Windows/Python 3.13.2 and Linux/Python 3.12.16. From the repository root in a POSIX shell (verified on Linux):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements-dev.txt
python -m uvicorn backend_app:app --app-dir backend --host 127.0.0.1 --port 8000
```

On Windows, TensorFlow installation can exceed the Windows path-length limit when the environment is inside a deeply nested checkout. Use a short writable environment path instead, for example:

```powershell
py -m venv C:\venvs\histology
C:\venvs\histology\Scripts\python.exe -m pip install --upgrade pip
C:\venvs\histology\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
C:\venvs\histology\Scripts\python.exe -m uvicorn backend_app:app --app-dir backend --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd cancer-histology-frontend
npm ci --include=dev
npm start
```

The UI uses `http://localhost:3000` and calls `http://localhost:8000` by default. Set `REACT_APP_API_URL` before building the frontend to use another API origin. `CORS_ORIGINS` is a comma-separated backend setting; its defaults allow localhost:3000 and the existing Vercel origin. These frontend environment values are public and must not contain secrets.

The 50 existing demonstration samples are read locally from `holdout_test_set/`; their frontend previews reference external URLs. Optional Streamlit use requires a separate `pip install streamlit`, followed by `streamlit run backend/app.py`.

## Model and inference contract

`POST /api/predict` accepts multipart data containing exactly one of:

- `image`: a PNG or JPEG upload.
- `filename` and `category`: a local sample selection, where category is `benign` or `malignant`.

Both paths use the same decoder and preprocessing. Images must be single-frame PNG/JPEG, between 1 byte and 8 MiB, 32–8192 pixels per side, and at most 16 million pixels. MIME checks are supplemented by decoding, verification, and decompression-bomb checks. Sample paths must resolve inside the selected category; separators, absolute paths, alternate data streams, missing files, and symlink escapes are rejected.

Preprocessing applies EXIF orientation, converts to RGB, resizes to 224×224 with Pillow bilinear interpolation, and scales a float32 `[1,224,224,3]` tensor to `[-1,1]`. Training used TensorFlow bilinear resizing, which can differ numerically; historical metrics have not been recomputed under this inference pipeline.

The saved threshold is `0.5500000000000002` (approximately 0.55). A sigmoid output `p` is classified malignant when `p > threshold`; equality is benign, matching the historical optimization code.

| Response field | Meaning |
|---|---|
| `malignantProbability` | Raw malignant-class sigmoid output, `p` |
| `confidence` | Predicted-class score: `p` for malignant, `1-p` for benign |
| `decisionThreshold` | Threshold loaded from the saved artifact |
| `actualLabel` | Sample category, or `uploaded` when no reference label is supplied |
| `input_flagged_as_outlier` | Advisory intensity-statistics flag |

Scores are **uncalibrated model outputs**, not probabilities of diagnostic correctness. A benign decision can have a score below 0.5 when `0.5 < p <= threshold`.

Input errors return 400/413/415, unavailable models return 503, and unexpected inference errors return sanitized 500 responses. `GET /api/images` lists sample metadata; `GET /api/plots/{plot_name}` serves only the two allowed historical plots.

## Monitoring and readiness

`GET /health` returns 200 after model deserialization, threshold validation, and startup warm-up succeed; an unavailable model returns 503. It reports model state, threshold, uptime, and logged prediction count. This is startup readiness, not continuous model revalidation.

`GET /stats` returns prediction count, class distribution, mean predicted-class score, mean model inference latency, and outlier count. The frontend refreshes these summaries at startup and after predictions. Latency excludes upload, decoding, and preprocessing. Monitoring does not measure accuracy or patient outcomes.

The outlier heuristic flags per-image mean or standard deviation outside 2.5 standard deviations of stored historical intensity constants. Their generation script and dataset membership are unavailable. This is an advisory statistical check with unverified reference provenance, not a validated out-of-distribution detector.

Telemetry defaults to `backend/monitoring-v2.db`, keeping corrected score semantics separate from legacy `monitoring.db`. Set `MONITORING_DB` to a dedicated writable path. Prediction rows contain UTC time, class, score, dimensions, intensity summaries, flag, and model latency; application logging does not intentionally persist uploaded bytes, filenames, IPs, or patient identifiers. Framework temporary files and hosting logs need separate review. Logging failures can undercount requests. SQLite has no retention job and may reset on ephemeral hosts.

## Testing and verification

With the backend environment active, run from the repository root:

```bash
python -m unittest discover -s backend/tests -v
python -m compileall -q backend
cd cancer-histology-frontend
npm test -- --watchAll=false --runInBand
npm run build
```

On Windows, use the short environment's Python executable for the backend commands. Recorded verification passed **12 backend tests with zero skips on Windows and Linux/Python 3.12**, **3 frontend tests**, and the production build. API tests cover saved-model loading, sample/upload parity with direct inference, threshold and score semantics, validation, readiness, sanitized failures, and telemetry. Frontend tests cover displayed scores and warnings, stale responses, and backend errors. Tests explicitly skip API cases when required packages are unavailable; a skipped suite is not a full verification pass.

[Verification results](docs/VERIFICATION.md) include browser and WebSocket compatibility checks. [Text-only browser evidence](docs/screenshots/browser-verification.json) records real API responses without adding dataset imagery.

The [dependency review](docs/DEPENDENCIES.md) records 55 development-only affected-package entries, zero critical findings, and zero production-only npm findings after targeted fixes. The recorded Python environment audit found no known vulnerabilities. These are point-in-time audit results, not security guarantees. Keep the development server private; build tooling advisories and the retained CRA stack remain follow-up work. [Deployment guidance](docs/DEPLOYMENT.md) covers environment settings, request controls, monitoring storage, staging, and rollback.

## Evaluation and limitations

Historical image-level validation reported approximately **0.91 malignant F1**, **0.94 malignant recall**, and **0.935 AUC**. The threshold artifact records F1 `0.9054812257229176`. These results have not been independently reproduced for this branch; the original plots remain historical artifacts.

The training code uses an image-level 80/20 split without patient grouping. Images or magnifications from the same patient may occur across training and validation. The demonstration holdout extraction also samples images, so patient independence is not established. The threshold was tuned on validation data; its reported score is not an unbiased final test estimate. Historical evaluation shuffles validation data and uses separate iterations in some loops, so label/prediction alignment needs auditing before reusing the metrics.

The browser check includes a correctly classified benign example (`p=0.5175201892852783`, benign score `0.4824798107147217`) and a **false positive**: a benign sample predicted malignant at `p=0.6029807925224304`. Selecting a correct demonstration example is not a performance estimate. A synthetic white image also receives a class score and triggers the outlier warning; its class output has no medical interpretation.

No prospective, external, patient-disjoint, or clinical validation is claimed. Public traffic additionally needs ingress limits, timeouts, rate/concurrency controls, and hosting-specific privacy review. Endpoint byte limits apply after multipart parsing; CORS is not authentication.

## Data provenance and attribution

The sample data derives from [BreaKHis at UFPR](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/), developed with the P&D pathology laboratory in Paraná, Brazil. Cite Spanhol et al., *A Dataset for Breast Cancer Histopathological Image Classification*, IEEE TBME 63(7), 1455–1462 (2016), [DOI: 10.1109/TBME.2015.2496264](https://doi.org/10.1109/TBME.2015.2496264).

The original provider states both noncommercial research terms and a dataset-specific CC BY 4.0 license. Applicability to the inherited samples remains unresolved. Model-artifact authorship, training/pretrained-weight provenance, and redistribution terms require separate confirmation. Existing source specimen-coded filenames are not certified anonymous. No new screenshots, sample images, or model artifacts are added by this source branch.

See [attribution notices](THIRD_PARTY_NOTICES.md) and the [rights review](docs/RIGHTS.md). No blanket code/model license or new redistribution permission is asserted.

## Future work

Priorities are patient-grouped evaluation, auditing historical evaluation alignment, calibration, and reproducible outlier-reference generation. Operational follow-up includes a supported frontend build tool, remaining dependency advisories, traffic controls, and durable monitoring with retention. Further model experiments should use patient-grouped splits and a separate test set.
