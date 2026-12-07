# Verification record — 2026-12-07

This successful verification supersedes the initial sandbox-limited run (6 passing tests, 5 skips). The original verification ran on `development/portfolio-readiness`; the source-publication branch preserves the same application source on `publication/portfolio-source`; see [integration record](INTEGRATION.md).

Environment: Windows, Python **3.13.2** in isolated `C:/tmp/chd-venv-20261207`, Node **22.18.0**, npm **10.9.3**. TensorFlow **2.21.0**, Keras **3.16.0**, FastAPI **0.165.2**, Pillow **13.0.0**, NumPy **2.5.5**. Resolved frontend: React **19.3.1**, Material UI **7.3.11**, react-scripts **5.0.1**, Playwright **1.65.2**. The saved model metadata records Keras 3.14.0, not the current inference environment version.

| Check | Exact outcome |
|---|---|
| `python -m unittest discover -s backend/tests -v` | **12 passed, 0 skipped**, 12.114 seconds (final publication rerun on Windows), exit 0. |
| Real model load and startup warm-up | **Passed**, including the unchanged saved model and optimized threshold. |
| Real sample/API parity | **Passed** for one existing sample from each category, both sample selection and PNG upload; labels, threshold, malignant probability and predicted-class score match direct model output to 6 decimal places. JPEG upload also returned 200. |
| `python -m pip check` | **Passed**: No broken requirements found. |
| `python -m compileall -q backend` | **Passed**, exit 0. |
| `CI=true npm test -- --watchAll=false --runInBand` | **1 suite, 3 tests passed**, 25.667 seconds (final publication rerun), exit 0. |
| `npm run build` | **Compiled successfully**, exit 0; main JS 182.02 kB gzip. |
| Development frontend and backend launch | **Passed**, loopback ports 3000/8000. Development server was subsequently replaced with a static server of the production build for final browser checks. |
| `BROWSER_CHANNEL=msedge node scripts/capture.cjs` | **Passed** against real API and production frontend build; sample selection/preview, upload, intensity warning, monitoring, 390px mobile layout without horizontal overflow; **0 page errors**. |
| Screenshots | **Captured and inspected locally** on the preserved development branch. All six PNGs are excluded from source-publication commits; no screenshot image links remain in README. |
| `node --check scripts/capture.cjs` | **Passed**, exit 0. |
| Frontend dependency audit | **55 development-only entries**: 0 critical, 12 high, 39 moderate, 4 low; production-only npm audit: 0. Original 59-entry report retained for comparison. See [audit interpretation](DEPENDENCIES.md). |
| Model preservation | SHA256 `24a1580d650394075e402b6a2458cd8da0c3e1cca79e18414e665a6b1e09ef98`; model, threshold and historical plot files have no Git diff from upstream. ZIP integrity also passed in the initial run. |
| History preservation | All 33 upstream commits retained; upstream HEAD is an ancestor. No unrelated history merged. |
| `git diff --check` | **Passed**, exit 0. |

The frontend tests verify disclosure and score semantics, outlier display, stale response suppression, and backend failures. Backend tests cover invalid/oversized images and formats, dimensions, traversal, threshold equality and the interval between 0.5 and 0.55, invalid probabilities, readiness, sanitized exceptions, telemetry, and real-model execution. The logged `/private/model/path` traceback is deliberately injected by the sanitation test; that test confirms it is absent from the API response.

Final publication capture records a correctly classified benign example (`p=0.5175201892852783`, score `0.4824798107147217`), the preserved false positive (`p=0.6029807925224304`) and a synthetic white outlier. Source specimen filenames are concealed using a browser CSS overlay only; prediction values and tissue images are unchanged. One additional sample was inspected to find the correct illustrative example. No model performance estimate was computed. The local database includes previous and partial capture runs, so its cumulative counts are not an evaluation set. See [browser-verification.json](screenshots/browser-verification.json) for exact latest counters and latency; they are not a benchmark.

Additional publication checks:

- Clean Linux amd64 / Debian bookworm / Python 3.12.16 container: **12 passed, zero skipped, 7.073 seconds**, including model deserialization and real sample inference. Source mounted read-only. Linux `pip check`: passed. Direct inference requirements are pinned and optional training packages separated.
- `node scripts/verify-tooling.cjs`: **passed**, modern Faye WebSocket client/server echo with overridden websocket-driver 0.8.3. Underscore override 1.13.8 fixes the recursion advisory. CRA development-server startup also passed on loopback port 3001.
- Initial full Python environment audit reported 12 records/aliases, all for pip 24.3.1. Upgrade to pip 26.3 succeeded; final `pip-audit`: **no known vulnerabilities**. This is an advisory-database result, not a guarantee. Raw JSON retained.
- Public Render/Vercel configuration review, rights conflict, per-advisory practical exposure and privacy/credential scan are recorded in DEPLOYMENT.md, RIGHTS.md, DEPENDENCIES.md and PUBLICATION_REVIEW.md.

Installation obstacles resolved: the earlier restricted session denied sockets (`WinError 10013`); current unrestricted permissions allowed network installs without further approval. The first current TensorFlow install failed because long header paths exceeded Windows path limits. A short isolated environment path resolved it without changing OS settings. A full environment snapshot is in `backend/requirements-verified-windows.txt`; it is not a portable production lock.

Non-blocking warnings: native Windows TensorFlow runs on CPU; Starlette warns that its httpx TestClient integration is deprecated; the retained webpack development server emits deprecation warnings. No training, artifact conversion or historical metric changes were performed.

**Readiness:** locally verified for research portfolio presentation. New affected media are excluded from source-publication commits. Inherited asset rights remain unresolved; public live deployment and new image/model distribution still require clearance. Pushing the source branch additionally requires verified hosting controls, documented in SOURCE_PUBLICATION.md. Linux/Python 3.12 model compatibility is verified; managed-host behavior still requires protected staging after approval. No push, merge or redeploy occurred. Local servers were stopped after verification.

Source-publication rerun results and media/history checks are recorded in SOURCE_PUBLICATION.md. Earlier screenshot observations describe private local verification, not images included in this branch.
