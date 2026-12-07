> Scope update: this document records the earlier full development review. The source-publication proposal is now `publication/portfolio-source`; all six new PNGs and their development commits are excluded. See [SOURCE_PUBLICATION.md](SOURCE_PUBLICATION.md) for the current publication decision. The source branch preserves inherited upstream assets and does not resolve their rights.

﻿# Final publication decision — 2026-12-07

**Decision: technically verified for a local research demonstration; not yet cleared for public publication or production promotion.** No push, merge, deployment, training or history rewrite was performed.

## Blocking issues

| Scope | Issue | Required resolution |
|---|---|---|
| Public redistribution of dataset images, previews and image-containing screenshots | Original BreaKHis provider states both noncommercial research use and a dataset-specific CC BY 4.0 license. The exact download/license record for these 50 inherited files is absent. | Obtain authoritative clarification or the applicable original license/provenance record; confirm the scope covers this portfolio, GitHub redistribution and preview hosting. Attribution is prepared, but does not itself resolve the conflict. See RIGHTS.md. |
| Public model download / inference release | No release license or verified provenance record for this particular fine-tuned model was supplied. Dataset, pretrained-weight and software rights are distinct. | Owner confirmation of authorship, lawful training/pretrained-weight provenance and applicable release terms. Do not infer either permission or prohibition solely from the dataset license. |
| Live production promotion | Actual Render/Vercel dashboard settings, auto-deploy behavior, resources, request limits, retention and rollback artifact availability were not exported/verified. | Follow DEPLOYMENT.md: record settings and deployment IDs, prevent unintended auto-deploy, verify protected staging after approval, and confirm operational controls before public promotion. Linux compatibility testing reduces this risk but does not verify the managed service. |

The [original provider](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) and [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) are the primary rights sources. No licensing request was sent on the owner's behalf and no blanket project/model license was invented.

## Completed review and targeted fixes

- Separated frontend application dependencies from build/test/dev-server tooling. Moved optional backend training packages out of inference requirements and pinned the seven direct runtime dependencies to tested versions.
- Overrode websocket-driver to **0.8.3**, removing the critical finding and related frame/parser advisories; overrode Underscore to **1.13.8**. No force audit fix or framework migration. All original 59 affected-package entries and every underlying advisory have an exposure assessment in DEPENDENCIES.md.
- Full npm audit now has **55 development-only entries: 0 critical, 12 high, 39 moderate, 4 low**. Production-only npm audit reports **0**. Remaining tooling findings are real build/development risks; static hosting does not execute those Node servers/parsers. This is not a claim that production is vulnerability-free.
- Full installed Windows Python environment audit initially found only old pip advisories; updated pip to **26.3**. Final pip-audit reports **no known vulnerabilities**. Linux verification environment's pip was also updated to 26.3. Installer tools are not application runtime dependencies.
- Confirmed pinned TensorFlow/Keras model compatibility in a clean **Linux amd64/Python 3.12.16** container with read-only source, as well as Windows/Python 3.13.2. Existing runtime.txt still declares 3.12.11; proposed dashboard version change is documented, not applied.
- The private development screenshot shows a correctly classified benign image; publication README now presents text-only evidence. The original false-positive result remains disclosed in text; both image files are withheld from source publication. The screenshot selection was illustrative, not a new evaluation. A browser-only CSS overlay conceals the sample filename; scores and tissue imagery remain authentic.
- Added provider attribution and change notices, a controlled staging/promotion/paired rollback procedure, raw audit reports and privacy-scan evidence.

## Final verification results

| Check | Result |
|---|---|
| Backend regression + real model/API tests, Windows/Python 3.13.2 | **12 passed, 0 skipped**, 12.114 s |
| Same suite, Linux/Python 3.12.16 with freshly installed pinned runtime | **12 passed, 0 skipped**, 7.073 s |
| React tests after dependency fixes | **3 passed**, 1 suite, 25.667 s |
| Production build after fixes | **Passed**, main JavaScript 182.02 kB gzip |
| Patched Faye/WebSocket client/server echo | **Passed**, websocket-driver 0.8.3 |
| CRA dev server startup | **Passed**, loopback port 3001; stopped after review |
| Real browser capture against production build + real API | **Passed**, no page errors; correct example, false positive, outlier warning, monitoring and 390px layout |
| Windows/Linux pip check | **Passed** |
| Python compilation, capture-script syntax and Git whitespace checks | **Passed** |
| Original history | All **33 upstream commits** remain ancestors of this branch |
| Artifacts and historical training | Original model, threshold, historical plots and training scripts have **zero diff** from upstream; historical metric paragraph unchanged from pre-review commit |
| Credential/privacy scan | No credential-pattern findings; see scope below |

Model SHA256 remains `24a1580d650394075e402b6a2458cd8da0c3e1cca79e18414e665a6b1e09ef98`. Original upstream base is `c787f3a4789f5e1efbf81f2e91c750b0f5836cf1`. No model conversion, retraining, performance-metric update or change to production files was performed.

## Privacy and credentials

`python scripts/scan-publication.py` scans current tracked/proposed UTF-8 text files for common credential patterns and personal-path/email candidates, and inspects PNG/JPEG metadata. It found **no credential patterns**. Two candidates were reviewed: a public package-maintainer contact in an inherited npm deprecation notice, and the scanner's own generic path-matching expression. Neither is a user credential or a disclosed local user path.

All 50 sample PNGs have no EXIF fields; they contain technical/color/timestamp metadata. All six publication screenshots have no embedded metadata/EXIF. Visual inspection of the correct and false-positive captures confirmed readable labels and no visible source specimen filename. The source dataset images, code/index and original history still carry specimen-coded names; they are intentionally disclosed as inherited source identifiers, not certified as anonymous. Screenshot redaction is limited to display names, not the repository or model.

This is a focused regex/metadata/visual review, not an exhaustive secret-history scan, binary-model membership audit, OCR audit of every source slide or independent patient re-identification assessment. No new patient uploads or clinical records were used. Raw scan evidence is in publication-scan.json.

## Nonblocking limitations for an authorized research portfolio

Historical validation is image-level, with possible patient overlap and threshold tuning on validation data; no clinically validated performance is claimed. Scores are uncalibrated, the source of outlier reference constants is unverified, and a false positive is explicitly shown. These limit claims rather than invalidate the demonstrated inference engineering.

The 55 unresolved tooling entries, deprecated CRA stack and TestClient deprecation remain follow-up work. Keep development servers private and short-lived; trusted builds must not process attacker-controlled code/config with production secrets. No universal transitive lock, sustained load benchmark or guarantee against unseen vulnerabilities is asserted. SQLite remains local/ephemeral unless configured otherwise; monitoring measures operational summaries, not accuracy.

Once the blocking rights and release-control issues are resolved, the owner can review the local commits and authorize the precise next publication step. Approval to review this branch did not authorize pushing or deployment.
