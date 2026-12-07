# Repository integration — 2026-12-07

The active development repository is `upstream-portfolio/`, cloned from `https://github.com/Harrisaint/Cancer-Histology-Detection.git`. The original improved archive remains at `../Cancer-Histology-Detection-main/` and an additional complete backup is at `../archive-backup-20261207/` (including its local Git metadata).

- Upstream base: `c787f3a4789f5e1efbf81f2e91c750b0f5836cf1` (`origin/main`, 33 original commits).
- Development branch: `development/portfolio-readiness`.
- Every tracked file in the imported baseline `5a39f3d` was compared with upstream HEAD, normalizing CRLF/LF. Contents and tracked paths match; there are no upstream-only files or conflicting upstream changes.
- Only the three improvement patches were applied onto the upstream-based branch as new commits. The archive root commit was not imported or merged. `git merge-base --is-ancestor c787f3a HEAD` succeeds.
- The saved model and threshold artifacts are unchanged from upstream and the backup. Model SHA256: `24a1580d650394075e402b6a2458cd8da0c3e1cca79e18414e665a6b1e09ef98`.
- No force-push, push, merge, retraining or production deployment was performed.

The earlier installation attempt ran under restricted network permissions and failed with `WinError 10013`; the Docker fallback also lacked engine access. This session explicitly enables unrestricted filesystem and network access with no approval prompts. Git cloning and dependency downloads now succeed; no additional user approval is needed for local installation under the current permissions.

Transferred patch commits: archive `a83fa02` → upstream-based `57d0afb`; `2d50d73` → `11c7b05`; `a0da867` → `85ab257`. Subsequent verification, screenshots, dependency records and the mobile label fix are additional commits on the same branch.

## Source-publication preparation

`publication/portfolio-source` was created from refreshed `origin/main` at c787f3a. Approved source, tests, dependency fixes and text documentation were transferred as a new snapshot, excluding all six added PNGs at every new commit. It does not descend from `development/portfolio-readiness`, so the development-only image commits cannot be published by pushing this branch. The original 33-commit ancestry is retained; no original public commits were rewritten. See SOURCE_PUBLICATION.md for inventory and verification.
