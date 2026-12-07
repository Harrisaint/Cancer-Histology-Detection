# Source-publication proposal — 2026-12-07

## Prepared branch and scope

**Prepared locally, not pushed:** `publication/portfolio-source`, based directly on refreshed upstream `main` at `c787f3a4789f5e1efbf81f2e91c750b0f5836cf1` (33 commits). The complete verified development branch remains unchanged at `development/portfolio-readiness` / `8665644`.

This new branch transfers the final approved source snapshot, tests, dependency fixes, architecture diagram and evaluation/security documentation. It does not descend from the development commits that added screenshots. A later deletion on the development branch would leave the screenshots in the pushed ancestry; that approach was deliberately avoided. This creates new local publication commits without rewriting or combining original histories.

All new/modified files in every proposed new commit must be UTF-8 text. `scripts/verify-publication.py` checks this, the 33 original ancestors, protected upstream assets and the publication branch. The new branch has no upstream tracking target until an approved explicit push.

## Material inventory against upstream main

| Material | Development changes | Publication disposition |
|---|---|---|
| `holdout_test_set/` (50 original sample PNGs) | None | Preserved exactly as upstream; no new or modified samples |
| `backend/breakhis_mobilenet_improved_model.keras` | None | Original bytes preserved; no new model artifact |
| Threshold, historical plots and training scripts | None | Preserved; historical metrics unchanged |
| `docs/screenshots/prediction.png` | Added; real correctly classified tissue-image example | Excluded from every proposed new commit |
| `docs/screenshots/false-positive.png` | Added; real tissue-image false positive | Excluded; result remains disclosed in text |
| `docs/screenshots/desktop.png` | Added; initial UI and historical plots | Conservatively excluded |
| `docs/screenshots/mobile.png` | Added; synthetic input UI and historical plots | Conservatively excluded |
| `docs/screenshots/outlier.png` | Added; synthetic white input UI and historical plots | Conservatively excluded |
| `docs/screenshots/monitoring.png` | Added; numerical monitoring crop with no tissue image | Also excluded for a consistent text-only publication change |
| `docs/screenshots/browser-verification.json` | Added; labels, numerical scores, monitoring and capture notes | Retained as text evidence, with no image bytes or specimen filenames |
| Mermaid architecture diagram | Added inside README | Retained; source-native diagram contains no dataset imagery |

README has no new screenshot image references. The capture helper remains available for local reproduction; generated PNGs and new `.keras` files are ignored by default. The original tracked model remains tracked.

**Important inherited scope:** preserving the 33 original commits necessarily preserves their original images/model. No claim is made that their unresolved rights are cured by this branch. This proposal adds no new affected image/model binaries to the original public repository; it is not a rights-cleared archive for copying the full history into a new repository. See RIGHTS.md. Original history and the complete private development result remain available locally.

## Deployment-trigger determination

Actual Vercel/Render project settings remain **unverified**, not assumed safe. No hosting accounts are connected and no project-settings export is available. Standard hosting CLI commands and standard token environment variables were not present; private credential stores were not searched or exposed. Vercel and Render integrations were discovered as available but not connected. No settings were changed and no deploy hook was called.

- [Vercel's Git integration](https://vercel.com/docs/git) normally creates previews on branch pushes and PRs. A development/source branch name is not a deployment guard. [git.deploymentEnabled](https://vercel.com/docs/project-configuration/git-configuration) defaults to true for unspecified branches. No branch-blocking Vercel config is present in this repository; adding one without checking the actual project root/integration would not establish complete protection.
- [Render auto-deploy](https://render.com/docs/deploys) acts on its configured linked branch. The actual linked branch and auto-deploy mode are unknown. [Service previews](https://render.com/docs/service-previews) and [Blueprint preview environments](https://render.com/docs/preview-environments) can also deploy on PR creation/updates. Preview instances can inherit production environment settings.
- There are no tracked GitHub Actions workflows in upstream main or this proposal. This does not rule out external apps, repository webhooks or account-level automation.

Therefore neither a push nor a PR into the existing integrated repository is currently certified deployment-free. A dry-run push checks Git transport/ref behavior; it does not prove hosting behavior. No PR is needed to give recruiters a branch link.

## Safest publication method and manual gates

Use the **existing repository**, publish only this branch, and give recruiters its direct branch URL. Keep `main` and production deployments unchanged. This avoids creating a new public copy of the unresolved inherited assets and preserves the original history in place.

Before running the push command below, the owner must confirm these provider-side gates through connected read-only inspection or dashboard review:

1. Inventory every Vercel project and Render service/Blueprint connected to this repository, including preview environments, branch watches and deployment webhooks. Record settings privately without committing secrets.
2. In Vercel, establish an explicit no-deployment rule for `publication/portfolio-source` and verify it for every linked project/root, **or temporarily disconnect this repository's Git integration**. The latter is the most conservative option when branch settings are uncertain. Do not confuse disabled notifications with disabled deployment.
3. In Render, set automatic deployments Off for the affected services and disable automatic PR/service/Blueprint previews; inspect any custom deploy-hook automation. Do not open a PR as a substitute for these controls.
4. Confirm no other installed integration or webhook deploys this branch. Obtain approval for the exact one-branch publication push. This review has not changed those settings or authorized a production rollout.

These gates, not commit messages or branch naming, provide the release boundary. Keep a record of the original provider settings and restore them later only after a separate deployment decision.

## Exact proposed commands — not executed here

Run the read-only preflight from PowerShell, starting in the outer workspace directory that contains `upstream-portfolio`:

```powershell
Set-Location .\upstream-portfolio
git switch publication/portfolio-source
git fetch origin main
git status --short
C:/tmp/chd-venv-20261207/Scripts/python.exe scripts/verify-publication.py
git log --oneline origin/main..publication/portfolio-source
git diff --stat origin/main...publication/portfolio-source
git diff --check origin/main...publication/portfolio-source
git ls-remote --heads origin refs/heads/publication/portfolio-source
```

Stop if the guard fails, upstream changed, the tree is dirty, or a remote branch with this name has unexpected contents. The explicit refspec below creates/updates only the reviewed branch and uses normal non-force protection.

**Only after the provider gates and explicit push approval:**

```powershell
git -c push.followTags=false push --no-follow-tags --set-upstream origin refs/heads/publication/portfolio-source:refs/heads/publication/portfolio-source
```

This command is conditional, not executed, and not a guarantee that hosting has been disabled. Do not push all branches or tags: the development branch contains the withheld PNGs. No merge, force-push, PR creation, release creation or deployment command is part of this proposal.

After an approved successful push, the recruiter link is:

`https://github.com/Harrisaint/Cancer-Histology-Detection/tree/publication/portfolio-source`

Review the branch README and commit diff on GitHub, and check provider activity to confirm no build/deploy occurred. The currently deployed demo remains an older revision and must not be represented as demonstrating these source changes.

## Verification of this proposal

Application logic, tests and dependency versions match the fully verified development branch. Nonfunctional line-ending cleanup in inference.py and a surplus final blank line in Monitoring.js makes the complete publication diff pass whitespace checks. Source-publication reruns on Windows/Python 3.13.2 passed **12 backend tests, zero skips, 13.032 s**, including actual model loading and API/direct inference parity. The frontend rerun passed **3 tests, one suite, 27.077 s**; production build passed (main JS 182.02 kB gzip). Patched WebSocket echo, pip check and compilation/syntax checks passed. Linux/Python 3.12.16 had already passed all 12 tests with this identical backend source and pinned runtime.

Fresh full npm audit: **55 development-only affected-package entries** (0 critical, 12 high, 39 moderate, 4 low). Production-only npm audit: **0 findings**. Full Python environment audit: **no known vulnerabilities**. Neither result guarantees absence of vulnerabilities. Per-advisory exposure, targeted fixes and unresolved tooling risks remain in DEPENDENCIES.md.

Credential scan: no credential-pattern findings. The two reviewed candidates are a public npm maintainer contact and the scanner's own generic user-path pattern. The current proposal has no screenshot metadata because no screenshot files are tracked; inherited sample metadata and specimen-coded filenames are unchanged. Text evidence has no new clinical records or patient-upload content. This is a focused current-file scan, not an exhaustive original-history/binary-model privacy audit.

## Remaining blockers and limitations

- **Push blocker:** actual hosting/integration behavior and provider-side gates are not verified; explicit approval for publication push is still required. Connect the available hosting integrations for read-only inspection or review the dashboards before acting.
- **Separate release blocker:** inherited dataset/model rights remain unresolved; no new media or model distribution, live redeployment or clean-rights claim is authorized. The original repository already contains those assets; the new diff does not add copies.
- **Nonblocking for reviewed source visibility:** documented development-tooling advisories, patient-overlap/validation limitations, uncalibrated scores, heuristic outlier provenance and target-host operational review. These limit the claims recruiters should see and remain clearly disclosed.

No remote branch, PR, deployment, merge, tag or public-history rewrite was created by this preparation.
