# Dependency security review — 2026-12-07

Before review: **59 affected-package entries** (1 critical, 16 high, 38 moderate, 4 low). After targeted fixes: **55 entries** (0 critical, 12 high, 39 moderate, 4 low), all in the development dependency tree. These counts include aggregate parent packages and are not counts of independent vulnerabilities. `npm audit --omit=dev --json` reports **0 findings**. Neither result proves absence of exploitable vulnerabilities.

## Separation and fixes

`react-scripts`, Playwright and Testing Library are development dependencies. Vercel must install development dependencies during the build (`npm ci --include=dev`), then publish only `build/`; no development Node server belongs in production. Moving a package category does not fix its vulnerabilities.

Targeted overrides: `websocket-driver=0.8.3` and `underscore=1.13.8`. The former is outside SockJS's declared ^0.7.4 range but preserves the modern Faye interface in an actual client/server echo check; upstream 0.8 disables legacy drafts by default and fixes all eight reported driver advisories. Underscore is a patch-level replacement for jsonpath's exact 1.13.6 pin. Frontend tests and build passed. Ordinary `npm audit fix` was tried without force; it did not resolve the legacy parent constraints. No `--force`, react-scripts replacement, major CSS/test tool migration or blanket overrides were used.

Inference requirements are now directly pinned to verified versions; scikit-learn/matplotlib moved to optional `requirements-training.txt`. TensorFlow and Keras versions remain 2.21.0/3.16.0. The full Windows environment initially had 12 audit records (duplicate aliases included), all for pip 24.3.1. Updating the local installer to pip 26.3 removed those findings. Final `pip-audit` reports **no known vulnerabilities** in that installed environment; its JSON includes the audit tool itself. Deployment instructions also upgrade pip. Full environment snapshots are platform records, not universal locks.

## Runtime reachability

The static frontend accepts images and renders scores, but does not run the Node-based parsing, SVG optimization, CSS transformation, test proxy or minifier packages below on requests. Build-time compromise is still relevant: run trusted builds without production secrets and do not process untrusted SVG/CSS/JS configs. The FastAPI runtime decodes untrusted PNG/JPEG through Pillow and executes a fixed, trusted model; it is separately audited and tested. Multipart temporary storage, rate/concurrency limits and monitoring retention still need deployment controls.

## Every underlying advisory in the original report

Each row below maps an original direct advisory to its current status and practical preconditions. Parent-only entries are mapped in the following table.

| Package / severity | Advisory | Status and practical exposure |
|---|---|---|
| @tootallnate/once / low | [@tootallnate/once vulnerable to Incorrect Control Flow Scoping](https://github.com/advisories/GHSA-vpq2-c234-7xj6) | Unresolved, development only. Jest/jsdom HTTP proxy event handling. Requires affected tooling flow; no browser application import or image-input path. Major parent change deferred. |
| glob / moderate | [Glob: Absolute `ignore` pattern silently bypassed when `root`/`cwd` path contains braces](https://github.com/advisories/GHSA-c6wh-w8c3-cv3g) | Unresolved, development only. Build/test globbing: absolute ignore rules can fail when cwd/root contains braces. Current repository path has no braces. Do not rely on glob ignores as a security boundary. |
| nth-check / high | [Inefficient Regular Expression Complexity in nth-check](https://github.com/advisories/GHSA-rp65-9cf3-cjxr) | Unresolved, development only. Build-time SVG/CSS selector regex denial of service with crafted selectors. Only trusted checked-in SVG assets; uploads are PNG/JPEG and are never sent to SVGO. |
| postcss / moderate | [PostCSS line return parsing error](https://github.com/advisories/GHSA-7fh5-64p2-3v2j) | Unresolved, development only. Build-time CSS parsing/stringification or source-map auto-loading. Malicious CSS/maps can cause file reads or unsafe generated HTML; untrusted pull requests must not build with secrets. Legacy PostCSS 7 parent cannot take 8 as a compatible patch. |
| postcss / moderate | [PostCSS has XSS via Unescaped </style> in its CSS Stringify Output](https://github.com/advisories/GHSA-qx2v-qp2m-jg93) | Unresolved, development only. Build-time CSS parsing/stringification or source-map auto-loading. Malicious CSS/maps can cause file reads or unsafe generated HTML; untrusted pull requests must not build with secrets. Legacy PostCSS 7 parent cannot take 8 as a compatible patch. |
| postcss / high | [PostCSS: Arbitrary file read and information disclosure via attacker-controlled sourceMappingURL in CSS comments](https://github.com/advisories/GHSA-6g55-p6wh-862q) | Unresolved, development only. Build-time CSS parsing/stringification or source-map auto-loading. Malicious CSS/maps can cause file reads or unsafe generated HTML; untrusted pull requests must not build with secrets. Legacy PostCSS 7 parent cannot take 8 as a compatible patch. |
| postcss / moderate | [PostCSS: incomplete fix of GHSA-6g55-p6wh-862q — attacker-controlled sourceMappingURL reads arbitrary .map files when `from` is unset](https://github.com/advisories/GHSA-fxqj-rqcc-2cmp) | Unresolved, development only. Build-time CSS parsing/stringification or source-map auto-loading. Malicious CSS/maps can cause file reads or unsafe generated HTML; untrusted pull requests must not build with secrets. Legacy PostCSS 7 parent cannot take 8 as a compatible patch. |
| postcss / high | [PostCSS: Path Traversal in Previous Source Map Auto-Loading (sourceMappingURL) leads to Arbitrary .map File Disclosure](https://github.com/advisories/GHSA-r28c-9q8g-f849) | Unresolved, development only. Build-time CSS parsing/stringification or source-map auto-loading. Malicious CSS/maps can cause file reads or unsafe generated HTML; untrusted pull requests must not build with secrets. Legacy PostCSS 7 parent cannot take 8 as a compatible patch. |
| serialize-javascript / high | [Serialize JavaScript is Vulnerable to RCE via RegExp.flags and Date.prototype.toISOString()](https://github.com/advisories/GHSA-5c6j-r48x-rmvq) | Unresolved, development only. Build minifier serialization of crafted RegExp/Date/function/array-like objects can execute generated code, exhaust CPU or escape script context. No user-supplied JS/config accepted. Major API/module-format replacement deferred. |
| serialize-javascript / moderate | [Serialize JavaScript has CPU Exhaustion Denial of Service via crafted array-like objects](https://github.com/advisories/GHSA-qj8w-gfj5-8c6v) | Unresolved, development only. Build minifier serialization of crafted RegExp/Date/function/array-like objects can execute generated code, exhaust CPU or escape script context. No user-supplied JS/config accepted. Major API/module-format replacement deferred. |
| serialize-javascript / low | [Serialize JavaScript: Cross-site scripting (XSS) via unescaped </script at the end of a serialized function body](https://github.com/advisories/GHSA-m5mm-p8h7-m29v) | Unresolved, development only. Build minifier serialization of crafted RegExp/Date/function/array-like objects can execute generated code, exhaust CPU or escape script context. No user-supplied JS/config accepted. Major API/module-format replacement deferred. |
| svgo / high | [SVGO removeScripts plugin leaves some executable scripts intact](https://github.com/advisories/GHSA-2p49-hgcm-8545) | Unresolved, development only. Build-time SVG sanitizer bypasses, including foreignObject/link variants. Do not treat SVGO as a security sanitizer; no SVG uploads. Legacy SVGO 1 -> 2 is an API/config migration. |
| svgo / moderate | [SVGO: removeScripts incompletely sanitizes executable HTML in SVG foreignObject elements](https://github.com/advisories/GHSA-4vpr-x523-8j87) | Unresolved, development only. Build-time SVG sanitizer bypasses, including foreignObject/link variants. Do not treat SVGO as a security sanitizer; no SVG uploads. Legacy SVGO 1 -> 2 is an API/config migration. |
| svgo / high | [SVGO: removeScripts allows executable links through namespace and control-character bypasses](https://github.com/advisories/GHSA-w27v-7q3p-w38r) | Unresolved, development only. Build-time SVG sanitizer bypasses, including foreignObject/link variants. Do not treat SVGO as a security sanitizer; no SVG uploads. Legacy SVGO 1 -> 2 is an API/config migration. |
| underscore / high | [Underscore has unlimited recursion in _.flatten and _.isEqual, potential for DoS attack](https://github.com/advisories/GHSA-qpx9-hpmf-5gmw) | Resolved by override. Deep recursion in flatten/isEqual can exhaust stack with crafted objects. Used by jsonpath/bfj tooling. Patched from exact-pinned 1.13.6 to 1.13.8 via targeted override. |
| uuid / moderate | [uuid: Missing buffer bounds check in v3/v5/v6 when buf is provided](https://github.com/advisories/GHSA-w5hq-g745-h8pq) | Unresolved, development only. Bounds errors in v3/v5/v6 when caller supplies a buffer. SockJS uses v4 string IDs, not the affected buffer API. Major 8 -> 11 replacement deferred. |
| webpack-dev-middleware / high | [webpack-dev-middleware vulnerable to Path Traversal via non-slash-terminated publicPath](https://github.com/advisories/GHSA-g84c-rxfj-3j2c) | Unresolved, development only. Development-server publicPath traversal can disclose files for affected configurations. Not shipped by Vercel static hosting; keep dev server private and shut down after work. |
| webpack-dev-server / moderate | [webpack-dev-server users' source code may be stolen when they access a malicious web site with non-Chromium based browser](https://github.com/advisories/GHSA-9jgg-88mc-972h) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| webpack-dev-server / moderate | [webpack-dev-server users' source code may be stolen when they access a malicious web site](https://github.com/advisories/GHSA-4v9v-hfq4-rm2v) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| webpack-dev-server / moderate | [webpack-dev-server vulnerable to cross-origin source code exposure on non-HTTPS origins](https://github.com/advisories/GHSA-79cf-xcqc-c78w) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| webpack-dev-server / moderate | [webpack-dev-server vulnerable to HMR WebSocket interception via permissive user proxies](https://github.com/advisories/GHSA-mx8g-39q3-5c79) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| webpack-dev-server / moderate | [webpack-dev-server vulnerable to cross-site request forgery via internal developer endpoints](https://github.com/advisories/GHSA-f5vj-f2hx-8m93) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| webpack-dev-server / moderate | [webpack-dev-server vulnerable to denial of service via a malformed Host or Origin header](https://github.com/advisories/GHSA-m28w-2pqf-7qgj) | Unresolved, development only. Development-only cross-origin source exposure, HMR/proxy interception, internal endpoint CSRF or malformed-header DoS. Loopback is not a complete malicious-webpage defense; trusted local use only. Version 4 -> 5 requires CRA integration changes. |
| websocket-driver / high | [websocket-driver: Denial of service triggered by malformed Sec-WebSocket-Key1 header](https://github.com/advisories/GHSA-c4gv-fww2-jp3r) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / critical | [websocket-driver: Message corruption and denial of service triggered by crafted client message](https://github.com/advisories/GHSA-v36f-rjg3-3v46) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Denial of service triggered by client sending a single pong frame](https://github.com/advisories/GHSA-9g4r-f5gq-qjrr) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Memory exhaustion triggered by buffering of zero-length fragmented frames](https://github.com/advisories/GHSA-7487-9gcw-9w8w) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Memory exhaustion triggered by buffering of data received after socket is closed](https://github.com/advisories/GHSA-v674-7268-hvqh) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Memory exhaustion triggered by small fragment frames holding long-lived references to TCP reads](https://github.com/advisories/GHSA-j7r2-xppq-m353) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Server crash triggered by client sending message data in the same TCP chunk as request headers](https://github.com/advisories/GHSA-mxfr-rg9v-vp3c) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |
| websocket-driver / high | [websocket-driver: Memory exhaustion triggered by client continuing to send message data after the server sent a Close frame](https://github.com/advisories/GHSA-pgmr-8h6h-x8vv) | Resolved by override. Remote malformed/fragmented/legacy WebSocket frames can corrupt messages, crash a server or retain memory. Patched 0.7.5 -> 0.8.3; modern Faye client/server echo and CRA startup verified. No legacy-draft support is required. |

## All original affected-package entries

| Package | Original severity | Current status | Parent reasons |
|---|---|---|---|
| @jest/core | moderate | moderate; dev only | @jest/reporters, @jest/transform, jest-config, jest-resolve-dependencies, jest-runner, jest-runtime, jest-snapshot, rimraf |
| @jest/reporters | moderate | moderate; dev only | @jest/transform, glob |
| @jest/test-sequencer | moderate | moderate; dev only | jest-runtime |
| @jest/transform | moderate | moderate; dev only | babel-plugin-istanbul |
| @svgr/plugin-svgo | high | high; dev only | svgo |
| @svgr/webpack | high | high; dev only | @svgr/plugin-svgo |
| @tootallnate/once | low | low; dev only | GHSA-vpq2-c234-7xj6 |
| @typescript-eslint/eslint-plugin | moderate | moderate; dev only | @typescript-eslint/parser, @typescript-eslint/type-utils, @typescript-eslint/utils, eslint |
| @typescript-eslint/experimental-utils | moderate | moderate; dev only | @typescript-eslint/utils, eslint |
| @typescript-eslint/parser | moderate | moderate; dev only | eslint |
| @typescript-eslint/type-utils | moderate | moderate; dev only | @typescript-eslint/utils |
| @typescript-eslint/utils | moderate | moderate; dev only | eslint |
| babel-jest | moderate | moderate; dev only | @jest/transform, babel-plugin-istanbul |
| babel-plugin-istanbul | moderate | moderate; dev only | test-exclude |
| bfj | high | resolved | jsonpath |
| css-minimizer-webpack-plugin | moderate | moderate; dev only | serialize-javascript |
| css-select | high | high; dev only | nth-check |
| eslint | moderate | moderate; dev only | file-entry-cache |
| eslint-config-react-app | moderate | moderate; dev only | @typescript-eslint/eslint-plugin, @typescript-eslint/parser, eslint, eslint-plugin-flowtype, eslint-plugin-jest, eslint-plugin-testing-library |
| eslint-plugin-flowtype | moderate | moderate; dev only | eslint |
| eslint-plugin-jest | moderate | moderate; dev only | eslint |
| eslint-plugin-testing-library | moderate | moderate; dev only | @typescript-eslint/utils, eslint |
| eslint-webpack-plugin | moderate | moderate; dev only | eslint |
| file-entry-cache | moderate | moderate; dev only | flat-cache |
| flat-cache | moderate | moderate; dev only | rimraf |
| fork-ts-checker-webpack-plugin | moderate | moderate; dev only | glob |
| glob | moderate | moderate; dev only | GHSA-c6wh-w8c3-cv3g |
| http-proxy-agent | low | low; dev only | @tootallnate/once |
| jest | moderate | moderate; dev only | @jest/core, jest-cli |
| jest-circus | moderate | moderate; dev only | jest-runtime, jest-snapshot |
| jest-cli | moderate | moderate; dev only | @jest/core, jest-config |
| jest-config | moderate | moderate; dev only | @jest/test-sequencer, babel-jest, glob, jest-circus, jest-environment-jsdom, jest-jasmine2, jest-runner |
| jest-environment-jsdom | low | low; dev only | jsdom |
| jest-jasmine2 | moderate | moderate; dev only | jest-runtime, jest-snapshot |
| jest-resolve-dependencies | moderate | moderate; dev only | jest-snapshot |
| jest-runner | moderate | moderate; dev only | @jest/transform, jest-environment-jsdom, jest-runtime |
| jest-runtime | moderate | moderate; dev only | @jest/transform, glob, jest-snapshot |
| jest-snapshot | moderate | moderate; dev only | @jest/transform |
| jest-watch-typeahead | moderate | moderate; dev only | jest |
| jsdom | low | low; dev only | http-proxy-agent |
| jsonpath | high | resolved | underscore |
| nth-check | high | high; dev only | GHSA-rp65-9cf3-cjxr |
| postcss | high | high; dev only | GHSA-7fh5-64p2-3v2j, GHSA-qx2v-qp2m-jg93, GHSA-6g55-p6wh-862q, GHSA-fxqj-rqcc-2cmp, GHSA-r28c-9q8g-f849 |
| react-dev-utils | moderate | moderate; dev only | fork-ts-checker-webpack-plugin |
| react-scripts | high | high; dev only | @svgr/webpack, babel-jest, css-minimizer-webpack-plugin, eslint, eslint-config-react-app, eslint-webpack-plugin, jest, jest-watch-typeahead, react-dev-utils, resolve-url-loader, webpack-dev-server, workbox-webpack-plugin |
| resolve-url-loader | moderate | moderate; dev only | postcss |
| rimraf | moderate | moderate; dev only | glob |
| rollup-plugin-terser | high | high; dev only | serialize-javascript |
| serialize-javascript | high | high; dev only | GHSA-5c6j-r48x-rmvq, GHSA-qj8w-gfj5-8c6v, GHSA-m5mm-p8h7-m29v |
| sockjs | high | moderate; dev only | uuid, websocket-driver |
| svgo | high | high; dev only | GHSA-2p49-hgcm-8545, GHSA-4vpr-x523-8j87, GHSA-w27v-7q3p-w38r, css-select |
| test-exclude | moderate | moderate; dev only | glob |
| underscore | high | resolved | GHSA-qpx9-hpmf-5gmw |
| uuid | moderate | moderate; dev only | GHSA-w5hq-g745-h8pq |
| webpack-dev-middleware | high | high; dev only | GHSA-g84c-rxfj-3j2c |
| webpack-dev-server | high | high; dev only | GHSA-9jgg-88mc-972h, GHSA-4v9v-hfq4-rm2v, GHSA-79cf-xcqc-c78w, GHSA-mx8g-39q3-5c79, GHSA-f5vj-f2hx-8m93, GHSA-m28w-2pqf-7qgj, rimraf, sockjs, webpack-dev-middleware |
| websocket-driver | critical | resolved | GHSA-c4gv-fww2-jp3r, GHSA-v36f-rjg3-3v46, GHSA-9g4r-f5gq-qjrr, GHSA-7487-9gcw-9w8w, GHSA-v674-7268-hvqh, GHSA-j7r2-xppq-m353, GHSA-mxfr-rg9v-vp3c, GHSA-pgmr-8h6h-x8vv |
| workbox-build | high | high; dev only | glob, rollup-plugin-terser |
| workbox-webpack-plugin | moderate | moderate; dev only | workbox-build |

## Evidence and sources

- [Original full audit](frontend-audit.json), [final full audit](frontend-audit-final.json), [final production-only audit](frontend-audit-final-production.json).
- [Initial Python audit](backend-audit.json), [final Python audit](backend-audit-final.json).
- [Critical driver advisory](https://github.com/advisories/GHSA-v36f-rjg3-3v46) and [upstream 0.8.3 changelog](https://github.com/faye/websocket-driver-node/blob/main/CHANGELOG.md).
- `node scripts/verify-tooling.cjs`: modern WebSocket echo with the patched driver; this is a compatibility smoke test, not an exhaustive protocol penetration test.

Unresolved tooling findings are nonblocking for a trusted static build under the documented controls, but block any claim of a clean full dependency audit or safe public development-server hosting. Replacing CRA is deferred, not silently represented as completed.
