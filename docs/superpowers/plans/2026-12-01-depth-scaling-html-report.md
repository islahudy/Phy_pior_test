# Depth Scaling HTML Report Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for this local report; preserve existing experiment and documentation work.

**Goal:** Produce an offline Chinese presentation report of the completed depth × data scale experiment.

**Architecture:** A Python builder audits and serializes existing results plus five exact simulator replays. A native HTML template embeds those assets and renders geometry, interfaces, charts and tables without network dependencies.

**Tech Stack:** Existing Python/NumPy/MuJoCo; HTML/CSS/JavaScript; installed Chromium/Playwright for verification.

**Spec:** `docs/superpowers/specs/2026-12-01-depth-scaling-report-design.md`

## Global Constraints

- Only `runs/physical_v2/depth_scaling` results; no new training or frozen-source edits.
- One offline file `docs/depth-scaling-report.html`; all resources embedded.
- Source-authentic geometry and complete state/effect/action definitions; explicit units and ordering.
- Existing user changes are preserved; no automatic commit, publication or deployment.

## Review Focus

- Large episode IDs must remain strings in JavaScript.
- S4 orientation order and world-frame angular velocity must match the source.
- Terminal frame 10 has no next action; do not display a fabricated action.
- Displayed means/SD and chart controls must stay synchronized.
- Offline, mobile and print rendering must preserve access to all five scenes and field definitions.

### Task 1: Build the report and its source data

**Files:** `tools/build_depth_scaling_report.py`, `tools/depth_scaling_report.html`, `docs/depth-scaling-report.html`.

**Interface:** Builder consumes the frozen formal root and template; emits an embedded JSON payload with scenes, schema, exact replay geometry, summary and CSV, plus audit metadata.

- [x] Read formal manifests and validate shape/count/hash consistency.
- [x] Restore five representative training windows and verify all recorded states/effects; serialize IDs as strings.
- [x] Implement offline presentation, schema tables, architecture diagram, controls, numerical charts and data downloads.
- [x] Build the HTML; verify input/output dimensions and exact numerical correspondence to original results.

### Task 2: Validate and document

**Files:** browser check script and screenshots under `runs/physical_v2/depth_scaling_report/`; links in `docs/physical-prior-summary-2026-12-01.md` and `docs/depth-scaling-reproduce.md`.

- [x] Use existing Playwright to inspect desktop and mobile; exercise all scene/depth/size controls, terminal frame, playback and downloads.
- [x] Check print layout, all input schemas, no remote requests, no console errors or document overflow.
- [x] Compare embedded results, copied plots and source hashes; inspect screenshots and fix material defects.
- [x] Perform one independent final review of this report's files, then link the artifact from existing docs.

## Verification outcome

`build_audit.json` records five 11-frame replays with zero state/effect mismatch. Browser verification exercised 30 scene/depth combinations, 90 chart points, exact CSV bytes, standalone SVG labels and sample count, playback and the terminal frame, all five printed schemas, and desktop/mobile layout. No external requests, console errors, or document overflow were observed in Chromium 159.

Independent review found three reporting defects: the constant-feature normalization fallback was omitted, exported SVG lacked visible scene labels/N, and print hid the selected depth. Focused browser checks reproduced all three before correction and passed afterward; the full browser check then passed. The adjacent forced page breaks that isolated the appendix title were corrected in the same print pass. No unresolved material finding remains. Other browser engines were not tested.

Evidence: `runs/physical_v2/depth_scaling_report/build_audit.json`, `browser_checks.json`, `browser_check.log`, screenshots and `print-check.pdf`. Original experiment source hashes and frozen artifacts remain unchanged; no training was launched.

This is a reversible reporting artifact. Follow project guidance with numerical integrity checks and real browser verification rather than rerunning unrelated training tests or creating tests that merely mirror the template. Execution remains in the existing feature workspace to retain local untracked report sources and original run paths.
