---
description: Run automated /boost project analysis, static audit, Python & Android unit tests, distance benchmark, and real-video smoke verification until zero CRITICAL/HIGH findings remain.
---

# `/boost` — Project Analysis, Testing & Verification Workflow

Execute systematic end-to-end verification and root-cause remediation for the Adventure AI Copilot (ADAS) repository.

## Steps

1. **Run a `/boost` audit session**
   - For a full audit (static checks, Python + Android unit tests, synthetic + real-video distance benchmark, real-video smoke test):
     ```powershell
     .\run_boost.ps1 -Session "<session-id>" -Mode "full"
     ```
   - For a rapid iteration check (skips Android Gradle & real-video smoke):
     ```powershell
     .\run_boost.ps1 -Session "<session-id>" -Mode "quick" -SkipAndroid -SkipVideoSmoke
     ```
   - Example session IDs: `boost-01-baseline`, `boost-02-post-upgrade`.

2. **Inspect the generated session report**
   - Open `outputs/boost_sessions/<session-id>.md` (human-readable findings, metrics, and pass/fail breakdown) and `outputs/boost_sessions/<session-id>.json` (machine-readable audit log).
   - Review all findings grouped by severity: `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.

3. **Apply root-cause repairs**
   - Fix every `CRITICAL` and `HIGH` finding at its root cause (never silence checks or patch symptoms):
     - Static/AST contract defects (resource leaks / SQLite `closing(...)`, invalid verifier API calls, Python–Android parity drift, missing ONNX assets, Windows non-ASCII Gradle `subst` issues).
     - Failing Python (`tests/test_adas_pipeline.py`) or Android (`testDebugUnitTest`, `testReleaseUnitTest`) tests.
     - Distance diagnosis accuracy regressions in `src/distance_benchmark.py` (target: `hybrid_kalman` achieves >= 40% MAE/RMSE reduction and >= 35% temporal jitter reduction vs `baseline_pinhole`).
     - Real-video smoke failures or cross-class duplicate regressions.

4. **Re-run `/boost` to verify clean pass**
   - Re-run with a new session ID (e.g., `boost-02-post-upgrade`):
     ```powershell
     .\run_boost.ps1 -Session "boost-02-post-upgrade" -Mode "full"
     ```
   - Confirm exit code is `0` (`0 CRITICAL`, `0 HIGH`, all tests and benchmarks passing) and record before-vs-after evidence in `docs/`.
