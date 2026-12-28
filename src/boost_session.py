"""Automated /boost Project Analysis, Static Audit, Testing & Verification Runner."""

import argparse
import ast
from contextlib import closing
from datetime import datetime, timezone
import glob
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}


def _add_finding(
    findings: List[Dict[str, Any]],
    fid: str,
    severity: str,
    category: str,
    file_path: str,
    line: Optional[int],
    message: str,
    recommendation: str = "",
) -> None:
    findings.append(
        {
            "id": fid,
            "severity": severity,
            "category": category,
            "file": file_path,
            "line": line,
            "message": message,
            "recommendation": recommendation,
        }
    )


def _is_sqlite_connect_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "connect":
        if isinstance(func.value, ast.Name) and func.value.id == "sqlite3":
            return True
    if isinstance(func, ast.Name) and func.id == "connect":
        return True
    return False


def _is_closing_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id == "closing":
        return True
    if isinstance(func, ast.Attribute) and func.attr == "closing":
        return True
    return False


def _check_sqlite_ast(tree: ast.AST, rel_path: str, findings: List[Dict[str, Any]]) -> None:
    """Detect `with sqlite3.connect(...)` context managers and unclosed sqlite3.connect() calls."""
    # 1. Check all `with` statements for direct sqlite3.connect(...) without closing(...)
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if _is_sqlite_connect_call(item.context_expr):
                    _add_finding(
                        findings,
                        fid=f"SQLITE_WITH_LEAK_{rel_path}_{node.lineno}",
                        severity="HIGH",
                        category="sqlite_resource_leak",
                        file_path=rel_path,
                        line=node.lineno,
                        message=(
                            "`with sqlite3.connect(...)` commits/rolls back transactions on exit "
                            "but does NOT close the connection on Windows (causing file locks)."
                        ),
                        recommendation="Wrap with `contextlib.closing(sqlite3.connect(...))`.",
                    )

    # 2. Check function scopes for sqlite3.connect(...) calls neither wrapped in closing() nor .close()'d
    scopes: List[ast.AST] = [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    # Also check module-level statements outside functions
    module_top_nodes = [
        n for n in getattr(tree, "body", []) if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if module_top_nodes:
        scopes.append(ast.Module(body=module_top_nodes, type_ignores=[]))

    for scope in scopes:
        # Find parent map within scope to detect `closing(sqlite3.connect(...))`
        parent_map: Dict[int, ast.AST] = {}
        for parent in ast.walk(scope):
            for child in ast.iter_child_nodes(parent):
                parent_map[id(child)] = parent

        has_closing_return = False
        has_close_call = False
        for n in ast.walk(scope):
            if isinstance(n, ast.Return) and n.value is not None and _is_closing_call(n.value):
                has_closing_return = True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "close":
                has_close_call = True

        for n in ast.walk(scope):
            if _is_sqlite_connect_call(n):
                parent = parent_map.get(id(n))
                # Already flagged in step 1 if inside `with sqlite3.connect(...)`
                if isinstance(parent, ast.withitem):
                    continue
                if parent is not None and _is_closing_call(parent):
                    continue
                if has_closing_return or has_close_call:
                    continue
                _add_finding(
                    findings,
                    fid=f"SQLITE_UNCLOSED_{rel_path}_{n.lineno}",
                    severity="HIGH",
                    category="sqlite_resource_leak",
                    file_path=rel_path,
                    line=n.lineno,
                    message="`sqlite3.connect(...)` is neither wrapped in `closing(...)` nor `.close()`'d in its function.",
                    recommendation="Wrap connection in `contextlib.closing(...)` or call `.close()` in `finally:`.",
                )


def _extract_class_methods(py_path: str) -> Dict[str, set]:
    """Parse defined methods on verifier classes from src/ai_verifiers.py."""
    if not os.path.exists(py_path):
        return {}
    with open(py_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=py_path)
    out: Dict[str, set] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            out[node.name] = methods
    return out


def _check_verifier_calls_ast(
    tree: ast.AST,
    rel_path: str,
    class_methods: Dict[str, set],
    findings: List[Dict[str, Any]],
) -> None:
    """Detect invalid SemanticRoadVerifier / DepthSceneVerifier method calls (e.g. infer_mask, is_valid_obstacle)."""
    known_bad_sem = {"infer_mask", "is_valid_obstacle"}
    sem_methods = class_methods.get("SemanticRoadVerifier", {"predict_mask", "verify_box"})
    depth_methods = class_methods.get("DepthSceneVerifier", {"predict_depth_map", "verify_and_calibrate"})

    # Track local variable names assigned SemanticRoadVerifier(...) or DepthSceneVerifier(...)
    sem_vars = {"sem_verifier"}
    depth_vars = {"depth_verifier"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            cls_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    if cls_name == "SemanticRoadVerifier":
                        sem_vars.add(tgt.id)
                    elif cls_name == "DepthSceneVerifier":
                        depth_vars.add(tgt.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            val = node.func.value
            var_name = val.id if isinstance(val, ast.Name) else (val.attr if isinstance(val, ast.Attribute) else "")
            if attr in known_bad_sem:
                _add_finding(
                    findings,
                    fid=f"INVALID_VERIFIER_API_{rel_path}_{node.lineno}_{attr}",
                    severity="CRITICAL",
                    category="invalid_verifier_call",
                    file_path=rel_path,
                    line=node.lineno,
                    message=(
                        f"Calls nonexistent SemanticRoadVerifier method `.{attr}(...)` "
                        f"(valid methods: {sorted(m for m in sem_methods if not m.startswith('_'))})."
                    ),
                    recommendation="Replace `.infer_mask(...)` with `.predict_mask(...)` and `.is_valid_obstacle(...)` with `.verify_box(...)`.",
                )
            elif var_name in sem_vars and not attr.startswith("_") and attr not in sem_methods and attr != "available":
                _add_finding(
                    findings,
                    fid=f"INVALID_SEM_METHOD_{rel_path}_{node.lineno}_{attr}",
                    severity="CRITICAL",
                    category="invalid_verifier_call",
                    file_path=rel_path,
                    line=node.lineno,
                    message=f"Calls unknown method `.{attr}(...)` on SemanticRoadVerifier `{var_name}`.",
                    recommendation=f"Use defined methods: {sorted(sem_methods)}.",
                )
            elif var_name in depth_vars and not attr.startswith("_") and attr not in depth_methods and attr != "available":
                _add_finding(
                    findings,
                    fid=f"INVALID_DEPTH_METHOD_{rel_path}_{node.lineno}_{attr}",
                    severity="CRITICAL",
                    category="invalid_verifier_call",
                    file_path=rel_path,
                    line=node.lineno,
                    message=f"Calls unknown method `.{attr}(...)` on DepthSceneVerifier `{var_name}`.",
                    recommendation=f"Use defined methods: {sorted(depth_methods)}.",
                )


def _extract_python_dict_from_ast(py_path: str, var_name: str) -> Dict[Any, Any]:
    if not os.path.exists(py_path):
        return {}
    with open(py_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=py_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == var_name:
            if node.value is not None:
                return ast.literal_eval(node.value)
    return {}


def _extract_kotlin_maps(kt_path: str) -> Tuple[Dict[int, str], Dict[str, float]]:
    if not os.path.exists(kt_path):
        return {}, {}
    with open(kt_path, "r", encoding="utf-8") as f:
        text = f.read()

    tc_match = re.search(r"TARGET_CLASSES[^=]*=\s*mapOf\s*\((.*?)\)", text, re.DOTALL)
    rh_match = re.search(r"REAL_HEIGHT_METERS[^=]*=\s*mapOf\s*\((.*?)\)", text, re.DOTALL)

    target_classes: Dict[int, str] = {}
    if tc_match:
        for cid, lbl in re.findall(r'(\d+)\s+to\s+"([^"]+)"', tc_match.group(1)):
            target_classes[int(cid)] = lbl

    real_heights: Dict[str, float] = {}
    if rh_match:
        for lbl, val in re.findall(r'"([^"]+)"\s+to\s+([0-9.]+)f?', rh_match.group(1)):
            real_heights[lbl] = float(val)

    return target_classes, real_heights


def run_static_audit(mode: str = "full") -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    py_files = sorted(glob.glob(os.path.join(ROOT_DIR, "src", "*.py")) + glob.glob(os.path.join(ROOT_DIR, "tests", "*.py")))

    # 1. py_compile across src/*.py and tests/*.py
    compiled_count = 0
    for py_path in py_files:
        rel_path = os.path.relpath(py_path, ROOT_DIR).replace("\\", "/")
        try:
            py_compile.compile(py_path, doraise=True)
            compiled_count += 1
        except py_compile.PyCompileError as exc:
            _add_finding(
                findings,
                fid=f"PY_COMPILE_{rel_path}",
                severity="CRITICAL",
                category="syntax_error",
                file_path=rel_path,
                line=None,
                message=f"py_compile failed: {exc}",
            )

    # 2. AST audits (SQLite leaks + Verifier calls)
    class_methods = _extract_class_methods(os.path.join(ROOT_DIR, "src", "ai_verifiers.py"))
    for py_path in py_files:
        rel_path = os.path.relpath(py_path, ROOT_DIR).replace("\\", "/")
        with open(py_path, "r", encoding="utf-8") as f:
            source = f.read()
        try:
            tree = ast.parse(source, filename=py_path)
        except SyntaxError:
            continue
        _check_sqlite_ast(tree, rel_path, findings)
        _check_verifier_calls_ast(tree, rel_path, class_methods, findings)

    # 3. Python vs Android TARGET_CLASSES & REAL_HEIGHT_METERS parity
    py_safety_path = os.path.join(ROOT_DIR, "src", "safety_warning.py")
    kt_models_path = os.path.join(
        ROOT_DIR, "android-app", "app", "src", "main", "java", "com", "adventure", "copilot", "ai", "SafetyModels.kt"
    )
    py_targets = _extract_python_dict_from_ast(py_safety_path, "TARGET_CLASSES")
    py_heights = _extract_python_dict_from_ast(py_safety_path, "REAL_HEIGHT_METERS")
    kt_targets, kt_heights = _extract_kotlin_maps(kt_models_path)

    if py_targets != kt_targets:
        _add_finding(
            findings,
            fid="PARITY_TARGET_CLASSES",
            severity="HIGH",
            category="android_parity",
            file_path="android-app/app/src/main/java/com/adventure/copilot/ai/SafetyModels.kt",
            line=None,
            message=f"TARGET_CLASSES mismatch between Python ({len(py_targets)}) and Android ({len(kt_targets)}).",
            recommendation="Sync TARGET_CLASSES in SafetyModels.kt with src/safety_warning.py.",
        )

    missing_in_kt = sorted(set(py_heights.keys()) - set(kt_heights.keys()))
    mismatched_vals = sorted(
        k for k in set(py_heights.keys()) & set(kt_heights.keys()) if abs(py_heights[k] - kt_heights[k]) > 1e-3
    )
    if missing_in_kt or mismatched_vals:
        _add_finding(
            findings,
            fid="PARITY_REAL_HEIGHT_METERS",
            severity="HIGH",
            category="android_parity",
            file_path="android-app/app/src/main/java/com/adventure/copilot/ai/SafetyModels.kt",
            line=None,
            message=(
                f"REAL_HEIGHT_METERS parity gap: missing in Android={missing_in_kt}, "
                f"value mismatches={mismatched_vals}."
            ),
            recommendation="Add all 21 class height/width priors to SafetyModels.kt / DistanceEstimator.kt.",
        )

    # 4. Architecture / Distance Upgrade / ONNX / Build Script checks
    required_upgrade_files = [
        ("MISSING_DISTANCE_MODELS_PY", "src/distance_models.py", "Implement multi-cue DistanceDiagnosisEngine and KalmanDistanceFilter1D."),
        (
            "MISSING_DISTANCE_ESTIMATOR_KT",
            "android-app/app/src/main/java/com/adventure/copilot/ai/DistanceEstimator.kt",
            "Implement Android DistanceEstimator and DistanceKalmanTracker parity.",
        ),
        ("MISSING_DEPTH_ONNX_MODEL", "models/yolo26n_depth.onnx", "Export yolo26n-depth.pt to models/yolo26n_depth.onnx."),
        (
            "MISSING_ANDROID_DEPTH_ONNX",
            "android-app/app/src/main/assets/yolo26n_depth.onnx",
            "Sync yolo26n_depth.onnx into android-app/app/src/main/assets/.",
        ),
    ]
    for fid, rel, rec in required_upgrade_files:
        full = os.path.join(ROOT_DIR, rel.replace("/", os.sep))
        if not os.path.exists(full) or os.path.getsize(full) == 0:
            _add_finding(
                findings,
                fid=fid,
                severity="HIGH",
                category="missing_upgrade_artifact",
                file_path=rel,
                line=None,
                message=f"Required distance-upgrade artifact missing or empty: {rel}",
                recommendation=rec,
            )

    # Check SafetyAnalyzer integration with verifiers + distance_models
    with open(py_safety_path, "r", encoding="utf-8") as f:
        safety_src = f.read()
    if "cross_class_nms" not in safety_src or "DistanceDiagnosisEngine" not in safety_src:
        _add_finding(
            findings,
            fid="DISCONNECTED_VERIFIERS_SAFETY_ANALYZER",
            severity="HIGH",
            category="architecture_gap",
            file_path="src/safety_warning.py",
            line=None,
            message="SafetyAnalyzer does not integrate cross_class_nms and DistanceDiagnosisEngine (uses legacy single-cue pinhole + per-class NMS).",
            recommendation="Integrate cross_class_nms, DepthSceneVerifier, DistanceDiagnosisEngine, and TemporalBoxTracker in SafetyAnalyzer.",
        )

    # Check spectral_fusion.py integration & spatial matching bug
    spectral_path = os.path.join(ROOT_DIR, "src", "spectral_fusion.py")
    if os.path.exists(spectral_path):
        with open(spectral_path, "r", encoding="utf-8") as f:
            spectral_src = f.read()
        if "yolo26n-depth" not in spectral_src and "distance_models" not in spectral_src:
            _add_finding(
                findings,
                fid="SPECTRAL_UNCALIBRATED_DEPTH",
                severity="HIGH",
                category="distance_model_gap",
                file_path="src/spectral_fusion.py",
                line=74,
                message="MonocularDepthEstimator defaults to uncalibrated MiDaS formula instead of yolo26n-depth / calibrated depth.",
                recommendation="Prefer local yolo26n-depth.pt and online scale-shift calibrated MiDaS via distance_models.py.",
            )
        if "analysis.detections[idx]" in spectral_src:
            _add_finding(
                findings,
                fid="SPECTRAL_RAW_INDEX_TARGET_MATCH",
                severity="HIGH",
                category="sensor_fusion_bug",
                file_path="src/spectral_fusion.py",
                line=281,
                message="_draw_targets_on_bev matches hw_targets to analysis.detections by raw index `idx` instead of spatial (angle_deg, dist_m) cost.",
                recommendation="Match hardware radar targets to vision detections by spatial (angle_deg, dist_m) proximity.",
            )

    # Check YoloOnnxDetector.kt for cross-class NMS & DistanceEstimator
    yolo_kt_path = os.path.join(
        ROOT_DIR, "android-app", "app", "src", "main", "java", "com", "adventure", "copilot", "ai", "YoloOnnxDetector.kt"
    )
    if os.path.exists(yolo_kt_path):
        with open(yolo_kt_path, "r", encoding="utf-8") as f:
            yolo_kt_src = f.read()
        if "DistanceEstimator" not in yolo_kt_src or "yolo26n_depth" not in yolo_kt_src:
            _add_finding(
                findings,
                fid="ANDROID_DETECTOR_LEGACY_DISTANCE",
                severity="HIGH",
                category="android_parity",
                file_path="android-app/app/src/main/java/com/adventure/copilot/ai/YoloOnnxDetector.kt",
                line=None,
                message="YoloOnnxDetector.kt lacks DistanceEstimator / DistanceKalmanTracker, cross-class NMS, and yolo26n_depth.onnx support.",
                recommendation="Integrate DistanceEstimator, cross-class NMS, and un-letterboxed yolo26n_depth.onnx sampling.",
            )

    # Check build_all_apks.ps1 for ASCII subst workaround (required for non-ASCII workspace path)
    build_ps1_path = os.path.join(ROOT_DIR, "build_all_apks.ps1")
    if os.path.exists(build_ps1_path):
        with open(build_ps1_path, "r", encoding="utf-8") as f:
            build_ps1_src = f.read()
        if "subst" not in build_ps1_src.lower():
            _add_finding(
                findings,
                fid="BUILD_APK_NON_ASCII_PATH",
                severity="HIGH",
                category="build_tooling",
                file_path="build_all_apks.ps1",
                line=15,
                message="build_all_apks.ps1 invokes Gradle directly in non-ASCII path without ASCII `subst` drive mapping.",
                recommendation="Add `subst` drive mapping + cleanup in finally block (matching run_all_tests.ps1).",
            )

    # 5. Model existence & loadability check
    model_checks = [
        ("models/adventure_yolov8n.pt", "YOLO detector weights"),
        ("models/pretrained/yolo26n-depth.pt", "YOLO26n metric depth model"),
        ("android-app/app/src/main/assets/yolov8n.onnx", "Android bundled detector ONNX"),
    ]
    checked_models: Dict[str, Any] = {}
    for rel, desc in model_checks:
        full = os.path.join(ROOT_DIR, rel.replace("/", os.sep))
        exists = os.path.exists(full) and os.path.getsize(full) > 0
        size_mb = round(os.path.getsize(full) / (1024 * 1024), 2) if exists else 0.0
        load_ok = exists
        if exists and mode == "full":
            try:
                if rel.endswith(".onnx"):
                    import onnxruntime as ort

                    ort.InferenceSession(full, providers=["CPUExecutionProvider"])
                elif rel.endswith(".pt"):
                    from ultralytics import YOLO

                    YOLO(full)
            except Exception as exc:
                load_ok = False
                _add_finding(
                    findings,
                    fid=f"MODEL_LOAD_FAIL_{rel}",
                    severity="CRITICAL",
                    category="model_integrity",
                    file_path=rel,
                    line=None,
                    message=f"Failed to load {desc} ({rel}): {exc}",
                )
        if not exists:
            _add_finding(
                findings,
                fid=f"MODEL_MISSING_{rel}",
                severity="CRITICAL",
                category="model_integrity",
                file_path=rel,
                line=None,
                message=f"Missing required model file: {rel} ({desc}).",
            )
        checked_models[rel] = {"exists": exists, "size_mb": size_mb, "load_ok": load_ok}

    return {
        "status": "pass" if not any(f["severity"] in ("CRITICAL", "HIGH") for f in findings) else "fail",
        "py_files_compiled": compiled_count,
        "py_files_total": len(py_files),
        "models_checked": checked_models,
        "findings": findings,
    }


def _count_junit_xml_tests(results_dir: str) -> Optional[int]:
    if not os.path.isdir(results_dir):
        return None
    import xml.etree.ElementTree as ET

    total = 0
    found = False
    for xml_path in glob.glob(os.path.join(results_dir, "TEST-*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
            total += int(root.attrib.get("tests", 0))
            found = True
        except Exception:
            continue
    return total if found else None


def _find_free_drive_letter() -> str:
    import ctypes

    bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    used = {chr(ord("A") + i) for i in range(26) if bitmask & (1 << i)}
    for cand in ("Y", "Z", "W", "V", "U", "T", "S"):
        if cand not in used:
            return f"{cand}:"
    raise RuntimeError("No free drive letter available for subst")


def run_tests_pass(skip_android: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    findings: List[Dict[str, Any]] = []
    # Python suite
    t0 = time.perf_counter()
    py_proc = subprocess.run(
        [sys.executable, os.path.join(ROOT_DIR, "tests", "test_adas_pipeline.py")],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    py_sec = round(time.perf_counter() - t0, 2)
    py_out = (py_proc.stdout or "") + "\n" + (py_proc.stderr or "")
    ran_match = re.search(r"Ran\s+(\d+)\s+tests?\s+in", py_out)
    py_count = int(ran_match.group(1)) if ran_match else None
    py_ok = py_proc.returncode == 0
    if not py_ok:
        _add_finding(
            findings,
            fid="PYTHON_TESTS_FAILED",
            severity="CRITICAL",
            category="test_failure",
            file_path="tests/test_adas_pipeline.py",
            line=None,
            message=f"Python test suite failed with exit code {py_proc.returncode}.",
            recommendation="Inspect Python test traceback and fix failing tests.",
        )

    android_res: Dict[str, Any] = {"skipped": skip_android}
    if not skip_android:
        drv = _find_free_drive_letter()
        subprocess.run(["subst", drv, ROOT_DIR], check=True, capture_output=True)
        t1 = time.perf_counter()
        try:
            cmd = [
                "java",
                "-Xmx64m",
                "-Xms64m",
                "-cp",
                r"gradle\wrapper\gradle-wrapper.jar",
                "org.gradle.wrapper.GradleWrapperMain",
                "testDebugUnitTest",
                "testReleaseUnitTest",
                "--console=plain",
            ]
            and_proc = subprocess.run(
                cmd,
                cwd=f"{drv}\\android-app",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            and_sec = round(time.perf_counter() - t1, 2)
            and_out = (and_proc.stdout or "") + "\n" + (and_proc.stderr or "")
            and_ok = and_proc.returncode == 0
            debug_tests = _count_junit_xml_tests(
                os.path.join(ROOT_DIR, "android-app", "app", "build", "test-results", "testDebugUnitTest")
            )
            release_tests = _count_junit_xml_tests(
                os.path.join(ROOT_DIR, "android-app", "app", "build", "test-results", "testReleaseUnitTest")
            )
            if not and_ok:
                _add_finding(
                    findings,
                    fid="ANDROID_TESTS_FAILED",
                    severity="CRITICAL",
                    category="test_failure",
                    file_path="android-app/app/src/test/java/com/adventure/copilot/SafetyAndFusionTest.kt",
                    line=None,
                    message=f"Android Gradle unit tests failed with exit code {and_proc.returncode}.",
                    recommendation="Inspect Gradle test output and fix failing Kotlin tests.",
                )
            android_res = {
                "skipped": False,
                "passed": and_ok,
                "returncode": and_proc.returncode,
                "duration_sec": and_sec,
                "debug_test_count": debug_tests,
                "release_test_count": release_tests,
                "tail": "\n".join(and_out.strip().splitlines()[-20:]),
            }
        finally:
            subprocess.run(["subst", drv, "/d"], capture_output=True)

    tests_ok = py_ok and (skip_android or android_res.get("passed", False))
    return {
        "status": "pass" if tests_ok else "fail",
        "python": {
            "passed": py_ok,
            "returncode": py_proc.returncode,
            "test_count": py_count,
            "duration_sec": py_sec,
            "tail": "\n".join(py_out.strip().splitlines()[-20:]),
        },
        "android": android_res,
    }, findings


def run_distance_benchmark_pass(mode: str = "full") -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    findings: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = os.path.join(tmp_dir, "bench.json")
        cmd = [sys.executable, os.path.join(ROOT_DIR, "src", "distance_benchmark.py"), "--json-out", json_path]
        if mode == "full":
            cmd.append("--real-videos")
        else:
            cmd.append("--quick")

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        duration_sec = round(time.perf_counter() - t0, 2)
        if not os.path.exists(json_path):
            _add_finding(
                findings,
                fid="BENCHMARK_NO_OUTPUT",
                severity="CRITICAL",
                category="benchmark_failure",
                file_path="src/distance_benchmark.py",
                line=None,
                message=f"distance_benchmark.py failed to emit JSON (rc={proc.returncode}).",
            )
            return {"status": "fail", "duration_sec": duration_sec, "returncode": proc.returncode}, findings

        with open(json_path, "r", encoding="utf-8") as f:
            bench = json.load(f)

    bench["duration_sec"] = duration_sec
    bench["returncode"] = proc.returncode

    if not bench.get("has_distance_models", False):
        _add_finding(
            findings,
            fid="BENCHMARK_BASELINE_ONLY",
            severity="HIGH",
            category="distance_accuracy",
            file_path="src/distance_benchmark.py",
            line=None,
            message="Distance benchmark ran in baseline-only mode (src/distance_models.py not implemented yet).",
            recommendation="Implement src/distance_models.py to evaluate calibrated_geometry, yolo26n_depth, midas_calibrated, and hybrid_kalman.",
        )
    elif not bench.get("thresholds_passed", False):
        imp = bench.get("improvements_vs_baseline", {})
        _add_finding(
            findings,
            fid="BENCHMARK_THRESHOLDS_NOT_MET",
            severity="HIGH",
            category="distance_accuracy",
            file_path="src/distance_models.py",
            line=None,
            message=(
                f"hybrid_kalman did not meet targets (>=40% MAE/RMSE, >=35% jitter reduction): "
                f"MAE -{imp.get('mae_reduction_pct')}%, RMSE -{imp.get('rmse_reduction_pct')}%, "
                f"Jitter -{max(imp.get('jitter_mad_reduction_pct', 0), imp.get('jitter_std_reduction_pct', 0))}%."
            ),
        )

    real_diag = bench.get("real_video_diagnostics", {})
    real_sum = real_diag.get("summary", {})
    if real_sum.get("cross_class_duplicates", 0) > 0:
        _add_finding(
            findings,
            fid="REAL_VIDEO_CROSS_CLASS_DUPLICATES",
            severity="HIGH",
            category="duplicate_detections",
            file_path="src/safety_warning.py",
            line=None,
            message=(
                f"Real-video benchmark observed {real_sum['cross_class_duplicates']} cross-class duplicate boxes "
                f"({real_sum.get('duplicate_rate_pct', 0.0):.2f}% rate across {real_sum.get('total_detections', 0)} detections)."
            ),
            recommendation="Enable cross_class_nms in SafetyAnalyzer.",
        )

    return bench, findings


def run_video_smoke_pass(mode: str = "full", skip: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if skip:
        return {"status": "skipped", "skipped": True}, []

    findings: List[Dict[str, Any]] = []
    from safety_warning import SafetyAnalyzer
    from smart_capture import SmartMemoryStore
    from spectral_fusion import SpectralFusionVisualizer

    video_candidates = [
        ("clear_landscape_1795749985973", [
            os.path.join(ROOT_DIR, "1795749985973_280893360134707748_6805271962643469232.mp4"),
        ]),
        ("portrait_turn_1795856273230", [
            os.path.join(ROOT_DIR, "1795856273230_280893360134707748_6805271962643469232.mp4"),
            os.path.join(ROOT_DIR, "New folder", "1795856273230_280893360134707748_6805271962643469232.mp4"),
        ]),
        ("dense_fog_1795749986287", [
            os.path.join(ROOT_DIR, "1795749986287_280893360134707748_6805271962643469232.mp4"),
        ]),
    ]

    selected: List[Tuple[str, str]] = []
    for tag, paths in video_candidates:
        for p in paths:
            if os.path.exists(p):
                selected.append((tag, p))
                break

    if not selected:
        return {"status": "skipped", "skipped": True, "reason": "No sample videos found"}, []

    frames_per_video = 3 if mode == "quick" else 5
    analyzer = SafetyAnalyzer()
    vis = SpectralFusionVisualizer()
    # Keep smoke test offline and fast if MiDaS fallback would take extra time in quick mode
    if mode == "quick" and getattr(vis.depth_estimator, "model", None) is None:
        pass

    per_video: List[Dict[str, Any]] = []
    risk_counts = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
    total_ms = 0.0
    total_frames = 0
    total_memories = 0

    try:
        with tempfile.TemporaryDirectory() as tmp_out:
            store = SmartMemoryStore(output_dir=tmp_out, reset_db=True)
            for tag, vpath in selected:
                cap = cv2.VideoCapture(vpath)
                if not cap.isOpened():
                    _add_finding(
                        findings,
                        fid=f"VIDEO_OPEN_FAIL_{tag}",
                        severity="HIGH",
                        category="video_smoke",
                        file_path=os.path.relpath(vpath, ROOT_DIR),
                        line=None,
                        message=f"Could not open video {tag}.",
                    )
                    continue
                v_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                analyzer.reset_temporal_state()
                store.reset_cooldowns()
                v_risks = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
                v_dets = 0
                v_fogs: List[float] = []
                v_ms = 0.0
                v_mems = 0
                v_sampled = 0

                indices = [int(i * max(1, v_total - 1) / max(1, frames_per_video)) for i in range(frames_per_video)]
                for f_idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    t0 = time.perf_counter()
                    analysis, hud = analyzer.analyze_frame(frame, f_idx, fps)
                    # Share depth map if available to avoid redundant depth pass
                    pre_depth = getattr(analyzer, "last_depth_map", None)
                    try:
                        canvas, targets = vis.render_fusion_frame(
                            frame, hud, analysis, precomputed_depth_map=pre_depth
                        )
                    except TypeError:
                        canvas, targets = vis.render_fusion_frame(frame, hud, analysis)
                    rec = store.evaluate_and_capture(os.path.basename(vpath), frame, hud, analysis)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    if canvas.shape != (720, 1280, 3):
                        raise AssertionError(f"Unexpected spectral canvas shape {canvas.shape}")
                    v_ms += elapsed_ms
                    v_sampled += 1
                    v_risks[analysis.overall_risk] = v_risks.get(analysis.overall_risk, 0) + 1
                    risk_counts[analysis.overall_risk] = risk_counts.get(analysis.overall_risk, 0) + 1
                    v_dets += len(analysis.detections)
                    v_fogs.append(float(analysis.fog_score))
                    if rec is not None:
                        v_mems += 1
                        total_memories += 1
                cap.release()

                avg_v_ms = v_ms / max(v_sampled, 1)
                per_video.append(
                    {
                        "tag": tag,
                        "frames": v_sampled,
                        "detections": v_dets,
                        "risk_counts": v_risks,
                        "avg_fog_score": round(float(np.mean(v_fogs)), 3) if v_fogs else 0.0,
                        "memories_captured": v_mems,
                        "avg_ms": round(avg_v_ms, 1),
                        "fps": round(1000.0 / max(avg_v_ms, 1e-3), 2),
                    }
                )
                total_ms += v_ms
                total_frames += v_sampled
            store.flush()
    except Exception as exc:
        _add_finding(
            findings,
            fid="VIDEO_SMOKE_EXCEPTION",
            severity="CRITICAL",
            category="video_smoke",
            file_path="src/safety_warning.py",
            line=None,
            message=f"End-to-end real-video smoke crashed: {exc}",
        )
        return {"status": "fail", "error": str(exc)}, findings

    avg_ms = total_ms / max(total_frames, 1)
    return {
        "status": "pass" if not any(f["severity"] in ("CRITICAL", "HIGH") for f in findings) else "fail",
        "skipped": False,
        "frames_total": total_frames,
        "memories_captured": total_memories,
        "risk_counts": risk_counts,
        "avg_ms": round(avg_ms, 1),
        "fps": round(1000.0 / max(avg_ms, 1e-3), 2),
        "videos": per_video,
    }, findings


def _render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# `/boost` Session Report: `{report['session_id']}`")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** {report['timestamp_utc']}")
    lines.append(f"- **Mode:** `{report['mode']}`")
    lines.append(f"- **Overall Result:** `{report['overall_status'].upper()}` (exit code `{report['exit_code']}`)")
    lines.append(f"- **Duration:** {report['duration_sec']:.2f}s")
    counts = report["severity_counts"]
    lines.append(
        f"- **Findings:** CRITICAL={counts['CRITICAL']}, HIGH={counts['HIGH']}, "
        f"MEDIUM={counts['MEDIUM']}, LOW={counts['LOW']}"
    )
    lines.append("")

    lines.append("## 1. Audit Findings")
    lines.append("")
    findings = report["findings"]
    if not findings:
        lines.append("No findings detected. All static contracts, tests, benchmarks, and video smoke checks passed.")
    else:
        lines.append("| Severity | ID | File | Message |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for f in findings:
            loc = f"`{f['file']}`" + (f":{f['line']}" if f.get("line") else "")
            msg = str(f["message"]).replace("|", "\\|")
            lines.append(f"| **{f['severity']}** | `{f['id']}` | {loc} | {msg} |")
    lines.append("")

    lines.append("## 2. Pass Summary")
    lines.append("")
    sa = report["passes"]["static_audit"]
    lines.append(f"- **Static Audit:** `{sa['status'].upper()}` (`py_compile`: {sa['py_files_compiled']}/{sa['py_files_total']} files)")
    ts = report["passes"]["tests"]
    py_t = ts["python"]
    and_t = ts["android"]
    and_str = "SKIPPED" if and_t.get("skipped") else ("PASS" if and_t.get("passed") else "FAIL")
    and_counts = ""
    if not and_t.get("skipped") and and_t.get("debug_test_count") is not None:
        and_counts = f" (Debug {and_t.get('debug_test_count')}, Release {and_t.get('release_test_count')})"
    lines.append(
        f"- **Unit & Integration Tests:** `{ts['status'].upper()}` "
        f"(Python: `{'PASS' if py_t['passed'] else 'FAIL'}` {py_t.get('test_count') or '?'} tests in {py_t['duration_sec']}s; "
        f"Android Debug+Release: `{and_str}`{and_counts})"
    )

    db = report["passes"]["distance_benchmark"]
    lines.append(f"- **Distance Benchmark:** `{db.get('status', 'unknown').upper()}` (thresholds_passed=`{db.get('thresholds_passed')}`)")
    if db.get("models"):
        lines.append("")
        lines.append("### 2.1 Synthetic Controlled Perspective Benchmark")
        lines.append("")
        lines.append("| Model | Samples | MAE (m) | RMSE (m) | <= ±15% | Jitter MAD (m) | Jitter STD (m) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mname, m in db["models"].items():
            lines.append(
                f"| `{mname}` | {m['samples']} | {m['mae_m']:.3f} | {m['rmse_m']:.3f} | "
                f"{m['pct_within_15']:.2f}% | {m['jitter_mad_m']:.3f} | {m['jitter_std_m']:.3f} |"
            )
    if db.get("improvements_vs_baseline"):
        imp = db["improvements_vs_baseline"]
        lines.append("")
        lines.append(
            f"- **Improvement (`hybrid_kalman` vs `baseline_pinhole`):** "
            f"MAE **-{imp['mae_reduction_pct']:.2f}%**, "
            f"RMSE **-{imp['rmse_reduction_pct']:.2f}%**, "
            f"Jitter MAD **-{imp['jitter_mad_reduction_pct']:.2f}%**, "
            f"Jitter STD **-{imp['jitter_std_reduction_pct']:.2f}%**"
        )

    real = db.get("real_video_diagnostics")
    if real and real.get("videos"):
        lines.append("")
        lines.append("### 2.2 Real-Video Diagnostic Suite (Non-GT Tam Dao Metrics)")
        lines.append("")
        lines.append("| Video | Resolution | Dets | Cross-Class Dups | Dup Rate | MAD(dD) | <=16m vs YOLO26-Depth MAE | Latency (ms) | FPS |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for vr in real["videos"]:
            nmae = f"{vr['near_range_yolo26_mae_m']:.2f}m" if vr.get("near_range_yolo26_mae_m") is not None else "n/a"
            lines.append(
                f"| `{vr['tag']}` | {vr['resolution']} | {vr['detections']} | {vr['cross_class_duplicates']} | "
                f"{vr['duplicate_rate_pct']:.2f}% | {vr['mad_delta_d_m']:.3f}m | {nmae} | "
                f"{vr['avg_latency_ms']:.1f} | {vr['fps']:.2f} |"
            )

    vs = report["passes"]["video_smoke"]
    lines.append("")
    if vs.get("skipped"):
        lines.append(f"- **Real-Video End-to-End Smoke:** `SKIPPED`")
    else:
        lines.append(
            f"- **Real-Video End-to-End Smoke:** `{vs['status'].upper()}` "
            f"({vs.get('frames_total', 0)} frames, avg {vs.get('avg_ms', 0.0):.1f} ms/frame / {vs.get('fps', 0.0):.2f} FPS, "
            f"memories={vs.get('memories_captured', 0)}, risks={vs.get('risk_counts')})"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run /boost project analysis and verification session")
    parser.add_argument("--session", required=True, help="Session ID (e.g. boost-01-baseline)")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--skip-android", action="store_true", help="Skip Gradle Android unit tests")
    parser.add_argument("--skip-video-smoke", action="store_true", help="Skip real-video smoke pass")
    parser.add_argument("--out-dir", default="outputs/boost_sessions", help="Output directory for session artifacts")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"=== [/boost] Starting session '{args.session}' (mode={args.mode}) ===")

    print("[1/4] Running static & contract audit...")
    static_res = run_static_audit(mode=args.mode)
    all_findings: List[Dict[str, Any]] = list(static_res.get("findings", []))

    print("[2/4] Running unit & integration test suites...")
    tests_res, test_findings = run_tests_pass(skip_android=args.skip_android)
    all_findings.extend(test_findings)

    print("[3/4] Running distance diagnosis accuracy benchmark...")
    bench_res, bench_findings = run_distance_benchmark_pass(mode=args.mode)
    all_findings.extend(bench_findings)

    print("[4/4] Running real-video end-to-end smoke...")
    smoke_res, smoke_findings = run_video_smoke_pass(mode=args.mode, skip=args.skip_video_smoke)
    all_findings.extend(smoke_findings)

    all_findings.sort(key=lambda f: (SEVERITY_ORDER.get(f["severity"], 99), f["id"]))
    sev_counts = {s: sum(1 for f in all_findings if f["severity"] == s) for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}

    blocking = sev_counts["CRITICAL"] + sev_counts["HIGH"]
    tests_ok = tests_res["status"] == "pass"
    bench_ok = bench_res.get("status") == "pass"
    smoke_ok = smoke_res.get("status") in ("pass", "skipped")
    overall_pass = (blocking == 0) and tests_ok and bench_ok and smoke_ok
    exit_code = 0 if overall_pass else 1

    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT_DIR, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_out = os.path.join(out_dir, f"{args.session}.json")
    md_out = os.path.join(out_dir, f"{args.session}.md")

    report = {
        "session_id": args.session,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "overall_status": "pass" if overall_pass else "fail",
        "exit_code": exit_code,
        "duration_sec": round(time.perf_counter() - t_start, 2),
        "severity_counts": sev_counts,
        "findings": all_findings,
        "passes": {
            "static_audit": static_res,
            "tests": tests_res,
            "distance_benchmark": bench_res,
            "video_smoke": smoke_res,
        },
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(_render_markdown(report))

    print(f"\n=== [/boost] Session '{args.session}' complete: {report['overall_status'].upper()} (exit={exit_code}) ===")
    print(f"Findings: CRITICAL={sev_counts['CRITICAL']} HIGH={sev_counts['HIGH']} MEDIUM={sev_counts['MEDIUM']} LOW={sev_counts['LOW']}")
    print(f"Saved JSON: {json_out}")
    print(f"Saved MD  : {md_out}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
