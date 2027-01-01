"""Cryptographically Model-Bound Resumable Multi-Chart Readout Atlas (`Requirement #1`).

Wraps `FusedSubspaceChartRouter` with IEEE-754 `binary64` bit-word model binding (`model_sha256`),
canonical checkpoint integrity (`checkpoint_sha256`), deterministic `stop_after_queries` pause,
independent re-verification of every resumed chart & trace entry against `(A, b, queries)`,
strict finite host-logit & margin lower-bound certification (`min_certified_hit_margin_lb`),
and fail-closed refusal (`ValueError`) on any nonfinite input, overflow, weight, query, or checkpoint mutation.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import struct
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .runtime.fused_whole_model_atlas import FusedSubspaceChartRouter

OUT_OF_ATLAS = "OUT_OF_ATLAS"
OUT_OF_CHART = "OUT_OF_CHART"


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _f64_word(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _arr_words(arr: np.ndarray) -> list[int]:
    flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    return [_f64_word(float(v)) for v in flat.tolist()]


def _host_eval(A: np.ndarray, b: np.ndarray, x_c: np.ndarray, std_x: float) -> tuple[np.ndarray, int]:
    _need(bool(np.all(np.isfinite(A))) and bool(np.all(np.isfinite(b))), "Non-finite (A, b) weights")
    _need(bool(np.all(np.isfinite(x_c))), "Non-finite query vector x_c")
    std_f = float(std_x)
    _need(math.isfinite(std_f) and std_f > 0.0, "Query std must be positive finite")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        logits = (A @ x_c) / std_f + b
    _need(bool(np.all(np.isfinite(logits))), "Non-finite host logits (overflow or NaN)")
    winner = int(np.argmax(logits))
    return logits, winner


def _router_try_certify(
    router: FusedSubspaceChartRouter, x_arr: np.ndarray, std_x: float
) -> tuple[bool, int | None, int | None, float | None]:
    if hasattr(router, "try_certify_with_margin_lb"):
        return router.try_certify_with_margin_lb(x_arr, std_x)
    hit, w_hit, cid_hit = router.try_certify(x_arr, std_x)
    return hit, w_hit, cid_hit, None


def atlas_model_digest(
    A: np.ndarray,
    b: np.ndarray,
    queries: Sequence[tuple[np.ndarray, float]],
    *,
    source_id: str = "fused-atlas",
    eps: float = 1e-5,
    top_k_candidates: int = 8,
) -> str:
    """Deterministic IEEE-754 `binary64`-word-bound SHA-256 digest of `(A, b, queries, config)`."""
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    _need(
        A_arr.ndim == 2 and A_arr.shape[0] >= 2 and A_arr.shape[1] >= 1
        and b_arr.ndim == 1 and A_arr.shape[0] == b_arr.shape[0],
        "Incompatible (A, b) shapes",
    )
    _need(bool(np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))), "Non-finite (A, b) weights")
    _need(math.isfinite(float(eps)) and float(eps) >= 0.0, "eps must be finite and >= 0")
    _need(int(top_k_candidates) >= 1, "top_k_candidates must be >= 1")
    q_canon = []
    for x_c, std_x in queries:
        x_arr = np.asarray(x_c, dtype=np.float64)
        _need(x_arr.ndim == 1 and x_arr.shape[0] == A_arr.shape[1] and bool(np.all(np.isfinite(x_arr))), "Invalid query vector")
        std_f = float(std_x)
        _need(math.isfinite(std_f) and std_f > 0.0, "Query std must be positive finite")
        q_canon.append({"x_words": _arr_words(x_arr), "std_word": _f64_word(std_f)})
    body = {
        "source_id": str(source_id),
        "V": int(A_arr.shape[0]),
        "D": int(A_arr.shape[1]),
        "eps_word": _f64_word(float(eps)),
        "top_k_candidates": int(top_k_candidates),
        "A_words": _arr_words(A_arr),
        "b_words": _arr_words(b_arr),
        "queries": q_canon,
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _checkpoint_digest(payload: Mapping[str, Any]) -> str:
    min_lb = payload.get("min_certified_hit_margin_lb")
    body = {
        "source_id": payload.get("source_id"),
        "model_sha256": payload.get("model_sha256"),
        "next_idx": payload.get("next_idx"),
        "status": payload.get("status"),
        "hits": payload.get("hits"),
        "spawns": payload.get("spawns"),
        "silent_errors": payload.get("silent_errors"),
        "min_certified_hit_margin_lb_word": None if min_lb is None else _f64_word(float(min_lb)),
        "charts": payload.get("charts"),
        "trace": payload.get("trace"),
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atlas_result_digest(result: Mapping[str, Any]) -> str:
    min_lb = result.get("min_certified_hit_margin_lb")
    body = {
        "source_id": result["source_id"],
        "model_sha256": result["model_sha256"],
        "n_queries": result["n_queries"],
        "hits": result["hits"],
        "spawns": result["spawns"],
        "silent_errors": result["silent_errors"],
        "final_charts": result["final_charts"],
        "min_certified_hit_margin_lb_word": None if min_lb is None else _f64_word(float(min_lb)),
        "trace": result["trace"],
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _serialize_router_charts(router: FusedSubspaceChartRouter) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ch in router.charts:
        row: dict[str, Any] = {
            "id": int(ch["id"]),
            "w": int(ch["w"]),
            "x_c_words": _arr_words(ch["x_c"]),
            "std_word": _f64_word(float(ch["std"])),
            "margins0_words": _arr_words(ch["margins0"]),
            "hard_rivals": [int(v) for v in ch["hard_rivals"].tolist()],
            "hits": int(ch["hits"]),
        }
        if "m0_err" in ch:
            row["m0_err_words"] = _arr_words(ch["m0_err"])
        out.append(row)
    return out


def _words_to_f64_array(words: Sequence[int], shape: tuple[int, ...]) -> np.ndarray:
    buf = b"".join(struct.pack("<Q", int(w)) for w in words)
    return np.frombuffer(buf, dtype="<f8").copy().reshape(shape)


def _update_min_margin_lb(current: float | None, margin_lb: float | None) -> float | None:
    if margin_lb is None:
        return current
    val = float(margin_lb)
    _need(math.isfinite(val) and val > 0.0, f"Certified CHART_HIT requires finite margin_lb > 0; got {margin_lb!r}")
    if current is None or val < current:
        return val
    return current


def _restore_and_verify_checkpoint(
    A: np.ndarray,
    b: np.ndarray,
    queries: Sequence[tuple[np.ndarray, float]],
    router: FusedSubspaceChartRouter,
    resume: Mapping[str, Any],
    *,
    source_id: str,
    expected_model_sha256: str,
) -> tuple[int, int, int, int, float | None, list[dict[str, Any]]]:
    _need(isinstance(resume, Mapping), "Resume checkpoint must be a mapping")
    _need(resume.get("source_id") == source_id, "Resume source_id mismatch")
    _need(resume.get("model_sha256") == expected_model_sha256, "Resume model_sha256 mismatch")
    _need(
        isinstance(resume.get("checkpoint_sha256"), str)
        and resume.get("checkpoint_sha256") == _checkpoint_digest(resume),
        "Resume checkpoint_sha256 mismatch",
    )
    next_idx = resume.get("next_idx")
    trace = resume.get("trace")
    charts = resume.get("charts")
    _need(type(next_idx) is int and 0 <= next_idx <= len(queries), "Invalid resumed next_idx")
    _need(isinstance(trace, list) and len(trace) == next_idx, "Resumed trace length disagrees with next_idx")
    _need(isinstance(charts, list), "Invalid resumed charts list")

    # Independently re-verify every resumed trace entry & spawned chart against (A, b, queries[:next_idx])!
    hits = 0
    spawns = 0
    min_margin_lb: float | None = None
    for idx in range(next_idx):
        rec = trace[idx]
        _need(isinstance(rec, Mapping) and rec.get("query_idx") == idx, "Corrupted resumed trace entry")
        x_arr = np.asarray(queries[idx][0], dtype=np.float64)
        std_x = float(queries[idx][1])
        logits_h, w_h = _host_eval(A, b, x_arr, std_x)
        hit, w_hit, cid_hit, margin_lb = _router_try_certify(router, x_arr, std_x)
        if hit:
            min_margin_lb = _update_min_margin_lb(min_margin_lb, margin_lb)
            rec_lb = rec.get("margin_lb")
            lb_match = (margin_lb is None and rec_lb is None) or (
                margin_lb is not None and rec_lb is not None and _f64_word(float(rec_lb)) == _f64_word(float(margin_lb))
            )
            _need(
                rec.get("mode") == "CHART_HIT"
                and rec.get("winner") == w_hit
                and rec.get("winner") == w_h
                and rec.get("chart_id") == cid_hit
                and lb_match,
                "Resumed CHART_HIT entry disagrees with re-verified model",
            )
            hits += 1
        else:
            cid_new = router.spawn_chart(x_arr, std_x, logits_h, w_h)
            _need(
                rec.get("mode") == OUT_OF_ATLAS and rec.get("winner") == w_h and rec.get("chart_id") == cid_new,
                "Resumed OUT_OF_ATLAS spawn disagrees with re-verified model",
            )
            spawns += 1

    rebuilt_charts = _serialize_router_charts(router)
    _need(charts == rebuilt_charts, "Resumed chart state disagrees with independently re-verified charts")
    res_min_lb = resume.get("min_certified_hit_margin_lb")
    min_lb_ok = (min_margin_lb is None and res_min_lb is None) or (
        min_margin_lb is not None and res_min_lb is not None and _f64_word(float(res_min_lb)) == _f64_word(min_margin_lb)
    )
    _need(min_lb_ok, "Resumed min_certified_hit_margin_lb disagrees with re-verified execution")
    _need(
        resume.get("hits") == hits and resume.get("spawns") == spawns and resume.get("silent_errors") == 0,
        "Resumed counters disagree with re-verified execution",
    )
    return next_idx, hits, spawns, 0, min_margin_lb, deepcopy(trace)


def compile_fused_chart_atlas_resumable(
    A: np.ndarray,
    b: np.ndarray,
    queries: Sequence[tuple[np.ndarray, float]],
    *,
    source_id: str = "fused-atlas",
    eps: float = 1e-5,
    top_k_candidates: int = 8,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume: Mapping[str, Any] | None = None,
    stop_after_queries: int | None = None,
) -> dict[str, Any]:
    """Run online `FusedSubspaceChartRouter` over `queries` with cryptographically bound checkpoints."""
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if stop_after_queries is not None:
        _need(type(stop_after_queries) is int and stop_after_queries >= 0, "Invalid stop_after_queries")
    model_sha = atlas_model_digest(
        A_arr, b_arr, queries, source_id=source_id, eps=eps, top_k_candidates=top_k_candidates
    )
    router = FusedSubspaceChartRouter(A_arr, b_arr, eps=eps, top_k_candidates=top_k_candidates)
    start_idx = 0
    hits = 0
    spawns = 0
    silent_errors = 0
    min_certified_hit_margin_lb: float | None = None
    trace: list[dict[str, Any]] = []

    if resume is not None:
        start_idx, hits, spawns, silent_errors, min_certified_hit_margin_lb, trace = _restore_and_verify_checkpoint(
            A_arr, b_arr, queries, router, resume, source_id=source_id, expected_model_sha256=model_sha
        )

    def _make_snapshot(next_idx: int, status: str) -> dict[str, Any]:
        snap = {
            "source_id": str(source_id),
            "model_sha256": model_sha,
            "next_idx": int(next_idx),
            "status": str(status),
            "hits": int(hits),
            "spawns": int(spawns),
            "silent_errors": int(silent_errors),
            "min_certified_hit_margin_lb": min_certified_hit_margin_lb,
            "charts": _serialize_router_charts(router),
            "trace": deepcopy(trace),
        }
        snap["checkpoint_sha256"] = _checkpoint_digest(snap)
        return snap

    processed = 0
    for idx in range(start_idx, len(queries)):
        if stop_after_queries is not None and processed >= stop_after_queries:
            if checkpoint is not None:
                checkpoint(_make_snapshot(idx, "UNRESOLVED"))
            raise TimeoutError("Resumable atlas paused at stop_after_queries; no partial result returned")
        x_arr = np.asarray(queries[idx][0], dtype=np.float64)
        std_x = float(queries[idx][1])
        logits_h, w_h = _host_eval(A_arr, b_arr, x_arr, std_x)
        hit, w_hit, cid_hit, margin_lb = _router_try_certify(router, x_arr, std_x)
        if hit:
            hits += 1
            min_certified_hit_margin_lb = _update_min_margin_lb(min_certified_hit_margin_lb, margin_lb)
            pred = int(w_hit)  # type: ignore[arg-type]
            if pred != w_h:
                silent_errors += 1
            trace.append({
                "query_idx": idx,
                "mode": "CHART_HIT",
                "winner": pred,
                "chart_id": int(cid_hit),  # type: ignore[arg-type]
                "margin_lb": float(margin_lb) if margin_lb is not None else None,
            })
        else:
            spawns += 1
            cid_new = router.spawn_chart(x_arr, std_x, logits_h, w_h)
            trace.append({"query_idx": idx, "mode": OUT_OF_ATLAS, "winner": w_h, "chart_id": int(cid_new)})
        processed += 1

    res = {
        "source_id": str(source_id),
        "model_sha256": model_sha,
        "n_queries": len(queries),
        "hits": hits,
        "spawns": spawns,
        "silent_errors": silent_errors,
        "final_charts": len(router.charts),
        "spawns_eq_final_charts": spawns == len(router.charts),
        "min_certified_hit_margin_lb": min_certified_hit_margin_lb,
        "trace": trace,
    }
    res["result_sha256"] = atlas_result_digest(res)
    return res
