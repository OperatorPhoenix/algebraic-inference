"""Self-contained component datasheet helper shim backed by `verification_kernel.certificates.core`."""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Mapping, Sequence

from verification_kernel.certificates.core import Verdict, decide, verify_verdict

SCHEMA = "algebraic-inference-component-datasheet/v1"


def ref_verdict(
    ref_id: str,
    verdict: Verdict,
    *,
    establishes: str = "sufficient",
    role: str = "",
) -> dict[str, Any]:
    v = verify_verdict(verdict)
    return {
        "id": str(ref_id),
        "type": "kernel-verdict",
        "establishes": str(establishes),
        "role": str(role),
        "holds": bool(v.holds),
        "verdict": v.to_dict(),
    }


def ref_record(
    ref_id: str,
    path: str,
    sha256: str,
    *,
    establishes: str = "binding",
    role: str = "",
) -> dict[str, Any]:
    return {
        "id": str(ref_id),
        "type": "record",
        "path": str(path),
        "sha256": str(sha256),
        "establishes": str(establishes),
        "role": str(role),
    }


def entry(**kwargs: Any) -> dict[str, Any]:
    out = {"schema": SCHEMA}
    out.update(kwargs)
    return out


def validate(sheet: Mapping[str, Any], **_kwargs: Any) -> Verdict:
    certs = sheet.get("certificates", ())
    nonclaims = sheet.get("nonclaims", ())
    obs = sheet.get("observable_state", ())
    failed_verdicts = 0
    for c in certs:
        if isinstance(c, Mapping) and c.get("type") == "kernel-verdict":
            v = verify_verdict(c["verdict"])
            if not v.holds and c.get("establishes") != "refutes":
                failed_verdicts += 1
    return decide(
        "datasheet-entry",
        "algebraic-inference:datasheet-validation",
        {
            "certificates": Fraction(len(certs)),
            "observable_rows": Fraction(len(obs)),
            "nonclaims": Fraction(len(nonclaims)),
            "failed_positive_verdicts": Fraction(failed_verdicts),
        },
        [
            ("at least one certificate", "certificates", ">=", 1),
            ("at least one nonclaim", "nonclaims", ">=", 1),
            ("zero failed positive verdicts", "failed_positive_verdicts", "==", 0),
        ],
    )
