#!/usr/bin/env python3
"""Standalone Training Integrity & Efficiency Auditor (Anti-Fraud Verifier).
Verifies trainer_state.json, artifact_manifest.json, SHA-256 checksums,
.k3l / .safetensors binary weights, and statistical SGD/AdamW learning dynamics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

K3L_MAGIC = 0x004C334B


def inspect_k3l(path: Path) -> tuple[bool, str]:
    data = path.read_bytes()
    if len(data) < 36:
        return False, f"File too small ({len(data)} bytes)"
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != K3L_MAGIC:
        return False, f"Invalid K3L magic header 0x{magic:08x}"
    rank, layers, experts, dim, hidden, vocab = struct.unpack_from("<6I", data, 8)
    if min(rank, layers, experts, dim, hidden, vocab) <= 0:
        return False, "Zero dimensions declared in K3L header"
    count = min(2048, (len(data) - 36) // 4)
    vals = struct.unpack_from(f"<{count}f", data, 36)
    if any(not math.isfinite(v) for v in vals):
        return False, "NaN or Inf detected in K3L tensor buffer"
    l2 = math.sqrt(sum(v * v for v in vals))
    if l2 < 1e-7:
        return False, "Dummy all-zero tensor weights detected in .k3l"
    return True, f"Verified .k3l weights (rank={rank}, sampled_L2={l2:.3f})"


def inspect_safetensors(path: Path) -> tuple[bool, str]:
    data = path.read_bytes()
    if len(data) < 16:
        return False, "Safetensors file too small"
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    if hdr_len <= 2 or hdr_len > len(data) - 8:
        return False, "Invalid safetensors header length"
    meta = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    keys = [k for k in meta.keys() if k != "__metadata__"]
    lora_keys = [k for k in keys if "lora_" in k.lower()]
    if not keys:
        return False, "Zero tensors in safetensors"
    return True, f"Verified safetensors ({len(keys)} tensors, {len(lora_keys)} LoRA)"


def audit_directory_or_files(
    trainer_state_path: Path | None = None,
    manifest_path: Path | None = None,
    weights_path: Path | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, str]] = []
    losses: list[float] = []
    val_losses: list[float] = []
    grad_norms: list[float] = []

    if trainer_state_path and trainer_state_path.exists():
        ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        hist = ts.get("log_history", ts if isinstance(ts, list) else [])
        for row in hist:
            if not isinstance(row, dict):
                continue
            l = row.get("loss", row.get("train_loss"))
            if isinstance(l, (int, float)):
                losses.append(float(l))
            vl = row.get("eval_loss", row.get("val_loss"))
            if isinstance(vl, (int, float)):
                val_losses.append(float(vl))
            gn = row.get("grad_norm")
            if isinstance(gn, (int, float)):
                grad_norms.append(float(gn))

    if len(losses) < 3:
        checks.append({"id": "metrics", "status": "fail", "detail": f"Only {len(losses)} loss steps (need >=3)"})
    else:
        if any(not math.isfinite(x) or x < 0 for x in losses):
            checks.append({"id": "numeric", "status": "fail", "detail": "NaN/Inf/negative loss detected"})
        else:
            checks.append({"id": "numeric", "status": "pass", "detail": f"{len(losses)} valid finite steps"})
        mean_l = sum(losses) / len(losses)
        var = sum((x - mean_l) ** 2 for x in losses) / len(losses)
        if var < 1e-8 or abs(losses[0] - losses[-1]) < 1e-4:
            checks.append({"id": "frozen", "status": "fail", "detail": "Frozen/unchanged loss across steps"})
        elif len(losses) >= 6:
            d1 = [losses[i] - losses[i - 1] for i in range(1, len(losses))]
            d2 = [abs(d1[i] - d1[i - 1]) for i in range(1, len(d1))]
            if max(d2) < 1e-4:
                checks.append({"id": "synthetic_linear", "status": "fail", "detail": "Suspected fake linear loss curve"})
            else:
                checks.append({"id": "curvature", "status": "pass", "detail": "Non-linear optimization dynamics verified"})

    if val_losses and losses:
        m = min(len(val_losses), len(losses))
        if m >= 3 and all(abs(val_losses[i] - losses[i]) < 1e-6 for i in range(m)):
            checks.append({"id": "leakage", "status": "fail", "detail": "Validation loss identical to train loss"})

    if manifest_path and manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = man.get("artifact_files", {})
        if not files:
            checks.append({"id": "manifest", "status": "fail", "detail": "Empty artifact_files in manifest"})
        else:
            base_dir = manifest_path.parent
            bad_hash = False
            for rel, info in files.items():
                fp = base_dir / rel
                expected = info.get("sha256")
                if fp.exists() and expected:
                    actual = hashlib.sha256(fp.read_bytes()).hexdigest()
                    if actual != expected:
                        bad_hash = True
            if bad_hash:
                checks.append({"id": "checksum", "status": "fail", "detail": "SHA-256 mismatch on disk artifact"})
            else:
                checks.append({"id": "manifest", "status": "pass", "detail": f"Verified {len(files)} file entry(s)"})

    if weights_path and weights_path.exists():
        ok, msg = inspect_k3l(weights_path) if weights_path.suffix == ".k3l" else inspect_safetensors(weights_path)
        checks.append({"id": "binary", "status": "pass" if ok else "fail", "detail": msg})

    fails = sum(1 for c in checks if c["status"] == "fail")
    warns = sum(1 for c in checks if c["status"] == "warn")
    verdict = "REJECTED_SUSPICIOUS_OR_FAKE" if fails > 0 else ("WARNING_LOW_EFFICIENCY" if warns > 0 else "VERIFIED_AUTHENTIC")
    score = max(0, 100 - fails * 35 - warns * 12)
    return {"verdict": verdict, "efficiency_score": score, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Unsloth Cloud Studio Training Integrity & Efficiency Auditor")
    ap.add_argument("--trainer-state", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--weights", type=Path)
    args = ap.parse_args()
    res = audit_directory_or_files(args.trainer_state, args.manifest, args.weights)
    print(json.dumps(res, indent=2))
    return 2 if res["verdict"] == "REJECTED_SUSPICIOUS_OR_FAKE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
