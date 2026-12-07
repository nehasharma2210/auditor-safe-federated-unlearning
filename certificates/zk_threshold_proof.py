"""Non-interactive zero-knowledge threshold satisfaction proofs (Pedersen + CDS94).

Implements perfectly hiding Pedersen commitments over NIST P-256 (secp256r1)
paired with 16-bit bit-decomposition Cramer-Damgard-Schoenmakers (1994) 1-out-of-2
Schnorr OR-proofs compiled with domain-separated SHA-256 Fiat-Shamir challenges.

This lets an external auditor verify that committed verification metrics satisfy
public policy bounds:
  - unlearned_global_accuracy >= min_accuracy
  - accuracy_drop <= max_accuracy_drop
  - relative_l2_distance <= max_relative_l2_distance
without learning the underlying scalar values or blinding randomness.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from typing import Any, Dict, Mapping, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from certificates.authentication import public_key_id

# NIST FIPS 186-4 P-256 (secp256r1) prime field and group order
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = P256_P - 3
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

_K1_NUMS = ec.derive_private_key(1, ec.SECP256R1()).public_key().public_numbers()
P256_G: Tuple[int, int] = (_K1_NUMS.x, _K1_NUMS.y)

INFINITY: None = None
Point = Tuple[int, int] | None

SCALE_BP = 10_000  # Quantize scalar metrics to basis points (10^-4)
DROP_OFFSET_BP = 10_000  # Allows negative accuracy drops down to -1.0000
RANGE_BITS = 16
FIAT_SHAMIR_DOMAIN = b"auditor-safe-fl/zk-threshold-p256-cds94/v1\x00"


def _is_on_curve(pt: Point) -> bool:
    if pt is INFINITY:
        return False
    x, y = pt
    if not (0 <= x < P256_P and 0 <= y < P256_P):
        return False
    return (y * y - (x * x * x + P256_A * x + P256_B)) % P256_P == 0


def _point_add(p1: Point, p2: Point) -> Point:
    if p1 is INFINITY:
        return p2
    if p2 is INFINITY:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P256_P == 0:
            return INFINITY
        lam = ((3 * x1 * x1 + P256_A) * pow(2 * y1, P256_P - 2, P256_P)) % P256_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % P256_P, P256_P - 2, P256_P)) % P256_P
    x3 = (lam * lam - x1 - x2) % P256_P
    y3 = (lam * (x1 - x3) - y1) % P256_P
    return (x3, y3)


def _point_neg(pt: Point) -> Point:
    if pt is INFINITY:
        return INFINITY
    return (pt[0], (-pt[1]) % P256_P)


def _jacobian_double(pt: Tuple[int, int, int]) -> Tuple[int, int, int]:
    X1, Y1, Z1 = pt
    if Y1 == 0 or Z1 == 0:
        return (0, 1, 0)
    YSQ = (Y1 * Y1) % P256_P
    S = (4 * X1 * YSQ) % P256_P
    # A = -3 on P-256 => 3*X1^2 + A*Z1^4 = 3*(X1 - Z1^2)*(X1 + Z1^2)
    Z2 = (Z1 * Z1) % P256_P
    M = (3 * (X1 - Z2) * (X1 + Z2)) % P256_P
    X3 = (M * M - 2 * S) % P256_P
    Y3 = (M * (S - X3) - 8 * YSQ * YSQ) % P256_P
    Z3 = (2 * Y1 * Z1) % P256_P
    return (X3, Y3, Z3)


def _jacobian_add(p1: Tuple[int, int, int], p2: Tuple[int, int, int]) -> Tuple[int, int, int]:
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 == 0:
        return p2
    if Z2 == 0:
        return p1
    Z1Z1 = (Z1 * Z1) % P256_P
    Z2Z2 = (Z2 * Z2) % P256_P
    U1 = (X1 * Z2Z2) % P256_P
    U2 = (X2 * Z1Z1) % P256_P
    S1 = (Y1 * Z2 * Z2Z2) % P256_P
    S2 = (Y2 * Z1 * Z1Z1) % P256_P
    if U1 == U2:
        if S1 != S2:
            return (0, 1, 0)
        return _jacobian_double(p1)
    H = (U2 - U1) % P256_P
    I = ((2 * H) * (2 * H)) % P256_P
    J = (H * I) % P256_P
    r = (2 * (S2 - S1)) % P256_P
    V = (U1 * I) % P256_P
    X3 = (r * r - J - 2 * V) % P256_P
    Y3 = (r * (V - X3) - 2 * S1 * J) % P256_P
    Z3 = (((Z1 + Z2) * (Z1 + Z2) - Z1Z1 - Z2Z2) * H) % P256_P
    return (X3, Y3, Z3)


def _from_jacobian(pt: Tuple[int, int, int]) -> Point:
    X, Y, Z = pt
    if Z == 0:
        return INFINITY
    z_inv = pow(Z, P256_P - 2, P256_P)
    z_inv2 = (z_inv * z_inv) % P256_P
    z_inv3 = (z_inv2 * z_inv) % P256_P
    return ((X * z_inv2) % P256_P, (Y * z_inv3) % P256_P)


def _scalar_mult(k: int, pt: Point) -> Point:
    k = k % P256_N
    if k == 0 or pt is INFINITY:
        return INFINITY
    result = (0, 1, 0)
    addend = (pt[0], pt[1], 1)
    while k:
        if k & 1:
            result = _jacobian_add(result, addend)
        addend = _jacobian_double(addend)
        k >>= 1
    return _from_jacobian(result)


def _derive_nothing_up_my_sleeve_h() -> Tuple[int, int]:
    """Deterministically hash-to-curve an independent generator H on P-256."""
    counter = 0
    while True:
        seed = f"auditor-safe-fl/pedersen-generator-H/p256/{counter}".encode("utf-8")
        digest = hashlib.sha256(seed).digest()
        x = int.from_bytes(digest, "big") % P256_P
        rhs = (pow(x, 3, P256_P) + P256_A * x + P256_B) % P256_P
        # Since P256_P == 3 (mod 4), modular square root is rhs^((p+1)//4) mod p
        y = pow(rhs, (P256_P + 1) // 4, P256_P)
        if (y * y) % P256_P == rhs:
            if y % 2 == 1:
                y = P256_P - y
            # Validate point membership using cryptography's curve validator
            ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
            return (x, y)
        counter += 1


P256_H: Tuple[int, int] = _derive_nothing_up_my_sleeve_h()


def encode_point_hex(pt: Point) -> str:
    """Encode an EC point using SEC1 compressed representation (or '00' for inf)."""
    if pt is INFINITY:
        return "00" * 33
    x, y = pt
    prefix = "03" if (y & 1) else "02"
    return f"{prefix}{x:064x}"


def decode_point_hex(hex_str: str) -> Point:
    """Decode and curve-validate a SEC1 compressed P-256 point hex string."""
    if not isinstance(hex_str, str) or len(hex_str) != 66:
        raise ValueError("Invalid compressed EC point length")
    if hex_str == "00" * 33:
        return INFINITY
    prefix = hex_str[:2]
    if prefix not in ("02", "03"):
        raise ValueError("Invalid compressed EC point prefix")
    x = int(hex_str[2:], 16)
    if x >= P256_P:
        raise ValueError("EC point x coordinate out of field")
    rhs = (pow(x, 3, P256_P) + P256_A * x + P256_B) % P256_P
    y = pow(rhs, (P256_P + 1) // 4, P256_P)
    if (y * y) % P256_P != rhs:
        raise ValueError("EC point is not on P-256 curve")
    if (y & 1) != (1 if prefix == "03" else 0):
        y = P256_P - y
    pt = (x, y)
    ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
    return pt


def pedersen_commit(value_int: int, blinding_r: int) -> Point:
    """Compute Pedersen commitment C = value_int * G + blinding_r * H on P-256."""
    return _point_add(_scalar_mult(value_int, P256_G), _scalar_mult(blinding_r, P256_H))


def _fiat_shamir_challenge(*items: str) -> int:
    hasher = hashlib.sha256(FIAT_SHAMIR_DOMAIN)
    for item in items:
        encoded = item.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "big"))
        hasher.update(encoded)
    return int.from_bytes(hasher.digest(), "big") % P256_N


def _prove_bit_cds94(
    bit: int,
    blinding: int,
    bit_index: int,
    commitment_hex: str,
    context_str: str,
) -> Dict[str, str]:
    """CDS94 1-out-of-2 Schnorr OR-proof that C = b*G + r*H has b in {0, 1}."""
    if bit not in (0, 1):
        raise ValueError("bit must be 0 or 1")
    C = decode_point_hex(commitment_hex)
    C_minus_G = _point_add(C, _point_neg(P256_G))

    w = secrets.randbelow(P256_N - 1) + 1
    fake_c = secrets.randbelow(P256_N)
    fake_z = secrets.randbelow(P256_N)

    if bit == 0:
        # Real branch 0: C = r*H; Fake branch 1: C - G = r*H
        A0 = _scalar_mult(w, P256_H)
        A1 = _point_add(_scalar_mult(fake_z, P256_H), _point_neg(_scalar_mult(fake_c, C_minus_G)))
        A0_hex, A1_hex = encode_point_hex(A0), encode_point_hex(A1)
        c_total = _fiat_shamir_challenge(
            context_str, str(bit_index), commitment_hex, A0_hex, A1_hex
        )
        c0 = (c_total - fake_c) % P256_N
        c1 = fake_c
        z0 = (w + c0 * blinding) % P256_N
        z1 = fake_z
    else:
        # Fake branch 0: C = r*H; Real branch 1: C - G = r*H
        A0 = _point_add(_scalar_mult(fake_z, P256_H), _point_neg(_scalar_mult(fake_c, C)))
        A1 = _scalar_mult(w, P256_H)
        A0_hex, A1_hex = encode_point_hex(A0), encode_point_hex(A1)
        c_total = _fiat_shamir_challenge(
            context_str, str(bit_index), commitment_hex, A0_hex, A1_hex
        )
        c0 = fake_c
        c1 = (c_total - fake_c) % P256_N
        z0 = fake_z
        z1 = (w + c1 * blinding) % P256_N

    return {
        "c_hex": commitment_hex,
        "c0": f"{c0:064x}",
        "c1": f"{c1:064x}",
        "z0": f"{z0:064x}",
        "z1": f"{z1:064x}",
    }


def _verify_bit_cds94(
    bit_proof: Mapping[str, Any],
    bit_index: int,
    context_str: str,
) -> Point | None:
    """Verify one CDS94 OR-proof and return the decoded bit commitment if valid."""
    try:
        c_hex = str(bit_proof["c_hex"])
        C = decode_point_hex(c_hex)
        c0 = int(bit_proof["c0"], 16) % P256_N
        c1 = int(bit_proof["c1"], 16) % P256_N
        z0 = int(bit_proof["z0"], 16) % P256_N
        z1 = int(bit_proof["z1"], 16) % P256_N
    except (KeyError, TypeError, ValueError):
        return None

    C_minus_G = _point_add(C, _point_neg(P256_G))
    A0 = _point_add(_scalar_mult(z0, P256_H), _point_neg(_scalar_mult(c0, C)))
    A1 = _point_add(_scalar_mult(z1, P256_H), _point_neg(_scalar_mult(c1, C_minus_G)))
    expected = _fiat_shamir_challenge(
        context_str,
        str(bit_index),
        c_hex,
        encode_point_hex(A0),
        encode_point_hex(A1),
    )
    if (c0 + c1) % P256_N != expected:
        return None
    return C


def prove_nonnegative_16bit(
    value_int: int,
    blinding_r: int,
    *,
    context_str: str,
    num_bits: int = RANGE_BITS,
) -> Dict[str, Any]:
    """Prove 0 <= value_int < 2^num_bits for commitment value_int*G + blinding_r*H."""
    max_val = (1 << num_bits) - 1
    if value_int < 0 or value_int > max_val:
        raise ValueError(
            f"Cannot construct nonnegative {num_bits}-bit proof for out-of-range value {value_int}"
        )

    blinding_r = blinding_r % P256_N
    bit_randoms = [secrets.randbelow(P256_N - 1) + 1 for _ in range(num_bits)]
    # Enforce sum_{j=0}^{B-1} 2^j r_j == blinding_r (mod n) via r_0
    tail_sum = sum((1 << j) * bit_randoms[j] for j in range(1, num_bits)) % P256_N
    bit_randoms[0] = (blinding_r - tail_sum) % P256_N

    bit_proofs = []
    for j in range(num_bits):
        b_j = (value_int >> j) & 1
        c_j = pedersen_commit(b_j, bit_randoms[j])
        bit_proofs.append(
            _prove_bit_cds94(
                b_j,
                bit_randoms[j],
                j,
                encode_point_hex(c_j),
                context_str,
            )
        )

    return {
        "num_bits": num_bits,
        "bit_proofs": bit_proofs,
    }


def verify_nonnegative_16bit(
    target_commitment: Point,
    proof: Mapping[str, Any],
    *,
    context_str: str,
    num_bits: int = RANGE_BITS,
) -> bool:
    """Verify that target_commitment commits to a value in [0, 2^num_bits - 1]."""
    if not isinstance(proof, Mapping) or proof.get("num_bits") != num_bits:
        return False
    bit_proofs = proof.get("bit_proofs")
    if not isinstance(bit_proofs, list) or len(bit_proofs) != num_bits:
        return False

    reconstructed: Point = INFINITY
    for j, bp in enumerate(bit_proofs):
        C_j = _verify_bit_cds94(bp, j, context_str)
        if C_j is None:
            return False
        reconstructed = _point_add(reconstructed, _scalar_mult(1 << j, C_j))

    return encode_point_hex(reconstructed) == encode_point_hex(target_commitment)


def _quantize_bp(val: float, offset: int = 0) -> int:
    return int(round(float(val) * SCALE_BP)) + offset


def prove_threshold_satisfaction(
    metrics: Mapping[str, float],
    thresholds: Mapping[str, float],
    *,
    context_id: str,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """
    Generate Pedersen commitments + 16-bit Fiat-Shamir ZK range proofs for:
      1. unlearned_global_accuracy >= min_accuracy
      2. accuracy_drop <= max_accuracy_drop
      3. relative_l2_distance <= max_relative_l2_distance

    Returns (public_zk_bundle, secret_blindings).
    """
    acc_bp = _quantize_bp(metrics["unlearned_global_accuracy"])
    min_acc_bp = _quantize_bp(thresholds["min_accuracy"])
    acc_slack = acc_bp - min_acc_bp

    drop_shifted_bp = _quantize_bp(metrics["accuracy_drop"], offset=DROP_OFFSET_BP)
    max_drop_shifted_bp = _quantize_bp(thresholds["max_accuracy_drop"], offset=DROP_OFFSET_BP)
    drop_slack = max_drop_shifted_bp - drop_shifted_bp

    l2_bp = _quantize_bp(metrics["relative_l2_distance"])
    max_l2_bp = _quantize_bp(thresholds["max_relative_l2_distance"])
    l2_slack = max_l2_bp - l2_bp

    r_acc = secrets.randbelow(P256_N - 1) + 1
    r_drop = secrets.randbelow(P256_N - 1) + 1
    r_l2 = secrets.randbelow(P256_N - 1) + 1

    C_acc = pedersen_commit(acc_bp, r_acc)
    C_drop = pedersen_commit(drop_shifted_bp, r_drop)
    C_l2 = pedersen_commit(l2_bp, r_l2)

    bundle = {
        "schema_version": "zkp-threshold-v1",
        "curve": "NIST-P256",
        "scale_bp": SCALE_BP,
        "drop_offset_bp": DROP_OFFSET_BP,
        "range_bits": RANGE_BITS,
        "context_id": context_id,
        "commitments": {
            "unlearned_global_accuracy": encode_point_hex(C_acc),
            "accuracy_drop_shifted": encode_point_hex(C_drop),
            "relative_l2_distance": encode_point_hex(C_l2),
        },
        "proofs": {
            "min_accuracy": prove_nonnegative_16bit(
                acc_slack, r_acc, context_str=f"{context_id}:min_accuracy"
            ),
            "max_accuracy_drop": prove_nonnegative_16bit(
                drop_slack, (-r_drop) % P256_N, context_str=f"{context_id}:max_accuracy_drop"
            ),
            "max_relative_l2_distance": prove_nonnegative_16bit(
                l2_slack, (-r_l2) % P256_N, context_str=f"{context_id}:max_relative_l2_distance"
            ),
        },
    }
    blindings = {
        "unlearned_global_accuracy_r": r_acc,
        "accuracy_drop_shifted_r": r_drop,
        "relative_l2_distance_r": r_l2,
    }
    return bundle, blindings


def verify_threshold_satisfaction(
    zk_bundle: Mapping[str, Any],
    thresholds: Mapping[str, float],
    *,
    context_id: str | None = None,
) -> Dict[str, Any]:
    """
    Publicly verify all three zero-knowledge policy proofs without opening
    the hidden scalar metrics or blinding factors.
    """
    if not isinstance(zk_bundle, Mapping):
        return {"verified": False, "reason": "zk_bundle must be a mapping"}
    if zk_bundle.get("schema_version") != "zkp-threshold-v1":
        return {"verified": False, "reason": "Unsupported ZKP schema version"}

    bundle_ctx = str(zk_bundle.get("context_id", ""))
    if context_id is not None and bundle_ctx != context_id:
        return {"verified": False, "reason": "ZKP context_id mismatch"}

    try:
        commitments = zk_bundle["commitments"]
        proofs = zk_bundle["proofs"]
        C_acc = decode_point_hex(commitments["unlearned_global_accuracy"])
        C_drop = decode_point_hex(commitments["accuracy_drop_shifted"])
        C_l2 = decode_point_hex(commitments["relative_l2_distance"])
    except (KeyError, TypeError, ValueError) as exc:
        return {"verified": False, "reason": f"Malformed commitments: {exc}"}

    min_acc_bp = _quantize_bp(thresholds["min_accuracy"])
    max_drop_shifted_bp = _quantize_bp(thresholds["max_accuracy_drop"], offset=DROP_OFFSET_BP)
    max_l2_bp = _quantize_bp(thresholds["max_relative_l2_distance"])

    # Homomorphic shift:
    #   C_acc_slack  = C_acc - min_acc_bp * G        = (acc - min_acc) * G + r_acc * H
    #   C_drop_slack = max_drop_bp * G - C_drop      = (max_drop - drop) * G - r_drop * H
    #   C_l2_slack   = max_l2_bp * G - C_l2          = (max_l2 - l2) * G - r_l2 * H
    C_acc_slack = _point_add(C_acc, _point_neg(_scalar_mult(min_acc_bp, P256_G)))
    C_drop_slack = _point_add(_scalar_mult(max_drop_shifted_bp, P256_G), _point_neg(C_drop))
    C_l2_slack = _point_add(_scalar_mult(max_l2_bp, P256_G), _point_neg(C_l2))

    checks = {
        "min_accuracy": verify_nonnegative_16bit(
            C_acc_slack, proofs.get("min_accuracy"), context_str=f"{bundle_ctx}:min_accuracy"
        ),
        "max_accuracy_drop": verify_nonnegative_16bit(
            C_drop_slack,
            proofs.get("max_accuracy_drop"),
            context_str=f"{bundle_ctx}:max_accuracy_drop",
        ),
        "max_relative_l2_distance": verify_nonnegative_16bit(
            C_l2_slack,
            proofs.get("max_relative_l2_distance"),
            context_str=f"{bundle_ctx}:max_relative_l2_distance",
        ),
    }
    return {
        "verified": all(checks.values()),
        "checks": checks,
    }


EVALUATION_ATTESTATION_DOMAIN = b"auditor-safe-fl/zk-eval-attestation/v1\x00"


def _eval_attestation_bytes(payload: Mapping[str, Any]) -> bytes:
    return EVALUATION_ATTESTATION_DOMAIN + json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def create_authenticated_evaluation_zkp(
    metrics: Mapping[str, float],
    thresholds: Mapping[str, float],
    *,
    context_id: str,
    evaluator_private_key: Ed25519PrivateKey,
    original_model_hash: str,
    unlearned_model_hash: str,
    reference_model_hash: str,
    eval_dataset_sha256: str,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """
    Bind Pedersen metric commitments directly to an Ed25519-authenticated
    evaluation process over exact model/dataset digests, then prove policy
    satisfaction in zero knowledge anchored to that signed attestation.
    """
    acc_bp = _quantize_bp(metrics["unlearned_global_accuracy"])
    drop_shifted_bp = _quantize_bp(metrics["accuracy_drop"], offset=DROP_OFFSET_BP)
    l2_bp = _quantize_bp(metrics["relative_l2_distance"])

    r_acc = secrets.randbelow(P256_N - 1) + 1
    r_drop = secrets.randbelow(P256_N - 1) + 1
    r_l2 = secrets.randbelow(P256_N - 1) + 1

    commitments = {
        "unlearned_global_accuracy": encode_point_hex(pedersen_commit(acc_bp, r_acc)),
        "accuracy_drop_shifted": encode_point_hex(pedersen_commit(drop_shifted_bp, r_drop)),
        "relative_l2_distance": encode_point_hex(pedersen_commit(l2_bp, r_l2)),
    }
    attestation_payload = {
        "schema_version": "zkp-eval-attestation-v1",
        "context_id": context_id,
        "original_model_hash": original_model_hash,
        "unlearned_model_hash": unlearned_model_hash,
        "reference_model_hash": reference_model_hash,
        "eval_dataset_sha256": eval_dataset_sha256,
        "commitments": commitments,
        "evaluator_key_id": public_key_id(evaluator_private_key.public_key()),
    }
    att_bytes = _eval_attestation_bytes(attestation_payload)
    att_sig_b64 = base64.b64encode(evaluator_private_key.sign(att_bytes)).decode("ascii")
    attestation = {**attestation_payload, "signature_b64": att_sig_b64}
    att_digest = hashlib.sha256(
        json.dumps(attestation, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    bound_ctx = f"{context_id}:{att_digest}"
    min_acc_bp = _quantize_bp(thresholds["min_accuracy"])
    max_drop_shifted_bp = _quantize_bp(thresholds["max_accuracy_drop"], offset=DROP_OFFSET_BP)
    max_l2_bp = _quantize_bp(thresholds["max_relative_l2_distance"])

    zk_bundle = {
        "schema_version": "zkp-threshold-v1",
        "curve": "NIST-P256",
        "scale_bp": SCALE_BP,
        "drop_offset_bp": DROP_OFFSET_BP,
        "range_bits": RANGE_BITS,
        "context_id": bound_ctx,
        "commitments": commitments,
        "proofs": {
            "min_accuracy": prove_nonnegative_16bit(
                acc_bp - min_acc_bp, r_acc, context_str=f"{bound_ctx}:min_accuracy"
            ),
            "max_accuracy_drop": prove_nonnegative_16bit(
                max_drop_shifted_bp - drop_shifted_bp,
                (-r_drop) % P256_N,
                context_str=f"{bound_ctx}:max_accuracy_drop",
            ),
            "max_relative_l2_distance": prove_nonnegative_16bit(
                max_l2_bp - l2_bp,
                (-r_l2) % P256_N,
                context_str=f"{bound_ctx}:max_relative_l2_distance",
            ),
        },
    }
    return {
        "schema_version": "zkp-authenticated-v1",
        "evaluation_attestation": attestation,
        "attestation_sha256": att_digest,
        "zk_bundle": zk_bundle,
    }, {
        "unlearned_global_accuracy_r": r_acc,
        "accuracy_drop_shifted_r": r_drop,
        "relative_l2_distance_r": r_l2,
    }


def verify_authenticated_evaluation_zkp(
    auth_zk_bundle: Mapping[str, Any],
    thresholds: Mapping[str, float],
    evaluator_public_key: Ed25519PublicKey,
    *,
    expected_context_id: str | None = None,
    expected_original_model_hash: str | None = None,
    expected_unlearned_model_hash: str | None = None,
    expected_reference_model_hash: str | None = None,
    expected_eval_dataset_sha256: str | None = None,
) -> Dict[str, Any]:
    """
    Verify (1) Ed25519 attestation binding model/dataset digests to Pedersen
    commitments, (2) exact commitment equality, and (3) 16-bit CDS94 ZK range proofs.
    """
    if not isinstance(auth_zk_bundle, Mapping):
        return {"verified": False, "reason": "auth_zk_bundle must be a mapping"}
    attestation = auth_zk_bundle.get("evaluation_attestation")
    zk_bundle = auth_zk_bundle.get("zk_bundle")
    if not isinstance(attestation, Mapping) or not isinstance(zk_bundle, Mapping):
        return {"verified": False, "reason": "Missing evaluation_attestation or zk_bundle"}

    if attestation.get("evaluator_key_id") != public_key_id(evaluator_public_key):
        return {"verified": False, "reason": "Evaluator key ID mismatch"}

    try:
        sig = base64.b64decode(attestation["signature_b64"], validate=True)
        unsigned = {k: v for k, v in attestation.items() if k != "signature_b64"}
        evaluator_public_key.verify(sig, _eval_attestation_bytes(unsigned))
    except (KeyError, TypeError, ValueError, InvalidSignature):
        return {"verified": False, "reason": "Invalid evaluator attestation signature"}

    att_digest = hashlib.sha256(
        json.dumps(dict(attestation), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if auth_zk_bundle.get("attestation_sha256") != att_digest:
        return {"verified": False, "reason": "Attestation digest mismatch"}

    checks_meta = [
        (expected_context_id, attestation.get("context_id"), "context_id"),
        (expected_original_model_hash, attestation.get("original_model_hash"), "original_model_hash"),
        (expected_unlearned_model_hash, attestation.get("unlearned_model_hash"), "unlearned_model_hash"),
        (expected_reference_model_hash, attestation.get("reference_model_hash"), "reference_model_hash"),
        (expected_eval_dataset_sha256, attestation.get("eval_dataset_sha256"), "eval_dataset_sha256"),
    ]
    for exp, got, name in checks_meta:
        if exp is not None and got != exp:
            return {"verified": False, "reason": f"Authenticated binding mismatch: {name}"}

    if zk_bundle.get("commitments") != attestation.get("commitments"):
        return {"verified": False, "reason": "ZKP commitments do not match attested commitments"}

    bound_ctx = f"{attestation['context_id']}:{att_digest}"
    zk_res = verify_threshold_satisfaction(zk_bundle, thresholds, context_id=bound_ctx)
    return {
        "verified": bool(zk_res.get("verified")),
        "attestation_verified": True,
        "checks": zk_res.get("checks", {}),
        "reason": zk_res.get("reason", "ok" if zk_res.get("verified") else "ZKP check failed"),
    }
