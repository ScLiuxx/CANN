"""CPU reference for exact signed addition and subtraction of word arrays."""

import numpy as np


def impl(a, b, mode="add"):
    if a.dtype != np.uint32 or b.dtype != np.uint32 or a.ndim != 2 or a.shape != b.shape:
        raise ValueError("expected two uint32 matrices of the same shape")
    batch, words = a.shape
    if not 1 <= batch <= 1048576 or not 1 <= words <= 128 or a.size > 8388608:
        raise ValueError("unsupported input shape")
    if mode not in ("add", "sub"):
        raise ValueError("invalid mode")

    result = np.empty((batch, words + 1), dtype=np.uint32)
    for i, (left, right) in enumerate(zip(a.astype("<u4", copy=False), b.astype("<u4", copy=False))):
        lhs = int.from_bytes(left.tobytes(), "little", signed=True)
        rhs = int.from_bytes(right.tobytes(), "little", signed=True)
        value = lhs + rhs if mode == "add" else lhs - rhs
        encoded = value.to_bytes(4 * (words + 1), "little", signed=True)
        result[i] = np.frombuffer(encoded, dtype="<u4")
    return result
