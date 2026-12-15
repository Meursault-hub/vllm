# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run directly against an installed wheel, independently of vLLM."""

import hashlib
from pathlib import Path

import vllm_verified_batch as native


def main():
    core = Path(__file__).with_name("batch.rs")
    assert hashlib.sha256(core.read_bytes()).hexdigest() == native.CORE_SOURCE_SHA256

    batch = native.NativeBatch(3, 16)
    for name, allowed in [("A", None), ("B", None), ("C", [13])]:
        batch.add(name, allowed)
    assert batch.remove("A") == 0
    assert batch.condense() == [(2, 0)]
    assert batch.add("D") == 2
    batch.swap(0, 2)
    assert batch.layout() == ["D", "B", "C"]
    assert batch.mask("D") == bytes(16)
    assert batch.mask("C") == bytes(i != 13 for i in range(16))
    assert batch.mask_rows([2, 0]) == batch.mask("C") + batch.mask("D")

    slots = native.StableSlots(2)
    assert slots.add("A") == 1
    assert slots.add("B") == 0
    assert slots.remove("A") == 1
    assert slots.remove("A") is None
    assert slots.add("C") == 1

    policies = native.SparsePolicies(2, 16, 2)
    assert policies.replace(1, [13, 7]) == [13, 7]
    for slot, tokens in [(2, []), (1, [16]), (1, [1, 2, 3])]:
        try:
            policies.replace(slot, tokens)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid policy accepted")
        assert policies.get(1) == [13, 7]
    assert policies.replace(1, []) == []
    print("Verified batch wheel checks passed")


if __name__ == "__main__":
    main()
