# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from importlib import import_module
from types import ModuleType

from vllm import envs


def get_batch_backend() -> ModuleType | None:
    if envs.VLLM_BATCH_STATE_BACKEND == "python":
        return None

    try:
        return import_module("vllm_verified_batch")
    except ImportError as exc:
        raise ImportError(
            "VLLM_BATCH_STATE_BACKEND=rust requires the vllm_verified_batch wheel. "
            "Build it with bash tools/verified_batch/build.sh and install it in "
            "the worker environment."
        ) from exc
