# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 logit bias tests",
        allow_module_level=True,
    )

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 128
STOP_TOKEN = 3
OTHER_TOKEN = 4
PROMPT_LEN = 2
MIN_TOKENS = 10
# min_len is PROMPT_LEN + MIN_TOKENS, so this position is below the minimum
# and the kernel masks stop tokens.
POS = 5


def _params(structured: bool) -> SamplingParams:
    return SamplingParams(
        min_tokens=MIN_TOKENS,
        stop_token_ids=[STOP_TOKEN],
        structured_outputs=(
            StructuredOutputsParams(json={"type": "boolean"}) if structured else None
        ),
    )


def _only_stop_token_left(num_rows: int) -> torch.Tensor:
    """Logits as a terminal grammar leaves them: every token masked but one."""
    logits = torch.full((num_rows, VOCAB_SIZE), -float("inf"), device=DEVICE)
    logits[:, STOP_TOKEN] = 1.0
    return logits


def _make_state() -> LogitBiasState:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    # add_request() reads prompt_len per slot; every slot here uses the same one.
    req_states.prompt_len.np[:] = PROMPT_LEN

    return LogitBiasState(None, LogitsProcRequestState.from_request_state(req_states))


def _apply_state(state: LogitBiasState, logits: torch.Tensor) -> torch.Tensor:
    state.apply_staged_writes()
    num_reqs = logits.shape[0]
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
            expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            input_ids=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            pos=torch.full((num_reqs,), POS, dtype=torch.int32, device=DEVICE),
            seq_lens_upper_bound_np=np.full(num_reqs, POS + 1, dtype=np.int64),
        ),
    )
    return logits.cpu()


def _apply(logits: torch.Tensor, structured: list[bool]) -> torch.Tensor:
    """Run the fused bias kernel with one logits row per request."""
    state = _make_state()
    for req_idx, is_structured in enumerate(structured):
        state.add_request(req_idx, _params(is_structured))
    return _apply_state(state, logits)


def test_v2_allowed_tokens_reset_on_slot_reuse():
    state = _make_state()
    state.add_request(0, SamplingParams(allowed_token_ids=[STOP_TOKEN]))
    state.add_request(1, SamplingParams(allowed_token_ids=[OTHER_TOKEN]))
    logits = torch.arange(VOCAB_SIZE, dtype=torch.float32, device=DEVICE).repeat(2, 1)

    expected = torch.full_like(logits, -float("inf"), device="cpu")
    expected[0, STOP_TOKEN] = STOP_TOKEN
    expected[1, OTHER_TOKEN] = OTHER_TOKEN
    assert torch.equal(_apply_state(state, logits.clone()), expected)

    # Keep slot 1 restricted so the kernel still runs for the reused slot.
    state.add_request(0, SamplingParams())
    expected[0] = torch.arange(VOCAB_SIZE)
    assert torch.equal(_apply_state(state, logits), expected)


def test_v2_min_tokens_restores_stop_token_when_row_would_be_empty():
    """Structured output plus min_tokens must not leave an all -inf row."""
    out = _apply(_only_stop_token_left(1), structured=[True])
    assert out[0, STOP_TOKEN] == 1.0


def test_v2_min_tokens_keeps_empty_row_without_structured_output():
    """Plain min_tokens requests keep the pre-existing masking behavior."""
    out = _apply(_only_stop_token_left(1), structured=[False])
    assert torch.isneginf(out).all()


def test_v2_min_tokens_keeps_masking_when_other_candidates_remain():
    """The fallback must not weaken min_tokens while a non-stop token is legal."""
    logits = _only_stop_token_left(1)
    logits[0, OTHER_TOKEN] = 2.0

    out = _apply(logits, structured=[True])

    assert torch.isneginf(out[0, STOP_TOKEN])
    assert out[0, OTHER_TOKEN] == 2.0


def test_v2_min_tokens_mixed_batch_gates_restore_per_request():
    """CHECK_ALL_MASKED_ROWS is a batch-wide constexpr, so a mixed batch must
    still consult the per-request flag."""
    out = _apply(_only_stop_token_left(2), structured=[True, False])

    assert out[0, STOP_TOKEN] == 1.0
    assert torch.isneginf(out[1]).all()


def test_v2_recycled_slot_preserves_live_request():
    states = RequestState(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    for request in ("A", "B"):
        states.add_request(request, PROMPT_LEN, [1, 2], 0, 4)
    states.apply_staged_writes()
    original = states.req_id_to_index.copy()
    assert states.remove_request("A") == original["A"]
    assert states.remove_request("A") is None

    states.add_request("C", PROMPT_LEN, [2, 3], 0, 4)
    states.apply_staged_writes()
    assert states.req_id_to_index == {"B": original["B"], "C": original["A"]}
    assert states.index_to_req_id == {original["B"]: "B", original["A"]: "C"}
