"""Map logical top-k indices to physical KV slots for eager FA3 QSA prefill."""

import torch
import triton
import triton.language as tl


@triton.jit
def _resolve_qsa_physical_slots_kernel(
    logical_indices,
    sequence_lengths,
    sequence_ids,
    slot_table,
    output,
    num_sequences,
    table_width,
    table_row_stride,
    table_col_stride,
    index_row_stride: tl.constexpr,
    index_col_stride: tl.constexpr,
    length_stride: tl.constexpr,
    sequence_id_stride: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    sequence_id = tl.load(sequence_ids + row * sequence_id_stride).to(tl.int64)
    valid_sequence = (sequence_id >= 0) & (sequence_id < num_sequences)
    sequence_id = tl.where(valid_sequence, sequence_id, 0)
    length = tl.load(
        sequence_lengths + sequence_id * length_stride, mask=valid_sequence, other=0
    ).to(tl.int32)
    logical = tl.load(
        logical_indices + row * index_row_stride + col * index_col_stride,
        mask=col < WIDTH,
        other=-1,
    )
    valid = (logical >= 0) & (logical < length)
    # Match the reference even if the length exceeds the width of the slot table.
    safe_col = tl.minimum(tl.maximum(logical, 0), table_width - 1).to(tl.int64)
    physical = tl.load(
        slot_table + sequence_id * table_row_stride + safe_col * table_col_stride,
        mask=valid,
        other=-1,
    )
    tl.store(output + row * WIDTH + col, physical, mask=col < WIDTH)


def resolve_qsa_physical_slots(
    logical_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    sequence_ids: torch.Tensor,
    slot_table: torch.Tensor,
) -> torch.Tensor:
    """Return contiguous int32 slots in the original [rows, top_k] order.

    The strided integer tensors share a device. Each query row has a
    sequence ID indexing both lengths [batch] and slots [batch, capacity].
    Logical indices outside [0, length) map to -1. Clamp valid indices to
    the last column if the slot table is shorter than the sequence.

    Paged QSA compacts slots in _prepare_qsa. CP prefill uses a separate
    lookup for packed KV extraction without this per-sequence length mask.
    """
    rows, width = logical_indices.shape
    if sequence_ids.numel() != rows:
        raise ValueError("QSA top-k rows do not match query rows")
    if rows and width and not slot_table.shape[1]:
        raise ValueError("QSA prefill requires a non-empty slot table")
    output = torch.empty(
        (rows, width), dtype=torch.int32, device=logical_indices.device
    )
    if rows and width:
        _resolve_qsa_physical_slots_kernel[(rows,)](
            logical_indices,
            sequence_lengths,
            sequence_ids,
            slot_table,
            output,
            min(sequence_lengths.numel(), slot_table.shape[0]),
            slot_table.shape[1],
            *slot_table.stride(),
            *logical_indices.stride(),
            sequence_lengths.stride(0),
            sequence_ids.stride(0),
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            num_warps=4,
        )
    return output
