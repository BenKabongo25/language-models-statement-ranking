"""Padding of token-id rows into a batch (multiple of 8, right padding by default)."""
from __future__ import annotations

import torch


def pad_token_ids(rows, pad_id, side='right', pad_to_multiple_of=8):
    """``{'input_ids', 'attention_mask'}`` of the rows (lists of ints or 1-D integer tensors). Right padding is exact
    for causal and bidirectional models alike: no real token attends to padding and positions start at 0."""
    if side not in ('right', 'left'):
        raise ValueError("padding side must be 'right' or 'left'")
    width = max(map(len, rows))
    if pad_to_multiple_of:
        width = ((width + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for j, row in enumerate(rows):
        n = len(row)
        span = slice(0, n) if side == 'right' else slice(width - n, width)
        ids[j, span] = torch.as_tensor(row, dtype=torch.long)
        mask[j, span] = 1
    return {'input_ids': ids, 'attention_mask': mask}
