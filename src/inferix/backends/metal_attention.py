"""Reads KV pages directly during single-token Qwen3 decode on Metal."""

from functools import lru_cache
from types import SimpleNamespace

SHADER = """
#include <metal_stdlib>
using namespace metal;

// One threadgroup per request and query head. The first pass computes
// attention scores directly from the page table. The second reduces the
// weighted values. Only scores and reduction scratch live in threadgroup memory.
kernel void paged_decode(
    device const half* query,
    device const half* new_keys,
    device const half* new_values,
    device const half* slab,
    device const int* metadata,
    device half* output,
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint dim = 128;
    constexpr uint groups = 4;
    const uint heads = metadata[0];
    const uint kv_heads = metadata[1];
    const uint table_width = metadata[2];
    const uint row = group / heads;
    const uint head = group % heads;
    const uint kv_head = head / (heads / kv_heads);
    const device int* table = metadata + 3 + row * table_width;
    const uint cached = table[0];
    const uint kv_offset = (row * kv_heads + kv_head) * dim;
    const uint slot_width = 2 * kv_heads * dim;
    const device half* q = query + group * dim;

    threadgroup float scores[4096];
    threadgroup float partial[groups];
    threadgroup float normalizer;

    float q_parts[4];
    for (uint part = 0; part < 4; ++part) {
        q_parts[part] = float(q[simd_lane + part * 32]);
    }
    for (uint token = simd_group; token <= cached; token += groups) {
        const device half* key = new_keys + kv_offset;
        if (token < cached) {
            uint slot = table[1 + token / 16] + token % 16;
            key = slab + slot * slot_width + kv_head * dim;
        }
        float dot = 0.0f;
        for (uint part = 0; part < 4; ++part) {
            dot += q_parts[part] * float(key[simd_lane + part * 32]);
        }
        float score = simd_sum(dot) * 0.08838834764831845f;
        if (simd_lane == 0) {
            scores[token] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_score = -INFINITY;
    for (uint token = lane; token <= cached; token += dim) {
        max_score = max(max_score, scores[token]);
    }
    max_score = simd_max(max_score);
    if (simd_lane == 0) {
        partial[simd_group] = max_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max(max(partial[0], partial[1]), max(partial[2], partial[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint token = lane; token <= cached; token += dim) {
        float weight = exp(scores[token] - max_score);
        scores[token] = weight;
        total += weight;
    }
    total = simd_sum(total);
    if (simd_lane == 0) {
        partial[simd_group] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        normalizer = partial[0] + partial[1] + partial[2] + partial[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float value = scores[cached] * float(new_values[kv_offset + lane]);
    for (uint token = 0; token < cached; ++token) {
        uint slot = table[1 + token / 16] + token % 16;
        uint offset = slot * slot_width + (kv_heads + kv_head) * dim + lane;
        value += scores[token] * float(slab[offset]);
    }
    output[group * dim + lane] = half(value / normalizer);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    import torch

    return torch.mps.compile_shader(SHADER).paged_decode


class MetalPagedDecode:
    """Read existing pages in the shader and retain only new KV for writeback."""

    def __init__(self, slab, tables, lengths, heads, kv_heads):
        import torch

        self.slab = slab
        self.length = max(lengths)
        self.layers = []
        width = max(map(len, tables))
        metadata = [heads, kv_heads, width + 1]
        for table, length in zip(tables, lengths):
            metadata.extend([length, *(1 + page * 16 for page in table)])
            metadata.extend([0] * (width - len(table)))
        self.metadata = torch.tensor(metadata, dtype=torch.int32).to(slab.device)

    def get_seq_length(self):
        return self.length

    def attend(self, query, keys, values, layer):
        import torch

        output = torch.empty_like(query, memory_format=torch.contiguous_format)
        _kernel()(
            query.contiguous(), keys.contiguous(), values.contiguous(), self.slab[layer],
            self.metadata, output, threads=output.numel(), group_size=128,
        )
        self.layers.append(SimpleNamespace(keys=keys, values=values))
        return output
