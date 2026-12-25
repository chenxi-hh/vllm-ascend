#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""C4-MXFP (MXFP4) KV cache attention backend (flashinfer-ascend QFA).

Installed per layer by the ModelSlim C4 quantization method
(quantization/methods/kv_cache/mxfp_c4.py) instead of being resolved through
the backend registry: create_weights assigns ``layer.attn_backend`` and swaps
``layer.impl.__class__``, so importing this module is only required on the
C4 path.

The QFA (quant_flash_attn) kernels come from the flashinfer-ascend package:
the container CANN's cann_ops_transformer ships no dense quant_flash_attn
forward kernel for SoC ascend950, while flashinfer-ascend's AOT packages
(quant_flash_attn + quant_flash_attn_metadata, kernel ids
``ascendc/attention/quant_flash_attn{,_metadata}/native/Ascend950``) run it.
The AOT vendor set must be active before the process's first aclnn call
(launch environment: ``PYTHONPATH`` + ``FLASHINFER_AOT_PATHS`` +
``ASCEND_CUSTOM_OPP_PATH`` pointing at the built op packages).

Recipe: Q and K are quantized dynamically per 32-value MX group (packed E2M1
bytes + per-token E8M0 scales, ``npu_dynamic_mx_quant`` with
``dst_type=torch_npu.float4_e2m1fn_x2``); V uses the checkpoint's static
per-channel E8M0 scale (fa_v.scale). QFA quant_mode 14 consumes that static
scale as a separate ``[num_kv_heads, head_dim, 2]`` tensor, so unlike C8-MXFP
the packet cache carries NO V-scale section and no page refills are needed:
one packet per kernel block is ``[K | K_scale | V]``.

On-device contract validation (A5, CANN 9.3.0.P253, torch_npu 2.13.0.post1,
mode 14 / quant_schema 0 / PA_NZ, S=128, D=128, GQA 8/2):
- T1 explicit triu(1) causal mask == right-aligned causal (corr 0.990321);
- T2 mask_mode 0 (no mask) == full attention;
- T3 mode 5 paged V scale output is bit-identical to mode 14;
- T4 strided packet (one raw buffer) is bit-identical to separate tensors;
- T5 mask_mode 3 WITHOUT attn_mask is implicit right-aligned causal
  (bit-identical to T1, no mask DMA).
"""

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.v1.attention.backend import (  # type: ignore
    AttentionCGSupport,
    AttentionLayer,
)

from vllm_ascend.attention.attention_c8_mxfp import (
    mxfp_k_scale_slot_index,
    scatter_mxfp_k_scale_cache,
)
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend.attention.utils import (
    is_dcp_enabled,
    is_pcp_enabled,
    notify_kv_cache_written,
    wait_for_kv_layer_from_connector,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec


# MXFP4 element geometry: two E2M1 values share one payload byte, so a page's
# NZ fragment covers 32 bytes = 64 values. One E8M0 scale byte serves 32
# values -- the same per-token budget as C8-MXFP's fp8 groups -- so the K
# scale cache shape is IDENTICAL to C8's
# ``[num_blocks, num_kv_heads, block_size // 16, head_dim // 64, 16, 2]`` and
# the C8 triton scatter (scatter_k_scales) is reused verbatim.
MXFP4_VALUES_PER_BYTE = 2
MXFP4_NZ_FRAG_BYTES = 32
MXFP4_NZ_FRAG_VALUES = MXFP4_NZ_FRAG_BYTES * MXFP4_VALUES_PER_BYTE
# One E8M0 scale byte per MX group of 32 values.
MXFP4_MX_GROUP_VALUES = 32
# E2M1 magnitude boundaries (code i covers magnitudes up to boundary i).
# Midpoint ties round up, matching npu_dynamic_mx_quant's behavior closely
# enough for the calibrated static scale (ties are measure-zero on bf16).
_MXFP4_E2M1_MAGNITUDE_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def validate_mxfp4_head_dim(head_dim: int) -> None:
    if head_dim % MXFP4_NZ_FRAG_VALUES != 0:
        raise ValueError(
            f"C4_MXFP K/V cache requires head_dim divisible by {MXFP4_NZ_FRAG_VALUES}, got {head_dim}."
        )


def mxfp4_packet_section_sizes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> tuple[int, int, int]:
    """Byte sizes in physical order: K, K_scale, V (no V-scale section).

    Mode 14 consumes V's static per-channel scale as a separate
    ``[num_kv_heads, v_dim, 2]`` tensor, so the packet stops after V.
    """
    if num_kv_heads <= 0:
        raise ValueError("C4_MXFP cache requires at least one KV head.")
    validate_mxfp4_head_dim(k_dim)
    validate_mxfp4_head_dim(v_dim)
    if block_size % 16 != 0:
        raise ValueError(f"C4_MXFP K scale cache requires block_size divisible by 16, got {block_size}.")
    return (
        num_kv_heads * block_size * (k_dim // MXFP4_VALUES_PER_BYTE),
        num_kv_heads * block_size * (k_dim // MXFP4_MX_GROUP_VALUES),
        num_kv_heads * block_size * (v_dim // MXFP4_VALUES_PER_BYTE),
    )


def mxfp4_cache_spec(spec: "AttentionSpec") -> "AttentionSpec":
    """Budget the packet payload through per-slot state_content_bytes.

    state_content_bytes is bytes per (KV-head slot, stored token): K's packed
    E2M1 pair (head_dim / 2 bytes), K's per-group E8M0 scale (head_dim / 32
    bytes) and V's packed pair (head_dim_v / 2 bytes). Mode 14 keeps V's
    static scale out of the packet, so there is no V-scale slot; the page
    budget (slots * this) is exactly the [K | K_scale | V] packet size.
    """
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("C4_MXFP cache requires one stored state per token and one slot per KV head.")
    result = replace(
        spec,
        dtype=torch.uint8,
        state_content_bytes=(
            (k_dim + v_dim) // MXFP4_VALUES_PER_BYTE + k_dim // MXFP4_MX_GROUP_VALUES
        ),
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("C4_MXFP padded page is smaller than its K/V and scale payload.")
    return result


def mxfp4_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the (k, v, k_scale) views without a temporary cache tensor.

    K/V are the PA_NZ 5-D fp4 shapes ``(blocks, num_kv_heads, head_dim // 64,
    block_size, 32)`` (each element a packed E2M1 pair, one byte); the K scale
    is C8's PA_NZ 6-D uint8 shape. Physical packet: ``[K | K_scale | V]``.
    """
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("C4_MXFP raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("C4_MXFP cache requires at least one kernel block.")
    k_bytes, ks_bytes, v_bytes = mxfp4_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim)
    payload_bytes = k_bytes + ks_bytes + v_bytes
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError("C4_MXFP raw cache or physical page pitch is smaller than the payload.")
    shapes = (
        (num_kernel_blocks, num_kv_heads, k_dim // MXFP4_NZ_FRAG_VALUES, block_size, MXFP4_NZ_FRAG_BYTES),
        (num_kernel_blocks, num_kv_heads, v_dim // MXFP4_NZ_FRAG_VALUES, block_size, MXFP4_NZ_FRAG_BYTES),
        (num_kernel_blocks, num_kv_heads, block_size // 16, k_dim // 64, 16, 2),
    )
    offsets = (0, k_bytes + ks_bytes, k_bytes)
    dtypes = (torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2, torch.uint8)
    views = []
    for shape, offset, dtype in zip(shapes, offsets, dtypes):
        # All elements are one byte. as_strided uses an absolute storage
        # offset, even when raw_tensor is a slice of a shared allocation.
        strides = (pitch, *(math.prod(shape[i + 1 :]) for i in range(1, len(shape))))
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype), shape, strides, storage_offset=raw_tensor.storage_offset() + offset
            )
        )
    return tuple(views)


def mxfp4_cache_views_for_spec(raw_tensor: torch.Tensor, spec: "AttentionSpec", kernel_block_size: int):
    """Translate scheduler pages (including padding) into kernel block views."""
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("C4_MXFP scheduler block must contain a whole number of kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("C4_MXFP raw allocation and physical pitch must contain whole pages.")
    return mxfp4_paged_cache_views(
        raw_tensor,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
    )


def quantize_mxfp4_static_channel(value: torch.Tensor, scale_reciprocal: torch.Tensor) -> torch.Tensor:
    """Quantize V into packed E2M1 bytes with a static per-channel E8M0 scale.

    ``value`` is ``[num_tokens, num_kv_heads, v_dim]`` (any trailing layout
    whose flat row is head-major); ``scale_reciprocal`` is the checkpoint's
    flat per-channel reciprocal in the model dtype. Returns packed bytes
    ``[num_tokens, num_kv_heads * v_dim // 2]`` (low nibble = even element),
    ready to scatter through the uint8 view of the V cache.

    npu_quantize has no FP4 destination, so this is plain elementwise
    arithmetic: multiply by the reciprocal, bucket the magnitude against the
    E2M1 midpoints, set the sign bit and pack the pairs. All ops are NPU
    native and capture safe (no host sync, static shapes).
    """
    num_tokens = value.shape[0]
    flat = value.reshape(num_tokens, -1)
    x = flat * scale_reciprocal
    mag = x.abs()
    code = (mag > _MXFP4_E2M1_MAGNITUDE_BOUNDARIES[0]).to(torch.uint8)
    for boundary in _MXFP4_E2M1_MAGNITUDE_BOUNDARIES[1:]:
        code += (mag > boundary).to(torch.uint8)
    nibble = code | ((x < 0).to(torch.uint8) << 3)
    pairs = nibble.view(num_tokens, -1, MXFP4_VALUES_PER_BYTE)
    return (pairs[..., 1] << 4) | pairs[..., 0]


def _ensure_nd_format(tensor: torch.Tensor) -> torch.Tensor:
    """Cast fresh 4-D+ NPU tensors to physical ND.

    TorchNPU labels four-dimensional (and deeper) freshly created tensors
    NCHW/NCDHW, and flashinfer's layout checker only accepts ND(2)/NZ(29).
    as_strided views over the 1-D raw cache (and any 3-D tensor) already
    report ND, so only the quant outputs need this cast.
    """
    if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) != 2:
        return torch_npu.npu_format_cast(tensor, 2)
    return tensor


def scatter_mxfp4_pa_nz_kv_cache(
    quant_key: torch.Tensor,
    quant_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter packed E2M1 K/V into the packet paged caches (QFA PA_NZ).

    ``key_cache``/``value_cache`` are the 5-D PA_NZ strided fp4 views built by
    :func:`mxfp4_paged_cache_views`. Both sides go through uint8 views: the
    scatter contract reduces to the C8 case with a 64-byte head width
    (``head_size * sizeof`` stays a multiple of 32), validated byte-exact on
    device for the FP4 payload. Negative slots (PAD_SLOT_ID) are skipped by
    the operator itself.
    """
    if slot_mapping.numel() == 0:
        return

    def _as_bytes(t: torch.Tensor) -> torch.Tensor:
        # Bitcast for scatter only: E2M1 pairs are not requantized.
        # Same-itemsize dtype views are legal on strided tensors.
        return t if t.dtype == torch.uint8 else t.view(torch.uint8)

    torch_npu.npu_scatter_pa_kv_cache(
        key=_as_bytes(quant_key),
        value=_as_bytes(quant_value),
        key_cache=_as_bytes(key_cache),
        value_cache=_as_bytes(value_cache),
        slot_mapping=slot_mapping,
        cache_mode="PA_NZ",
    )


class AscendC4MXFPAttentionBackend(AscendAttentionBackend):
    """Backend for C4-MXFP KV cache layers (flashinfer-ascend QFA).

    QFA C4 runs 128-token kernel blocks (validated on-device at D=128; the
    requirement doc's page grid also lists 64/256/512/1024, follow-up after
    wider on-device sweeps). This must not be advertised by the generic
    backend because hybrid models use its 128-token logical block layout
    when reshaping their KV cache.
    """

    @staticmethod
    def get_impl_cls() -> type["AscendC4MXFPAttentionBackendImpl"]:
        if is_pcp_enabled() or is_dcp_enabled():
            raise NotImplementedError("C4_MXFP attention does not support PCP/DCP yet.")
        return AscendC4MXFPAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type["AscendC4MXFPMetadataBuilder"]:
        if is_pcp_enabled() or is_dcp_enabled():
            raise NotImplementedError("C4_MXFP attention does not support PCP/DCP yet.")
        return AscendC4MXFPMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]


class AscendC4MXFPMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the C4-MXFP (QFA) backend.

    Same structure as the C8-MXFP builder: the only backend-specific behavior
    is the cudagraph support level. Bring-up validation runs with
    ``--enforce-eager``; the levels below mirror the C8 analysis (piecewise
    executes the QFA calls outside the compiled region; full graphs capture
    the allocating wrapper plus the in-graph metadata op natively).
    """

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode.has_piecewise_cudagraphs() and not mode.has_full_cudagraphs():
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.ALWAYS


QFA_QUANT_MODE_MXFP4_STATIC_V = 14
QFA_QUANT_SCHEMA_OCP = 0
QFA_MASK_MODE_NO_MASK = 0
QFA_MASK_MODE_CAUSAL = 3
QFA_LAYOUT_TND = "TND"
QFA_LAYOUT_PA_NZ = "PA_NZ"


class AscendC4MXFPAttentionBackendImpl(AscendAttentionBackendImpl):
    """MXFP4 KV cache backend computed by the flashinfer-ascend QFA interface.

    forward() quantizes Q/K dynamically (``npu_dynamic_mx_quant``, packed
    E2M1 + per-token-group E8M0 scales) and V statically (the checkpoint's
    per-channel E8M0 scale), scatters the quantized K/V plus the K scale
    cache into the paged packet cache, and calls the flashinfer QFA metadata
    + main operators directly on the paged cache.

    Layout: PA_NZ, packet-packed. One ``[K | K_scale | V]`` packet per
    128-token kernel block; the three caches are strided views over the
    packets, built once at allocation. QFA reads them directly and consumes
    V's static scale as the separate ``layer.v_cache_descale`` tensor
    (quant_mode 14), so there is no V-scale cache to fill or restore.

    One QFA call per step for the whole batch (decode and prefill alike).
    Causal is always implicit: mask_mode 3 without an attn_mask tensor is
    bit-identical to the explicit triu(1) template (zero mask DMA), and a
    step whose every query is one row long drops to mask_mode 0 (NO_MASK).

    Graph capture: bring-up validated with --enforce-eager. The capture
    analysis mirrors the C8 backend (persistent length buffers derived
    in-graph); enabling it needs an on-device capture validation pass first.
    """

    # Installed via ``layer.impl.__class__`` assignment, which does not call
    # this subclass's constructor. Class-level defaults are therefore
    # required for objects that predate the class swap.
    enable_hamming_sparse: bool = False

    def _qfa_step_cache(self, attn_metadata: AscendMetadata) -> dict:
        cache = getattr(attn_metadata, "qfa_metadata_cache", None)
        if cache is None:
            cache = {}
            attn_metadata.qfa_metadata_cache = cache
        return cache

    def _qfa_step_lengths(self, attn_metadata: AscendMetadata, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return this step's (cu_seqlens_q, seqused_kv), derived once.

        Clamp sanitizes the tail: unused query_start_loc slots carry -1 (FIA
        padding convention) and may hold stale entries from larger earlier
        steps; cummax restores monotonicity, turning the tail into zero-length
        requests. seq_lens clamp(min=1) matches the dummy-request convention
        (block 0, one token).

        Derived on device so the chain is graph-capture safe (C8 parity):
        validated on A5 that the device-side clamp().cummax() chain does NOT
        interfere with flashinfer's AOT kernel lookup -- the earlier CPU
        round-trip was a workaround for a misattributed failure (the real
        cause was a missing ASCEND_CUSTOM_OPP_PATH in the probe env, which
        made the SoC verification fail, not the on-device ops).
        """
        cache = self._qfa_step_cache(attn_metadata)
        lengths = cache.get("lengths")
        if lengths is None:
            lengths = (
                attn_metadata.query_start_loc_gpu.clamp(min=0, max=num_tokens).cummax(dim=0).values,
                attn_metadata.seq_lens_gpu.clamp(min=1),
            )
            cache["lengths"] = lengths
        return lengths

    def _qfa_k_scale_slot_index(
        self, attn_metadata: AscendMetadata, slot_mapping: torch.Tensor, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return this step's K-scale slot decomposition, derived once."""
        cache = self._qfa_step_cache(attn_metadata)
        slot_index = cache.get("k_scale_slots")
        if slot_index is None:
            slot_index = mxfp_k_scale_slot_index(slot_mapping, block_size)
            cache["k_scale_slots"] = slot_index
        return slot_index

    def _qfa_max_seqlen_kv(self, attn_metadata: AscendMetadata) -> int:
        # Host-side scheduler lengths, no device sync. Under (future) graph
        # capture this becomes a per-bucket captured constant, same as the
        # C8 backend's max_seqlen_q.
        seq_lens_list = attn_metadata.seq_lens_list
        return max(seq_lens_list) if seq_lens_list else -1

    def _get_qfa_metadata(
        self,
        attn_metadata: AscendMetadata,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
    ):
        """Return the QFA metadata plan, derived once a step.

        The plan's inputs are all non-layer-specific, so one plan serves
        every full-attention layer of a step.
        """
        import flashinfer

        cache = self._qfa_step_cache(attn_metadata)
        plan_key = (
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            max_seqlen_q,
            mask_mode,
        )
        metadata = cache.get(plan_key)
        if metadata is None:
            metadata = flashinfer.quant_flash_attn_metadata(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                cu_seqlens_q,
                seqused_kv,
                quant_mode=QFA_QUANT_MODE_MXFP4_STATIC_V,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=self._qfa_max_seqlen_kv(attn_metadata),
                mask_mode=mask_mode,
                layout_q=QFA_LAYOUT_TND,
                layout_q_descale=QFA_LAYOUT_TND,
                layout_kv=QFA_LAYOUT_PA_NZ,
                layout_out=QFA_LAYOUT_TND,
                backend="ascendc",
            )
            cache[plan_key] = metadata
        return metadata

    def _run_qfa(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        v_descale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        qfa_metadata,
        max_seqlen_q: int,
        mask_mode: int,
        num_tokens: int,
        output: torch.Tensor,
    ) -> torch.Tensor:
        import flashinfer

        key, value, key_scale = kv_cache
        # The K/V caches are already the packet-packed PA_NZ 5-D fp4 strided
        # views (dim0 = kernel block, dim0 stride = packet size; built once at
        # allocation). The K scale cache is a uint8 strided view; QFA's
        # checker wants E8M0, so bitcast at the call boundary (1:1 byte
        # reinterpretation, same-itemsize views keep strides).
        result = flashinfer.quant_flash_attn(
            quant_query,
            key,
            value,
            query_scale.view(torch.float8_e8m0fnu),
            key_scale.view(torch.float8_e8m0fnu),
            v_descale,
            metadata=qfa_metadata,
            block_table=attn_metadata.block_tables,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=self._qfa_max_seqlen_kv(attn_metadata),
            layout_q=QFA_LAYOUT_TND,
            layout_q_descale=QFA_LAYOUT_TND,
            layout_kv=QFA_LAYOUT_PA_NZ,
            layout_out=QFA_LAYOUT_TND,
            quant_mode=QFA_QUANT_MODE_MXFP4_STATIC_V,
            quant_schema=QFA_QUANT_SCHEMA_OCP,
            return_softmax_lse=False,
            backend="ascendc",
        )
        # return_softmax_lse=False yields an empty LSE tensor; tolerate both
        # tuple and single-tensor returns.
        attn_output = result[0] if isinstance(result, tuple) else result
        attn_output = attn_output.view(num_tokens, self.num_heads, self.head_size)
        output[:num_tokens] = attn_output.to(output.dtype)
        return output

    def _forward_mxfp4_attention(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        v_descale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """One QFA call per step for the whole batch (decode + prefill alike).

        The implicit causal covers decode rows as well: right-aligned causal
        equals a single-row query's full seqused_kv range. PrefillNoCache is
        included: reshape_and_cache has already written this step's K/V
        into the paged cache before attention runs.
        """
        if not attn_metadata.causal:
            raise NotImplementedError("C4_MXFP attention does not support non-causal attention yet.")
        if self.sliding_window is not None:
            raise NotImplementedError("C4_MXFP attention does not support sliding window attention yet.")

        num_tokens = quant_query.shape[0]
        if num_tokens <= 0:
            return output

        qsl_gpu = attn_metadata.query_start_loc_gpu
        seq_lens_gpu = attn_metadata.seq_lens_gpu
        if qsl_gpu is None or seq_lens_gpu is None:
            raise RuntimeError(
                "C4_MXFP attention requires the GPU-side length sources "
                "(query_start_loc_gpu / seq_lens_gpu) on AscendMetadata."
            )
        cu_seqlens_q, seqused_kv = self._qfa_step_lengths(attn_metadata, num_tokens)
        # The longest single query in the batch -- NOT the batch token total.
        max_seqlen_q = attn_metadata.max_query_len or num_tokens

        # Drop the mask entirely when every request contributes a single
        # query row: mask_mode 0 never reads a mask and, at Q_S == 1, full
        # attention over seqused_kv is exactly causal. MTP verify steps
        # (Q_S = 1 + num_spec) keep the implicit causal.
        mask_mode = QFA_MASK_MODE_NO_MASK if max_seqlen_q == 1 else QFA_MASK_MODE_CAUSAL

        qfa_metadata = self._get_qfa_metadata(
            attn_metadata,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
        )
        return self._run_qfa(
            quant_query,
            query_scale,
            v_descale,
            kv_cache,
            attn_metadata,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            qfa_metadata=qfa_metadata,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            num_tokens=num_tokens,
            output=output,
        )

    # KV cache writes happen in reshape_and_cache(), invoked from forward()
    # when key/value are present.
    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: list[torch.Tensor],
        slot_mapping: torch.Tensor,
    ) -> None:
        raise NotImplementedError("C4_MXFP KV cache update is only supported via reshape_and_cache in forward().")

    def reshape_and_cache(  # type: ignore[override]
        self,
        quant_key: torch.Tensor,
        quant_value: torch.Tensor,
        key_scale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
    ) -> None:
        num_actual_tokens = quant_key.shape[0]
        slot_mapping = attn_metadata.slot_mapping[:num_actual_tokens]
        key_cache, value_cache = kv_cache[0], kv_cache[1]
        # 5-D PA_NZ packet-packed views: (kernel_blocks, N, D // 64, Bs, 32).
        block_size = key_cache.shape[3]

        # Scatter the packed K/V payloads through the strided packet views.
        scatter_mxfp4_pa_nz_kv_cache(
            quant_key,
            quant_value,
            key_cache,
            value_cache,
            slot_mapping,
        )

        # Only K's scale is per-token; V's static scale is consumed directly
        # by QFA (mode 14), so there is no V-scale cache to maintain.
        scatter_mxfp_k_scale_cache(
            # Byte view: index_put_ on float8 falls back to AICPU.
            key_scale.view(torch.uint8) if key_scale.dtype != torch.uint8 else key_scale,
            kv_cache[2],
            self._qfa_k_scale_slot_index(attn_metadata, slot_mapping, block_size),
        )
        notify_kv_cache_written()

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for AscendC4MXFPAttentionBackendImpl"
            )
        if attn_metadata is None:
            return output.fill_(0)
        if getattr(self, "enable_hamming_sparse", False):
            raise NotImplementedError("C4_MXFP attention does not support hamming sparse KV compression yet.")
        if kv_cache is None or len(kv_cache) < 3:
            raise RuntimeError(
                "C4_MXFP attention requires a (k, v, k_scale) KV cache "
                f"tuple, got: {type(kv_cache)} with length "
                f"{len(kv_cache) if kv_cache is not None else 0}."
            )

        wait_for_kv_layer_from_connector(layer.layer_name)

        query_mxfp4, query_scale = torch_npu.npu_dynamic_mx_quant(
            query[: attn_metadata.num_actual_tokens],
            dst_type=torch_npu.float4_e2m1fn_x2,
        )
        # Fresh 4-D quant outputs carry an NCHW label; QFA's checker wants ND.
        query_mxfp4 = _ensure_nd_format(query_mxfp4)
        query_scale = _ensure_nd_format(query_scale)

        # KV-sharing consumer layers reuse another layer's cache; writing
        # their (dummy) K/V would corrupt the shared slots, so only the
        # owner layer quantizes and scatters K/V.
        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            key_mxfp4, key_scale = torch_npu.npu_dynamic_mx_quant(
                key[: attn_metadata.num_actual_tokens],
                dst_type=torch_npu.float4_e2m1fn_x2,
            )
            key_mxfp4 = _ensure_nd_format(key_mxfp4)
            key_scale = _ensure_nd_format(key_scale)

            num_actual_tokens = attn_metadata.num_actual_tokens
            value_mxfp4 = quantize_mxfp4_static_channel(
                value[:num_actual_tokens],
                layer.v_cache_scale_float_reciprocal,
            ).view(num_actual_tokens, layer.num_kv_heads, -1)

            self.reshape_and_cache(key_mxfp4, value_mxfp4, key_scale, kv_cache, attn_metadata)

        # PA_NZ: QFA reads the packet-packed strided cache views directly
        # (built once at allocation) -- no transpose, no storage copy.
        return self._forward_mxfp4_attention(
            query_mxfp4.view(torch.float4_e2m1fn_x2),
            query_scale,
            layer.v_cache_descale,
            kv_cache,
            attn_metadata,
            output,
        )
