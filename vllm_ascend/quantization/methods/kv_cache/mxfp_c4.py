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
"""ModelSlim C4-MXFP (MXFP4) KV cache scheme: checkpoint plumbing only.

The scale-loading helpers are shared with the C8 scheme (same fa_v.scale
checkpoint contract); the backend itself lives in
vllm_ascend.attention.attention_c4_mxfp.
"""

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.attention.mxfp_v_scale import mxfp_v_scale_reciprocal

from ..base import AscendAttentionScheme
from .mxfp_c8 import _quant_weight_loader, normalize_mxfp_v_scale


class AscendC4MXFPKVCacheAttentionMethod(AscendAttentionScheme):
    """MXFP4 KV cache storage for dense-attention models.

    K is cached as packed E2M1 with dynamic per-token-group E8M0 scales
    written at scatter time; V uses the static per-channel E8M0 scale
    stored in the ModelSlim checkpoint (``fa_v.scale``, mapped onto
    ``v_cache_scale`` by the cache-scale mapper). The flashinfer-ascend QFA
    kernels consume that static scale directly (quant_mode 14), so unlike
    C8-MXFP there is no V-scale cache to seed or restore. Enabled with
    ``--kv-cache-dtype mxfp4`` plus the checkpoint's
    ``QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL`` layer recipe.
    """

    def __init__(self, quant_description: dict, prefix: str):
        self.quant_description = quant_description
        self.prefix = prefix

    def create_weights(self, layer: torch.nn.Module) -> None:
        layer.kv_cache_torch_dtype = torch.uint8
        if hasattr(layer, "impl"):
            from vllm_ascend.attention.attention_c4_mxfp import (
                AscendC4MXFPAttentionBackend,
                AscendC4MXFPAttentionBackendImpl,
            )

            layer.attn_backend = AscendC4MXFPAttentionBackend
            layer.impl.__class__ = AscendC4MXFPAttentionBackendImpl
            # Changing __class__ does not invoke the new class's __init__, so
            # initialize the state the impl relies on here.
            layer.impl.enable_hamming_sparse = False

        # The packet cache carries no static component of its own: QFA mode
        # 14 consumes V's scale as a separate per-layer tensor.
        layer.static_kv_cache_components = ()
        hidden_size = layer.num_kv_heads * layer.head_size_v
        weight_param = torch.nn.Parameter(
            torch.full((hidden_size,), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("v_cache_scale", weight_param)
        # When loading weights, segment them according to TP
        weight_param.weight_loader = _quant_weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        vllm_config = get_current_vllm_config()
        raw = layer.v_cache_scale.data
        normalize_mxfp_v_scale(raw)
        # The dense V quantizer (quantize_mxfp4_static_channel) consumes the
        # reciprocal; QFA mode 14 consumes the raw E8M0 bytes, paired over the
        # two 32-value groups of each channel as [num_kv_heads, head_dim, 2].
        replace_parameter(
            layer,
            "v_cache_scale_float_reciprocal",
            mxfp_v_scale_reciprocal(raw, vllm_config.model_config.dtype),
        )
        num_kv_heads = layer.num_kv_heads
        head_dim = raw.numel() // num_kv_heads
        if num_kv_heads <= 0 or head_dim * num_kv_heads != raw.numel():
            raise ValueError(
                f"C4_MXFP cannot lay out a V cache scale of {raw.numel()} elements as "
                f"({num_kv_heads} kv heads, head_dim)."
            )
        codes = raw.view(num_kv_heads, head_dim)
        descale = torch.stack((codes, codes), dim=-1)
        # Fresh NPU tensors can carry an NCHW/NCDHW format label that the
        # flashinfer layout checker rejects (it only accepts ND/NZ); cast
        # physical ND before handing the tensor to the QFA call boundary.
        if descale.device.type == "npu" and torch_npu.get_npu_format(descale) != 2:
            descale = torch_npu.npu_format_cast(descale, 2)
        layer.v_cache_descale = descale.view(torch.float8_e8m0fnu)

    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        raise RuntimeError(
            "AscendC4MXFPKVCacheAttentionMethod.apply should not be called. "
            "C4_MXFP KV cache quantization is handled by the attention backend."
        )
