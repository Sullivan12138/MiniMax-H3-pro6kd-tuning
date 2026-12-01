# Third-party source notices

The source snapshots and patch under `patches/ulysses-223/` derive from [sgl-project/sglang](https://github.com/sgl-project/sglang), principally:

- `python/sglang/multimodal_gen/runtime/layers/usp.py`
- `python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py`

Preserve the original SPDX/copyright and attribution comments. SGLang is distributed under Apache License 2.0; see its [license](https://github.com/sgl-project/sglang/blob/main/LICENSE). The USP source also retains its original FastVideo attribution. No blanket relicensing of upstream code is intended.

SageAttention is used as an installed dependency. Its source and binary distributions are not vendored here. See [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention) for licensing and build requirements.

The experiment scripts and measurements were prepared during this tuning work. No model weights or generated media are included.
