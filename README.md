### Nicolas — GPU Kernels & AI Systems

Working on Apple Silicon Metal kernels, LLM inference runtimes, and low-level GPU performance (C++, Metal Shading Language, Python, Rust).

#### Selected Merged Contributions

| Project | PR | Summary | Measured Impact |
| --- | --- | --- | --- |
| **ggml-org/llama.cpp** | [#33999](https://github.com/ggml-org/llama.cpp/pull/33999) | `metal : optimize F8_E4M3 dequantization` (threadgroup-staged `half` LUT) | **2.04x–2.13x** `fa_vec` (closes FP8 vs `Q8_0` decode gap), **1.11x–1.31x** `fa` |
| **ggml-org/llama.cpp** | [#34025](https://github.com/ggml-org/llama.cpp/pull/34025) | `metal : support kv_rows for F8_E4M3 FLASH_ATTN_EXT` | **7.5x–48.6x** unified FP8 KV cache gather |
| **ggml-org/llama.cpp** | [#33990](https://github.com/ggml-org/llama.cpp/pull/33990) | `metal : enable sparse FA path for F8_E4M3 KV cache` | **9.7x–57.0x** sparse FP8 decode |
| **ggml-org/llama.cpp** | [#33915](https://github.com/ggml-org/llama.cpp/pull/33915) | `metal : skip FA F16 dequant scratch for non-quantized KV` | Removes unused full-layer F16 scratch reservation |
| **ml-explore/mlx** | [#5076](https://github.com/ml-explore/mlx/pull/5076) | `Fix VJP for repeated output arrays` | Fixes silent gradient drop in autograd VJP |
| **ml-explore/mlx** | [#5055](https://github.com/ml-explore/mlx/pull/5055) | `[CPU] Fix float64 support in convolution` | Fixes `float64` CPU convolution (`#4988`) |
| **vllm-project/vllm-metal** | [#1499](https://github.com/vllm-project/vllm-metal/pull/1499) | `[Bugfix] Make MLA paged attention inputs contiguous and validate layout` | Correctness & layout validation on paged MLA path |
| **vllm-project/vllm-metal** | [#1500](https://github.com/vllm-project/vllm-metal/pull/1500) | `[Bugfix] Clear load_inplace before caching LoRA requests in runtime` | Fixes stale LoRA request cache state |

#### Currently Exploring
- Head-tiled `simdgroup_matrix` Paged MLA with analytical Split-KV on Apple Silicon ([vllm-metal#1526](https://github.com/vllm-project/vllm-metal/pull/1526))
- Metal FlashAttention, FP8/quantized KV caches, and coalesced `IM2COL` ([llama.cpp#34042](https://github.com/ggml-org/llama.cpp/pull/34042), [#34045](https://github.com/ggml-org/llama.cpp/pull/34045))
- Metal memory reuse & autograd correctness in Apple MLX ([mlx#5087](https://github.com/ml-explore/mlx/pull/5087))

[LinkedIn](https://www.linkedin.com/in/nicolas-lobo-40194a402)
