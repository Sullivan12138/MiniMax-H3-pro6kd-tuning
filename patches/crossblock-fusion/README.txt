Experimental cross-block gated-residual + RMSNorm + AdaLN fusion.
Enable SGLANG_H3_FUSE_CROSS_BLOCK_NORM=1 with candidate H3 module.
Off by default. Uses same kernel/roundings as existing intra-block fusion.
Eager, resident, unwrapped DiT inference only; no Spectrum/Cache-DiT.
Validated a 3-block chain at rows 32 and 4720, hidden 5376, BF16 and FP32 gate fallback.
Max absolute error 0 in all four cases; attention/MLP are lightweight test stubs.
Not a full-model numerical correctness test.
Isolated microbenchmark: current fusion slower (about .157 ms vs .121 ms per boundary).
Warps 4/8/16 scanned. Measurements were collected while another GPU service was present;
do not use them as isolated hardware peak performance.
Do not enable by default. Full H3 request test awaits resource availability.
