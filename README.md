# MiniMax-H3 PRO6000D tuning

MiniMax-H3 在 NVIDIA RTX 6000D / SM120 上的算子分析、Attention 基准与 Ulysses 流水实验。

这些是实验代码快照，不是生产发布。原版 H3 的完整测试保持 50 步；SageAttention 改变数值计算精度。Ulysses 2+2+3 补丁只完成数值正确性验证，尚未证明实际通信重叠或端到端加速。

## 基线与环境

- 单机 8 卡，SP8 / Ulysses8、TP1、Ring1；DiT 常驻，文本编码器逐层卸载。
- 视频 1344×768、124 帧、24 FPS，50 步，seed 1101。
- Prompt: `A small sailboat crosses a calm lake at sunrise, with soft rippling water and birdsong.`
- `performance-mode=speed`，完整形状请求预热后计时；重复提示词命中文本条件缓存。
- 原测试镜像 `lmsysorg/sglang:v0.5.23`，挂载本地 SGLang checkout；镜像标签不等同于挂载源码版本。
- PyTorch `2.14.1+cu130`，cuDNN `92400`，FlashInfer `0.7.2`。
- SageAttention 1.0.6 用于旧 QK INT8 / PV FP16 实验；2.2.0 源码构建用于 QK INT8 / PV FP8，目标 `sm_120a`。在该 PyTorch 环境中，构建选项需从 C++17 调整为 C++20。

## 目录

| 路径 | 内容 |
|---|---|
| `profiling/` | H3 每层 CUDA Event 计时及汇总 |
| `experiments/attention-audit/` | QKV shape/stride、实际 CUDA kernel 审计，以及 cuDNN/Sage 微基准 |
| `experiments/sage-quality/` | Sage INT8/FP16 接入、真实 QKV 基准、视频/音频相似度 |
| `experiments/sage-fp8-quality/` | Sage INT8/FP8 接入、真实 QKV 与完整50步验证 |
| `patches/ulysses-223/` | 每卡7个head拆成2+2+3的实验补丁、源码快照、8卡测试 |
| `results/` | 精简测量数据；不含权重、视频、真实激活和大型trace |

## 已测结果

同形状随机输入微基准：Q/K/V `[37760,7,128]`，stride `[2688,384,1]`，BF16 输入输出，非因果，分段 `[0,37730,37760]`，预热10次、测量30次。下表取各次独立实验中位数，不是同一轮重复测量。

| 路径 | 时间 |
|---|---:|
| PyTorch BF16 FlashAttention | 约36.0 ms |
| cuDNN BF16 | 36.21 ms |
| Sage QK INT8 / PV FP16 (1.0.6) | 28.44 ms |
| Sage QK INT8 / PV FP8 (2.2.0) | 19.32 ms |

真实QKV微基准：INT8/FP16 为28.67 ms，INT8/FP8 为19.66 ms，对应BF16约36 ms。旧版FP16路径的30-token padding保留BF16；FP8路径同时处理有效与padding段。Sage计时包含量化、K平滑、保守的K复制、转换和输出拼接。

| 完整50步请求 | 服务端时间 | 平均PSNR | 平均灰度SSIM | 音频波形相关系数 |
|---|---:|---:|---:|---:|
| BF16基线（FP16对照轮） | 180.24 s | — | — | — |
| QK INT8 / PV FP16 | 162.27 s | 26.73 dB | 0.841 | 0.953 |
| BF16基线（FP8对照轮） | 180.21 s | — | — | — |
| QK INT8 / PV FP8 | 139.31 s | 25.39 dB | 0.800 | 0.878 |

仅一条prompt/seed，不能证明总体质量或无损。PSNR/SSIM衡量与BF16结果的相似程度，不是生成质量评分。尚未做听感、音画同步、多提示词统计验收。每次正式请求仅测一次，不能给出延迟置信区间。

## 运行微基准

脚本保留实验容器路径约定：将 `experiments/attention-audit` 挂载到 `/profile`。在已有兼容 PyTorch/CUDA/SageAttention 环境中：

```bash
python /profile/bench_cudnn.py
# 在 SageAttention 1.0.6 环境运行：
python /profile/bench_sage_v1.py
# 在 SageAttention 2.2.0 + SM120 扩展环境运行：
python /profile/bench_sage_fp8.py
python /profile/check_fp8.py
```

`bench_real.py` 需要实验中截取的 `real_qkv.pt`，未包含在仓库中；其读取位置见脚本。重放时重新构建交错stride。`instrument.py` 是追加到对应 H3 DiT 模块的实验hook，不是可直接独立执行的CLI。hook含模型前向替换，只用于推理测试。Sage切换使用挂载目录内的 `SAGE` 文件，误差采样使用 `COMPARE` 文件。

## Ulysses 2+2+3

启用变量：

```bash
export SGLANG_H3_ULYSSES_HEAD_GROUP_SIZES=2,2,3
```

相对于实验 SGLang checkout 应用 `patches/ulysses-223/ulysses-223.patch`，或将目录中的 `usp.py`、`minimax_h3.py` 挂载到对应模块路径。所有rank必须一致配置。`minimax_h3_fp8.py` 是带前述FP8 hook的组合版本，只用于实验。

8卡独立正确性检查（在能导入SGLang与对应kernel的环境）：

```bash
torchrun --standalone --nproc-per-node=8 patches/ulysses-223/test_distributed.py
```

已验证小形状传输顺序、小形状Attention、真实形状Attention（本地4720行、56全局head、D128），各重复3次，所有rank相对串行BF16路径的最大绝对误差为0，非法分组会报错。测试脚本通过替换模块函数运行候选代码，不启动H3服务。

此实现预先提交3组输入交换，等待各组后执行Attention，再异步提交输出交换，通过NCCL Work依赖协调CUDA流；仅支持eager推理。是否真正重叠、是否提速，需要CUDA时间线与完整请求测量，当前没有相关性能结论。补丁基于实验源码快照，未声称可直接应用于任意上游main版本。

## 来源与许可

### 跨层残差 / Norm / AdaLN 融合实验

代码位于 `patches/crossblock-fusion/`，测量结果位于 `results/crossblock-fusion/`。
在已有 Norm+AdaLN、QK Norm+RoPE、SwiGLU 和层内门控残差融合之外，尝试将上一层 MLP 门控残差与下一层 RMSNorm+AdaLN 合并。

- 默认关闭，通过 `SGLANG_H3_FUSE_CROSS_BLOCK_NORM=1` 启用候选模块中的跨层路径。
- `crossblock.patch` 的基线是本仓库 `patches/ulysses-223/minimax_h3.py`，不是任意上游 main。
- 仅用于 eager、DiT 常驻、未包装 block 的推理；不支持 Spectrum/Cache-DiT。
- 3层链路在本地行数32和4720、隐藏维度5376下验证，包含BF16 gate及FP32 fallback，最大绝对误差均为0。Attention/MLP使用轻量测试替身，因此这不等于完整H3数值验收。
- 微基准中原路径约0.121 ms，新融合约0.157 ms；扫描4/8/16 warps均未获得加速，**不建议默认启用**。
- 测量时GPU上另有服务，存在资源共享限制；尚未运行完整H3请求的性能或质量验证。

`test_fusion.py` 和 `bench_tune.py` 保留实验路径 `/tmp/crossblock-fusion`，运行时需将候选目录挂载到该位置，并提供与前述实验匹配的SGLang源码和依赖。`minimax_h3_fp8.py` 另外包含已有Sage FP8 hook。

参见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本仓库不包含模型权重、第三方安装包、访问凭据或机器连接配置。
