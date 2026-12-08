# MiniEngine：CS349D Milestone 1–3 实验总结

**日期：2026-12-08 | GPU：RTX 3060 12GB | 模型：Qwen3-0.6B | BF16**

## 1. 总结

MiniEngine 从基于连续 KV Tensor 的 Continuous Batching 引擎，逐步演进为支持 PagedAttention、Packed Prefill、TorchInductor、CUDA Graph、Radix Prefix Cache 和 Retraction 的推理服务。

在 512-token 输入、256-token 固定输出的标准 HTTP Serving Benchmark 中，最终组合 F 在 8 并发下达到 **698.6 output tok/s**，相较 M1 的 148.5 tok/s 为 **4.71 倍**；请求完成延迟 p50 从 13.69 s 降至 2.82 s，TPOT p50 从 52.31 ms 降至 10.02 ms。在 16 并发下，F 达到 **964.9 output tok/s**。

PagedAttention 在 c8 达到课程的 2× 吞吐目标；`torch.compile` 与 CUDA Graph 的吞吐、TPOT 和完成延迟改善达到各自的 10% / 20% 目标。高复用 Radix Cache 达到共享前缀和多轮对话目标，Retraction 通过实际 KV Pool 耗尽恢复实验。最终验收时 168/168 测试通过，无跳过，已测准确率对照满足非劣界限。

**验收结论：主要保留功能与性能目标已经实现，但原始 M1–M3 尚未全部通过。** M1 缺少严格的 Naive/Static 对照；M3 Chunked Prefill 已撤回；低复用缓存的无回退证据不足；超长输入准入仍有明确缺陷。Compile 首批 TTFT 异常已得到定位线索和测量流程改进，但正式矩阵尚未重新验证。

## 2. 实验环境与统计口径

| 项目 | 最终验收配置 |
|---|---|
| 代码版本 | `b8cd9bad11e0a361c5021e47eb49de727ff76a23` |
| GPU / Driver | RTX 3060 12288 MiB / 616.92 |
| 模型 / 精度 | Qwen3-0.6B / BF16 |
| Python / PyTorch | 3.14.4 / 2.15.0 |
| Transformers / FlashAttention / Triton | 5.22.2 / 2.8.4 / 3.9.0 |
| Page size / Static memory fraction | 256 tokens / 0.60（主配置） |
| Max running / Graph buckets | 16 / 1, 2, 4, 8, 16 |
| 主 KV Pool | 221 usable pages，56,576 token slots |
| 标准负载 | 100 requests；512 input / 256 fixed output；greedy；seed 42 |
| 正式重复次数 | c4/c8/c16 各 5 轮；c1 仅诊断（B 1 轮，其余 2 轮） |

每条件启动新服务进程，排除预热，配对交替执行，单 GPU 串行测量。表内绝对数值为有效轮次中位数，增量统计采用逐对比值中位数，bootstrap 10,000 次、seed 42。因此两种统计口径可能略有差异。早期阶段实验使用不同配置和版本，单独列示，不与最终实验混合统计。

- **Throughput**：完整 HTTP 服务链路每秒生成的输出 token 总数，不是每个用户的生成速度。
- **TTFT**：从客户端请求开始到收到首 token 的时间，包含排队、Prefill 及传输等开销。
- **TPOT**：首 token 之后的平均每 token 耗时。
- **Completion latency**：从发出请求到完成的端到端时间。p50 反映典型请求，p99 反映尾部请求。

## 3. Baseline 定义与标准 Serving 结果

```text
B  Continuous Batching + contiguous per-request KV
│
└─ P  Paged KV + PagedAttention + Packed Prefill
   ├─ C  P + torch.compile
   │  └─ G  C + CUDA Graph
   │     └─ F  G + Radix Cache + Retraction
   └─ R  P + Radix Cache
```

P/C/G 不开启 Radix Cache 和 Retraction。R 用于隔离 Eager 路径下的缓存收益；F 是当前保留功能组合，不含 Chunked Prefill 或 HiCache。F/G 是最终组合对照，包含 Retraction 开关差异，并非严格只有一个缓存开关不同；正常高复用实验的收益主要体现缓存复用，不应归因于 Retraction。

### 3.1 Generation Throughput（tok/s）

| Baseline | c1（诊断） | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| B | 40.8 | 117.2 | 148.5 | — |
| P | 47.5 | 175.2 | 311.4 | 525.3 |
| C | 61.4 | 230.5 | 365.4 | 635.1 |
| G | 149.1 | 432.0 | 684.4 | 957.9 |
| R | 46.0 | 187.5 | 309.1 | 498.3 |
| **F** | **148.7** | **434.7** | **698.6** | **964.9** |

B 的 c16 五轮均因物理显存保护线被终止，峰值观测 11998 MiB；不是实测 CUDA OOM，不纳入吞吐比较。

### 3.2 端到端延迟（ms）

**Concurrency = 4**

| 模式 | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Completion p50 | Completion p99 |
|---|---:|---:|---:|---:|---:|---:|
| B | 198.56 | 242.99 | 32.54 | 41.22 | 8477.21 | 10711.32 |
| P | 157.54 | 189.55 | 21.61 | 27.45 | 5655.41 | 7074.90 |
| C | 153.62 | 333.58 | 16.43 | 20.62 | 4337.16 | 5393.97 |
| G | 145.99 | 339.24 | 8.70 | 9.30 | 2357.40 | 2521.88 |
| R | 160.24 | 185.86 | 20.46 | 24.67 | 5350.99 | 6452.14 |
| F | 148.27 | 348.83 | 8.65 | 9.15 | 2350.54 | 2533.61 |

**Concurrency = 8**

| 模式 | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Completion p50 | Completion p99 |
|---|---:|---:|---:|---:|---:|---:|
| B | 386.30 | 441.86 | 52.31 | 55.01 | 13685.85 | 14156.69 |
| P | 276.72 | 310.64 | 23.70 | 27.87 | 6310.53 | 7373.39 |
| C | 272.86 | 449.64 | 19.60 | 22.42 | 5273.98 | 5979.89 |
| G | 264.73 | 479.70 | 10.23 | 11.68 | 2876.68 | 3093.60 |
| R | 282.79 | 310.52 | 23.71 | 27.42 | 6288.05 | 7287.31 |
| F | 263.80 | 485.72 | 10.02 | 11.31 | 2823.04 | 3059.63 |

**Concurrency = 16**

| 模式 | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Completion p50 | Completion p99 |
|---|---:|---:|---:|---:|---:|---:|
| P | 525.18 | 564.37 | 25.72 | 27.93 | 7072.00 | 7269.02 |
| C | 521.27 | 733.19 | 20.94 | 24.35 | 5685.12 | 6428.32 |
| G | 522.43 | 696.02 | 13.78 | 15.77 | 3955.72 | 4201.32 |
| R | 554.06 | 590.16 | 27.14 | 30.94 | 7449.25 | 8078.45 |
| F | 522.00 | 717.90 | 13.54 | 15.49 | 3969.99 | 4080.72 |

以 c8 为例，F/B 的吞吐中位数之比为 4.71，TTFT p50、TPOT p50、Completion p50 分别下降约 32%、81%、79%。但 TTFT p99 从 441.86 ms 升至 485.72 ms，不能宣称全部延迟指标改善。普通负载下 G 与 F 的吞吐基本接近，不能证明缓存开启后一定更快。

## 4. Milestone 1：Batching & Continuous Batching

### 实现与历史实验

单请求 Decode 的线性层计算量小，GPU 利用率有限。M1 将多个请求的最后一个 token 组织成 Batch，合并执行模型 Forward；每个请求的 KV 仍然独立存储，按最长序列 Padding 后用 Attention Mask 隔离。Continuous Batching 在每轮完成请求后释放运行槽位，下一轮补入新请求，不必等待整个 Batch 结束。

2026-10-21 的历史实验（50 请求/条件，512 输入、256 输出上限，单轮）：

| 并发 | 吞吐 tok/s | 成功数 |
|---|---:|---:|
| 1 | 31 | 50/50 |
| 4 | 99 | 50/50 |
| 8 | 131 | 50/50 |
| 16 | 158 | 50/50 |

c16/c1 = **5.10×**，体现了 Batching 的扩展收益。另一个变长 c16 实验 50/50 成功，吞吐 150 tok/s；当时 CPU M1 测试 9/9 通过。

**判定：功能验证通过，并发扩展历史结果达到 5–7× 的量级，但 c1 Continuous Batching 并非独立 Naive Baseline。** 原始 Naive/Static 模式已无 CLI 入口，最终 B c16 也没有有效完整轮次，故严格课程性能对照未验证。

## 5. Milestone 2：Paged KV + Compile + CUDA Graph

### 5.1 PagedAttention 与 Packed Prefill

M1 的 KV 随生成长度增长而反复 `torch.cat`，Batch 内还需 Padding 和提取有效 KV，带来动态分配及数据搬运。M2 预分配固定 KV Pool，Scheduler 分配和回收物理 Page；Attention Kernel 通过 Page Table 读取 KV，并将新的 K/V 写入对应槽位。Packed Prefill 将多个 Prompt 拼接为变长输入，避免 Padding 计算。

```text
Request token IDs → Scheduler → Page allocation / Page Table
                              ↓
                 Packed Prefill / Batched Decode
                              ↓
                FlashAttention + Paged KV Pool
                              ↓
                     Sampling → SSE 输出
```

本模型每个 token 的全层 KV 存储量为 `2 × 28 × 8 × 128 × 2 bytes = 112 KiB`，256-token 全层逻辑页为 28 MiB。主池含 scratch 共 222 页，约 6216 MiB。权重、临时激活、Graph 工作区等另占显存，因此池容量不等于峰值显存。

| 并发 | P/B 吞吐配对比值 | 课程目标 |
|---|---:|---|
| c4 | 1.520× | 未达 2× |
| c8 | **2.123×** | 达标；95% CI [2.019, 2.192] |
| c16 | — | 最终 B 保护终止 |

历史 M2 Part B（10-29）另有 512/256、c16 两对实验，Paged 586.1 tok/s，Batched 168.2 tok/s，平均配对加速比 3.51×。该历史结果使用 static fraction 0.68，不与最终数据合并。

**判定：Paged + Packed Prefill 的组合吞吐目标通过。** 未单独量化两项技术各自的贡献。

### 5.2 torch.compile 与 CUDA Graph

`torch.compile` 针对 Decode 的 Tensor Regions 做编译与融合，减少小算子的 Dispatch / Launch 开销。CUDA Graph 使用固定 Batch Bucket 和稳定 Tensor 地址，运行时更新输入内容后 Replay 已捕获的 Decode Forward，Sampling 保留在 Graph 外。

| 指标（逐对比值中位数） | c4 | c8 | c16 |
|---|---:|---:|---:|
| Compile 吞吐增益 C/P | +29.3% | +18.8% | +23.9% |
| Compile TPOT p50 降低 | 23.0% | 16.1% | 21.1% |
| Compile Completion p50 降低 | 22.7% | 14.4% | 19.6% |
| Compile TTFT p99 变化 | +67.3% | +45.9% | +27.2% |
| Graph 吞吐增益 G/C | +87.0% | +87.3% | +50.8% |
| Graph TPOT p50 降低 | 46.6% | 46.7% | 34.1% |
| Graph Completion p50 降低 | 45.3% | 44.6% | 30.8% |

**判定：Compile 的 10% 和 Graph 的 20% 目标在吞吐及 Decode/Completion p50 上均达到，首 token 尾延迟不能宣称全面达标。** CUDA Graph 是本轮最显著的单项 Decode 加速。结果符合小模型 Launch Overhead 占比较高的解释，实际开销分摊仍需 Profiler 测量。

历史 11-09 Part C 实验还覆盖 c32：Eager/Compile/Graph 分别为 890.2 / 1065.0 / 1260.8 tok/s（三轮均值），全矩阵 1800/1800 请求成功。这是独立历史实验，不是最终 F 的 c32 性能。

### 5.3 Page Size 与 Graph Bucket 验证

Page 256/512 单轮对照中，P 的吞吐分别为 456.7/513.0 tok/s，F 为 665.7/654.1 tok/s，均完成 16/16 请求；仅用于运行验证，不能选定最优 Page Size。当前 CLI 默认 256 且只接受 256 的倍数，与课程默认 32 的规格不同。Graph 非满 Batch（3/7/15）分别完成 6/6、14/14、30/30 请求，验证了 Bucket Padding 和缩小 Batch 的服务链路。

## 6. Milestone 3：Chunked Prefill、Radix Cache 与 Retraction

### 6.1 Chunked Prefill（已撤回）

Chunking 的目标是限制单轮 Prefill 的 query-token 数，从而约束 Activation Memory。历史实现已能正确分块并完成请求，但没有同时达到 OOM 避免与正常负载无回退目标。

11-23 的健康基线实验：1024 input / 32 fixed output，c16，16 请求，每配置三轮。最初的 completion-first、chunk 512 对照如下：

| 配置 | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | 吞吐 tok/s |
|---|---:|---:|---:|
| Unchunked | 1014.7 / 1016.2 | 24.1 / 49.0 | 291.6 |
| Chunk 512 | 984.4 / 1867.9 | 40.3 / 58.4 | 201.8 |

吞吐下降约 30.8%，TPOT p50 增加 67.6%。原因之一是早完成 Prefill 的请求已经开始 Decode，而后续大块 Prefill 仍插入执行，拉长 Token 间隔。后续调整 Chunk Budget 和 Prefill Scheduling Policy，Fair-share + 4096 在独立对照中将 c16 的 TPOT p50 回退缩至约 6.2%，吞吐仍低 7.3%。

历史 MMLU200 为 37.5%（关闭）和 38.5%（开启）。在高内存压力下出现超时，却没有复现明确的 CUDA Activation OOM，因此不能作为 OOM 避免证据。

**判定：原始 Part A 未通过，当前最终版本已撤回该功能。** 后续若恢复，应重新进行真实 OOM A/B、健康负载无回退和 MMLU 对照。

### 6.2 Radix Prefix Cache

按完整 Page 复用历史 Prompt / 已提交 Generation KV。命中时借用缓存页并 Pin，跳过匹配前缀的 Prefill，只计算未命中的 Suffix。请求完成时可发布新完整页，释放私有尾页并 Unpin；Pool 不足时可淘汰未被 Pin 的缓存页。历史实现还进行了多页 Radix Edge 路径压缩和基于 Heap 的 LRU 淘汰优化，但未做前后版本独立 A/B，不能量化这两项的单独加速。

**高复用正式实验**：Shared 为 10 组×10 问、prefix 参数 2000、c4；Multiturn 为 8 Sessions×10 Turns、c4、固定历史重放；均为最大输出 8 tokens（不是固定输出 8）。每模式五轮，分别完成 100/100、80/80 请求。此处吞吐是 requests/s 的配对比值，不与标准 Serving 的 tok/s 混用。

| 负载 | 对照 | 吞吐加速比（95% CI） | TTFT p50 降低 |
|---|---|---|---:|
| Shared | R/P | 2.600× [2.364, 2.657] | 89.7% |
| Shared | F/G | 3.152× [3.043, 3.169] | 91.4% |
| Multiturn | R/P | 2.062× [1.877, 2.098] | 75.9% |
| Multiturn | F/G | 2.565× [2.510, 2.603] | 78.9% |

Shared 命中率 83.80%，Multiturn 82.40%。首轮 0%，后续约 84%–97%（末轮约 91.8%）；因为共享页按 256 token 对齐，命中比例可以随 Prompt 增长暂时下降，不必逐轮严格单调。固定历史用于控制 A/B 输入，并非真实生成历史完全等价的证明。

**Prefix Length Sweep**：

| Prefix 参数（tokens） | 吞吐加速比 | 命中率 |
|---:|---:|---:|
| 200 | 0.985× | 0% |
| 500 | 1.320× | 71.1% |
| 2000 | 2.600× | 83.8% |
| 4000 | 3.603× | 84.3% |

2000 为五对正式结果，其余为单次探索扫点。200-token 前缀短于 Page Size，基本无有效整页复用；更长前缀可跳过更多 Prefill。

**判定：Shared 的 ≥2× 吞吐、≥50% TTFT p50 降低，以及 Multiturn 的 ≥50% 吞吐增益、≥50% TTFT p50 降低均通过。** 不宣称 TTFT p99 同幅度改善。

### 6.3 低复用负载回归

最新补测为每轮 100 请求、256–512 input / 32 fixed output，c4/c16，各五对；与先前 32 请求实验独立统计。

| 对照 | 吞吐变化（95% 比值区间） | TPOT p50 变化 | 判定 |
|---|---|---:|---|
| c4 R/P | -3.9% [0.887, 1.224] | +7.2% | INCONCLUSIVE |
| c4 F/G | -0.6% [0.963, 1.010] | 0.0% | INCONCLUSIVE |
| c16 R/P | -11.4% [0.826, 1.112] | +19.3% | INCONCLUSIVE |
| c16 F/G | -0.7% [0.972, 1.055] | -0.4% | INCONCLUSIVE |

F/G 的吞吐和 TPOT 接近，但部分 TTFT 区间未满足容忍边界；Eager c16 的中位回退值得关注，区间仍跨越无回退边界。不能证明稳定回退，也不能宣称全部指标无回退。当前未将开销归因于特定缓存函数；零命中 Suffix Prefill、查找/发布、引用维护和调度交错都可能产生影响。c1 未追加正式补测。

### 6.4 Retraction（Bonus）

当 Decode 需要新增 Page 而固定 KV Pool 无法满足时，撤回一个活跃请求，归还私有页并解除共享页 Pin；将原 Prompt 与已输出 Token 组成 Replay Context，等待剩余请求释放容量后重新 Prefill，避免重复发送已提交 Token。Victim 优先选择剩余生成预算最大者，同等情况下选择较年轻请求。仅恢复逻辑 KV Pool 耗尽，而非任意 CUDA OOM。

最终压力实验：static fraction 0.20，46 个可用页，768 input / 2 fixed output，16 请求/c16。

| 路径 | Retraction OFF | Retraction ON |
|---|---|---|
| Eager + Cache | 12/16 成功，4 个 KV Pool 耗尽错误 | 16/16 成功，4 次实际撤回 |
| Compile + Graph + Cache | 12/16 成功，4 个 KV Pool 耗尽错误 | 16/16 成功，4 次实际撤回 |

开启后各生成 32 个输出 Token，与请求目标一致。独立取消测试中，无共享页 20/20、有共享页 10/10 成功恢复后续服务与页账本。历史 11-25 还在 287 usable pages、5120-token 输入的另一压力点验证了 1/16 → 16/16 的恢复。

**判定：Retraction 加分项通过。** 这是故障恢复实验，不是物理显存极限或吞吐收益测试。

## 7. 准确率与正确性

| Baseline | MMLU（200题） | GSM8K（100题） |
|---|---:|---:|
| B | 34.0% | 34% |
| P | 33.5% | 37% |
| C | 33.0% | — |
| G | 33.0% | — |
| R | 34.5% | — |
| F | 33.5% | 36% |

MMLU200 的 C/P、G/P、R/P、F/G、F/B 通过 2 个百分点非劣界限。P/B 扩到 1000 题后为 B 380/1000、P 375/1000，下降 0.5 个百分点，单侧 95% 上界 1.4 个百分点，确认通过。GSM8K 已测 B/P/F 对照通过 5 个百分点非劣界限。

这些结果支持所测范围的聚合准确率非劣，不代表逐 token 一致或模型质量提高。GSM8K P/B、F/B 分别有 49/100、47/100 道解析答案不同，尚未归因；结果保存时存在截断问题，完整逐样本审计仍有缺口。

最终冻结版本测试：**168/168 通过，0 跳过，包含真实 CUDA 集成**。

## 8. TTFT p99 异常定位

正式矩阵中 Compile TTFT p99 上升约 27%–67%，最慢请求集中在首波。后续直接 Engine 对照（无 HTTP）发现 Eager 和 Compile 均可在 GPU 空闲后出现 Prefill 延迟尖峰：

| 路径 | 空闲3秒 → 立即再执行（第1组，ms） | 第2组（ms） |
|---|---:|---:|
| Eager | 103.9 → 97.2 | 335.4 → 100.2 |
| Compile | 285.3 → 99.9 | 351.5 → 101.7 |

正式诊断期间 Dynamo unique_graphs 保持为 4，无新增编译图；从首 token 生成到 SSE 交付只约 0.3–1 ms。GPU 时钟采样观测约 472/525 MHz 至 1935/1950 MHz 的变化。原流程在服务端预热结束到客户端准备完成之间有约 2.3 秒 GPU 空闲。

```text
旧：Server warmup → Client 初始化/Tokenizer/数据准备 → GPU idle → 正式请求
新：Server warmup → Client 初始化/数据准备 → Client warmup → 正式请求
```

`bench_serving.py` 新增可选参数 `--warmup-requests 8 --warmup-output-len 16`，默认关闭，预热请求不计入正式结果。

| c4、n8、512 input | Eager TTFT p99（ms） | Compile TTFT p99（ms） |
|---|---|---|
| 旧预热，32 output | 175.5 / 302.0 | 312.5 / 356.8 |
| 新预热，32 output | 164.1 / 159.6 | 158.8 / 160.0 |
| 新预热，256 output | 158.0 / 191.6 | 151.5 / 162.8 |

**结论：已复现 GPU 空闲后 Prefill 变慢，电源管理/升频是有证据支持的主要解释，但不是已确认的唯一原因。** 新预热流程更适合持续负载测量，不消除真实空闲用户的首批延迟。未做锁频或细粒度 Trace，n8 诊断也不替代百请求五轮正式验收；原 p99 数据应保留。缓存实验的预热不能直接沿用这一改动，因为预热会改变缓存内容。

## 9. 验收矩阵与剩余事项

| 项目 | 判定 | 主要依据 |
|---|---|---|
| M1 Batching / Continuous Batching | 功能通过，性能对照未完整验证 | 历史 c16/c1 5.10×；缺独立 Naive/Static |
| M2 Paged + Packed Prefill | PASS | c8 2.123× |
| M2 Compile | PASS（Decode/Completion p50 与吞吐） | +18.8%～29.3%；TTFT p99 回退 |
| M2 CUDA Graph Bonus | PASS（Decode/Completion p50 与吞吐） | +50.8%～87.3% |
| M2 Page Size | 冒烟通过，规格有差异 | 256/512 各一轮，默认值非课程要求的32 |
| M3 Chunked Prefill | 未通过 / 已撤回 | 无明确 activation OOM A/B；性能回退 |
| M3 Shared / Multiturn | PASS（吞吐及 TTFT p50） | 高复用目标通过 |
| M3 普通低复用无回退 | INCONCLUSIVE | 部分区间跨容忍界限；c1 未补测 |
| M3 Retraction Bonus | PASS | Eager / Graph 路径 12/16 → 16/16 |
| 准确率非劣 | PASS（已测范围） | MMLU、GSM8K |
| 超长输入准入 | FAIL | BND-01 |
| 正常 30 分钟长稳 | NOT VERIFIED | 按既定范围未重跑 |

### 9.1 BND-01：实际缺陷，优先修复

50,012-token 输入需要 196 页；KV Pool 有 221 个可用页，但 Graph 只支持 160 个逻辑页（40,960 token）。当前准入仅检查 KV 页容量，错误地允许超出受支持上下文的请求进入。探针未获得预期 4xx，达到 11526 MiB 后被外部保护器终止。没有实际观察到 Graph Decode 越界或 CUDA OOM。

应在昂贵 Forward 之前同时核对后端支持的上下文上限、请求生成预算以及 Pool 容量，或明确实现受支持的扩展路径。独立补测已验证普通 KV 容量拒绝和采样冲突返回 422、后续正常请求返回 200，但 BND-01 尚未修复。

### 9.2 后续工作建议（按优先级）

1. 修复 BND-01，并验证拒绝后服务仍能正常运行。
2. 若目标是严格完成课程，恢复 Chunked Prefill，补齐 OOM/无回退/准确率实验；恢复独立 Naive/Static 对照。
3. 使用修正后的客户端预热重跑标准性能矩阵；针对低复用缓存开销进行受控分析，补齐无回退证据。
4. 对齐实际依赖与项目声明：torch 2.15.0 vs 2.8.0、transformers 5.22.2 vs 5.23.0、flash-attn 2.8.4 vs 2.8.3.post2；补充 datasets 依赖声明。尚未通过干净环境重装验证。
5. 按需要补充长稳、Page Size 重复实验、完整输出审计和 RTX 4060 独立结果。

HiCache 暂停，不纳入前三阶段保留功能的验收；未进行的实验不视为已通过。

## 10. 数据来源与复现索引

本总结整理自以下上传记录，不包含新的源码审查或 GPU 实验。原始 JSON、日志和终端截图未随本总结重新生成；正式提交课程时仍需保留相应原始证据。

| 文件 | 用途 |
|---|---|
| `MiniEngine_全部实验结果_2026-12-08.xlsx` | 正式性能、增量统计、准确率、缓存与回归、边界及运行索引 |
| `milestone1(1).md` / `milestone2(1).md` / `milestone3(1).md` | 课程原始目标与交付要求 |
| `final-acceptance-2026-12-07.md` | 最终冻结版本验收、配对统计、压力测试 |
| `necessary-followup-2026-12-07.md` | 100请求低复用、独立取消、HTTP 拒绝及依赖补测 |
| `compile-startup-investigation-2026-12-07.md` | TTFT 定位与客户端预热改进 |
| `m1-benchmark-2026-10-21.md` | M1 历史吞吐扩展 |
| `m2-part-b-local-2026-10-29.md` / `m2-part-c-local-2026-11-09.md` | M2 历史性能 |
| `m3-part-a-local-results-2026-11-23.md`、同日 chunk/healthy/policy sweep 记录 | Chunked Prefill 实验及失败原因 |
| `m3-part-b-implementation-plan.md`、11-24/11-30/12-01 Part B 记录 | 缓存设计、结构优化与回归历史 |
| `m3-retraction-implementation-plan.md` / `m3-retraction-local-results-2026-11-25.md` | Retraction 策略及历史压力实验 |

仓库内原始结果目录（按上传报告所记录的路径）：

- `outputs/2026-12-07/final-acceptance-b8cd9ba/`：`standard-summary.json`、`cache-summary.json`、`low-reuse-summary.json`、`pressure-summary.json`、`boundary-summary.json`、`accuracy-initial-summary.json`、`accuracy-expanded-mmlu.json`、`evidence-index.json`。
- `outputs/2026-12-07/necessary-followup/`：独立 HTTP 拒绝、取消及必要补测相关记录（具体路径以原报告为准）。
- `outputs/2026-12-07/compile-investigation/`：直接 Engine/HTTP 诊断与 GPU 状态时间线。

最终结论：MiniEngine 已通过逐阶段 A/B 实验证明主要推理优化具有实质收益，能够在本地 RTX 3060 上提供接近 1,000 output tok/s 的 16 并发服务性能，并具备高复用 KV 缓存与 KV Pool 耗尽恢复能力；尚未完成的课程项和已知边界缺陷应与这些已验证成果分别记录。
