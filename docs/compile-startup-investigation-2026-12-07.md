# Compile 首批 TTFT 定位：2026-12-07

本次允许修改代码，但没有创建 commit。定位范围仅限 Compile 首批 TTFT；不重跑验收矩阵。

## 结论与证据边界

已复现的是 **GPU 空闲后首批 prefill 变慢**，并非已经确认的 Compile decode 回退。eager 同样能复现。编译缓存/预热与设备持续负载状态是两个不同条件：编译产物仍在，GPU 空闲后的首批仍可能慢。

在这次 HTTP 时间线中，生成第一个 token 后，交给 SSE 的等待仅约 0.3–1 ms。慢的主要阶段在 prefill；该工程只编译 decode 的 tensor regions。正式负载期间 Dynamo unique_graphs 始终为 4，没有新图。

nvidia-smi 的独立采样同时看到 SM 时钟从约 472/525 MHz 到约 1935/1950 MHz 的波动。结合“只插入空闲即可重现”，GPU 电源管理/升频是主要解释。但采样约 130–140 ms 一次，且驱动字段有更新延迟；没有锁频、CPU 调度剖析或逐 kernel 硬件计数器，**不能把 GPU 升频认定为唯一原因，也不能精确归因之前全部 100 请求结果中的 C/P 差距**。

## 最小复现

`benchmark/diagnose_compile_startup.py` 直接使用真实 Qwen3-0.6B、paged KV、greedy，无 HTTP。先运行 B=1/16 的短输入 decode 预热，再运行 B=3、512 输入。每阶段用 CUDA synchronize 包住 wall time，并记录 Dynamo counters。

```bash
.venv/bin/python -m benchmark.diagnose_compile_startup --compile --idle-seconds 3 --output outputs/idle-C.json
.venv/bin/python -m benchmark.diagnose_compile_startup --idle-seconds 3 --output outputs/idle-P.json
```

下表是两组“空闲 3 秒 → prefill → 立即再次 prefill”。两者的形状都已运行过，第二组再次变慢，因此一次性 shape 编译无法解释它。

| 模式 | 第一组空闲后 / 紧接着，ms | 第二组空闲后 / 紧接着，ms |
|---|---:|---:|
| Compile | 285.3 / 99.9 | 351.5 / 101.7 |
| eager | 103.9 / 97.2 | 335.4 / 100.2 |

第一组 eager 没有明显惩罚，说明空闲后的状态变化本身也有波动，并非固定加时。Compile 的 decode 大致仍为 14–19 ms；没有发现与 prefill 量级相同的 decode 冷启动。

`benchmark/diagnose_compile_http.py` 运行真实 Uvicorn、scheduler 后台线程、独立 benchmark 客户端。先保留原先 16 个并发短请求预热，再启动客户端。每个客户端只测 8 个请求，c4、512 输入；同一服务运行两次客户端，分开记录。跟踪 admission、prefill/decode 开始结束、首 token 入队、首 SSE yield 和 GPU 状态。探针包装只存在于该诊断进程，不修改正常服务入口。

原流程存在时间空隙：

```text
服务端短请求预热结束
  → 新客户端进程启动、导入依赖、加载 tokenizer、准备 WildChat 输入
  → GPU 在此期间空闲（本次 HTTP 探针约 2.3 秒）
  → 正式请求到达，首批承担恢复负载状态的开销
```

## 修改与轻量验证

`benchmark/bench_serving.py` 增加 opt-in 参数：

```bash
--warmup-requests 8 --warmup-output-len 16
```

客户端完成所有数据准备后，用独立的 synthetic prompt、相同目标输入长度和当前 concurrency 预热，然后立即开始计时。预热不消耗正式输入的 RNG，不使用正式题目，失败会阻止正式测量，预热请求不计入正式结果；参数写入结果 metadata 并在终端显示。默认仍是 0，以保留原来的空闲首批测量语义。

这是 **测量流程的修正**，没有修改推理内核、scheduler 或模型数值计算。它用于区分“持续负载下性能”和“空闲后的首批性能”，并不会消除真实用户在空闲后发请求的延迟。此前原始数据仍然保留，不被新数据覆盖。

以下均为 n8、c4、512 输入，数字分别来自同一服务的两个独立客户端。8 个样本的 p99 接近最大值，仅用于定位首批问题，不代表统计验收。

| 预热位置 | 输出长度 | eager TTFT p99，ms | Compile TTFT p99，ms |
|---|---:|---:|---:|
| 仅客户端启动前的短请求预热 | 32 | 175.5 / 302.0 | 312.5 / 356.8 |
| 客户端准备完成后追加预热 | 32 | 164.1 / 159.6 | 158.8 / 160.0 |
| 客户端准备完成后追加预热 | 256（原实验长度） | 158.0 / 191.6 | 151.5 / 162.8 |

256 输出时，eager 吞吐为 188.6/193.5 tok/s，Compile 为 241.0/239.4 tok/s。该小实验中没有重现 Compile 独有的首批尾延迟恶化。没有进行新的百请求五重复验收，因此不据此改写原验收的 PASS/FAIL。

最后一组复现命令：

```bash
.venv/bin/python -m benchmark.diagnose_compile_http --compile --client-warmup --output-len 256 --output outputs/compile-ready.json
.venv/bin/python -m benchmark.diagnose_compile_http --client-warmup --output-len 256 --output outputs/eager-ready.json
```

这一预热配置只验证了 cache disabled 的 P/C。cache 性能验收继续使用原先固定历史与 fresh-server 方案；不能未经重新设计就把 synthetic warmup 套到 cache 验收并宣称等价，因为它会改变缓存占用。

## 数据与检查

- 原始日志、时间线、idle 对照：`outputs/2026-12-07/compile-investigation/`。
- `summary.json` 将每个客户端日志关联到原始 structured result，包含完整 summary。
- 3 个新增定向测试通过：关闭预热不访问 tokenizer；预热失败阻止测量；结果仅包含正式请求。
- 9 个既有 benchmark result 测试通过；`git diff --check` 通过。
- 所有诊断服务正常退出，无 commit。

剩余因果问题是区分电源管理、CPU 调度和驱动启动开销各占多少。如需进一步证实，应做短的固定时钟/不固定时钟对照或 trace，不能再仅凭 p99 推测编译行为。本次没有修改 GPU 时钟或开启常驻空转保温；后者会增加空闲耗电。
