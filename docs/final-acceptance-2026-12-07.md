# MiniEngine M1–M3 保留功能收尾验收 — 2026-12-07

**未全部通过，不能签字为“所有 milestone 都达标、没有问题”。** 主要加速、准确率非劣、高复用缓存与retraction恢复得到支持；超长输入准入存在明确缺陷，低复用无回退证据不足。正常30分钟长稳按用户决定标未验证。

本轮没有修改运行时、测试、runner或依赖环境。HiCache暂停，已撤回的Chunked Prefill排除，不宣称原始M3 Part A通过。

## 1. 状态与测量口径

| 项目 | 结论 | 依据/边界 |
|---|---|---|
| 现有测试 | PASS | 168/168，0跳过，含真实CUDA集成 |
| M1原始naive/static性能及c16扩展 | INCONCLUSIVE | 旧方法无CLI入口；当前B c16五轮保护终止 |
| Paged至少2x | PASS（c8） | 配对2.123x，95%区间[2.019,2.192]；c4未达2x |
| Compile/Graph增量 | PASS（decode指标） | c4/8/16吞吐、TPOT/completion p50达标；TTFT尾延迟有回退 |
| 准确率非劣 | PASS（限定样本/比较） | MMLU200全模式，P/B扩1000；GSM8K100 B/P/F |
| Shared / multiturn目标 | PASS | eager及Graph两条cache on/off，每项5对 |
| 普通低复用无回退 | INCONCLUSIVE | 部分区间跨5%/10%界限；c1不追加 |
| Retraction恢复 | PASS | 两路径off均12/16，on均16/16，各真实撤回4次 |
| Page256/512 | 运行冒烟PASS | 各16/16，每条件仅一轮，不据此选最佳页大小 |
| 非满Graph batch3/7/15 | HTTP冒烟PASS | 6/6、14/14、30/30，不替代逐token数值证明 |
| 超长输入准入 | FAIL | BND-01，见下文 |
| 正常30分钟长稳 | NOT VERIFIED | 前置边界探针中断；用户选择直接收尾 |
| 环境清单一致性 | 存在差异 | 三项固定版本不匹配；未做干净重装 |

代码冻结于b8cd9bad11e0a361c5021e47eb49de727ff76a23；RTX3060 12288MiB，Qwen3-0.6B、BF16、greedy。实际Python3.14.4、Torch2.15.0、Transformers5.22.2、FlashAttention2.8.4、Triton3.9.0、驱动616.92。清单固定torch2.8.0、transformers5.23.0、flash-attn2.8.3.post2。accuracy还使用未直接列入bench extra的datasets5.1.0。保持现状，没有为实验更换依赖。

主配置page256、static fraction0.60、max-running16，graph buckets=1/2/4/8/16。每条件新进程、排除预热、交替正反模式顺序，单GPU串行测量。配对轮次bootstrap中位比值，10000次、seed42；不是把500请求当500次独立服务重复。

[协议](../outputs/2026-12-07/final-acceptance-b8cd9ba/PROTOCOL.md) · [环境](../outputs/2026-12-07/final-acceptance-b8cd9ba/preflight/runtime-provenance.json) · [依赖差异](../outputs/2026-12-07/final-acceptance-b8cd9ba/preflight/dependency-conformance.json) · [测试](../outputs/2026-12-07/final-acceptance-b8cd9ba/preflight/test-summary.json)

## 2. 标准serving和准确率

每轮100请求，512输入、256固定输出，seed42。每请求一次prefill产生首token，再做255次decode；吞吐为完整HTTP链路输出token/s。下表是有效轮次中位数。c4/8/16各5轮；c1按用户要求停止剩余重复，仅作诊断。

| 配置 | c1（诊断） | c4 | c8 | c16 |
|---|---:|---:|---:|---:|
| B M1 continuous | 40.8（1轮） | 117.2 | 148.5 | 保护终止 |
| P Paged eager，cache/retraction关 | 47.5（2轮） | 175.2 | 311.4 | 525.3 |
| C P+compile | 61.4（2轮） | 230.5 | 365.4 | 635.1 |
| G C+Graph | 149.1（2轮） | 432.0 | 684.4 | 957.9 |
| R P+radix cache | 46.0（2轮） | 187.5 | 309.1 | 498.3 |
| F Graph+cache+retraction | 148.7（2轮） | 434.7 | 698.6 | 964.9 |

| 并发 | P/B吞吐配对中位 | C/P吞吐 | G/C吞吐 | C/P TTFT p99比值 |
|---|---:|---:|---:|---:|
| 4 | 1.520 | 1.293 | 1.870 | 1.673 |
| 8 | 2.123 | 1.188 | 1.873 | 1.459 |
| 16 | 缺有效对照 | 1.239 | 1.508 | 1.272 |

Compile的TTFT p99上升约27%～67%，原因未定位，不能用decode收益声称全部延迟改善。B c16五轮均越过11520MiB保护线，完成数16/16/16/32/32（目标每轮100），观测峰值11998MiB；这是保护终止，不是CUDA OOM证明。用户中止的c1 pair2/B单独保留，不纳入完整性能结果。

[全部TTFT/TPOT/completion及配对统计](../outputs/2026-12-07/final-acceptance-b8cd9ba/standard-summary.json) · [c8/c16遥测](../outputs/2026-12-07/final-acceptance-b8cd9ba/standard/telemetry-c8-c16.json)

| 配置 | MMLU200 | GSM8K100 |
|---|---:|---:|
| B | 68/200 | 34/100 |
| P | 67/200 | 37/100 |
| C | 66/200 | 精简范围未测 |
| G | 66/200 | 精简范围未测 |
| R | 69/200 | 精简范围未测 |
| F | 67/200 | 36/100 |

MMLU200：C/P、G/P、R/P、F/G及F/B通过2pp非劣界限。P/B最初证据不足，扩到1000：B380、P375，下降0.5pp，单侧95%上界1.4pp，确认通过。998题唯一映射；896/976题截断键冲突保留，统计覆盖全部兼容配对，不丢题或擅定身份。

GSM8K B/P/F为34%/37%/36%，相关对照通过5pp非劣界限。样本有限，不证明质量改善或逐token等价。P/B有49/100题解析答案不同，F/B有47/100题不同，尚未归因；现有结果会截断长输出，完整输出审计有缺口。

[初始准确率](../outputs/2026-12-07/final-acceptance-b8cd9ba/accuracy-initial-summary.json) · [MMLU1000确认](../outputs/2026-12-07/final-acceptance-b8cd9ba/accuracy-expanded-mmlu.json) · [固定样本](../outputs/2026-12-07/final-acceptance-b8cd9ba/accuracy-fixtures/mmlu.json)

## 3. Cache、回归和retraction

Shared：10组×10问，c4，prefix参数2000、question-len0、max-tokens8；实际完整prompt平均2336.9token。Multiturn：8sessions×10turns，c4，system repeats48、max-tokens8，所有模式重放同一canonical历史。每模式各5轮，每轮分别100/100、80/80。

| 负载/对照 | 吞吐配对比值 [95% CI] | TTFT p50比值 [95% CI] | 状态 |
|---|---:|---:|---|
| shared-target R/P | 2.600 [2.364, 2.657] | 0.103 [0.102, 0.130] | PASS |
| shared-target F/G | 3.152 [3.043, 3.169] | 0.086 [0.085, 0.108] | PASS |
| multiturn-target R/P | 2.062 [1.877, 2.098] | 0.241 [0.233, 0.255] | PASS |
| multiturn-target F/G | 2.565 [2.510, 2.603] | 0.211 [0.206, 0.217] | PASS |

Shared命中率83.80%、multiturn82.40%。MT turn0=0；后续约88.5%、86.8%、85.2%、83.6%、94.4%、96.7%、95.0%、93.4%、91.8%。完整页数不变而prompt增长时比例暂降，新增完整页时跳升，不是逐轮严格单调。实时输出差异不改变后续输入，canonical历史保证A/B可比；不宣称输出等价。

单次前缀扫点200/500/4000：吞吐比0.985/1.320/3.603，命中0%/71.1%/84.3%；2000使用五对数据。单次扫点仅展示负对照/趋势。自然max-tokens是上限，不能笼统称固定8token。

[Cache正式统计与逐轮命中](../outputs/2026-12-07/final-acceptance-b8cd9ba/cache-summary.json) · [扫点](../outputs/2026-12-07/final-acceptance-b8cd9ba/cache-prefix-sweep-summary.json) · [canonical历史](../outputs/2026-12-07/final-acceptance-b8cd9ba/cache/multiturn-fixture.json)

低复用：每轮32请求，输入256～512、固定输出32，c4/c16各5对。界限为吞吐区间下界>=0.95、p50上界<=1.05、p99上界<=1.10。c1按用户要求不追加。

| 并发/对照 | 吞吐比值 [95% CI] | 未完成非劣证明的指标 | 总状态 |
|---|---:|---|---|
| c4 R/P | 1.060 [0.965, 1.234] | ttft50, ttft99 | INCONCLUSIVE |
| c4 F/G | 1.042 [0.913, 1.118] | throughput, ttft50, ttft99, tpot50, tpot99, completion50, completion99 | INCONCLUSIVE |
| c16 R/P | 0.974 [0.963, 1.161] | ttft50 | INCONCLUSIVE |
| c16 F/G | 0.969 [0.952, 1.119] | ttft99 | INCONCLUSIVE |

没有区间完全处于回退区的稳定回退项，但部分区间跨门槛，因此不能称“within noise已通过”。中位数改善不能替代非劣证据；未为完整性追加到10轮。[全部回归指标](../outputs/2026-12-07/final-acceptance-b8cd9ba/low-reuse-summary.json)

Retraction初始fraction0.60、input4352/c16四个状态均触发物理显存保护，保留为压力点选择失败，不冒充KV-pool耗尽。随后使用fraction0.20、page256、输入768、固定输出2、16请求/c16，实际46个可用页，隔离固定KV配额压力。

| 路径 | Retraction关闭 | Retraction开启 |
|---|---|---|
| Eager+cache | 12/16，4请求收到KVPoolExhaustedError | 16/16，4次真实撤回，32输出token |
| Compile+Graph+cache | 12/16，同样4个页池错误 | 16/16，4次真实撤回，32输出token |

日志survivors依次14/13/12/11，replay_tokens=769。小KV配额让逻辑池耗尽而物理显存留足工作区；这是故障恢复证明，不是12GB容量极限或吞吐收益。真实计数未多出token；逐token不重复的控制流由既有测试支持，不声称真实输出全面等价。[压力完整证据](../outputs/2026-12-07/final-acceptance-b8cd9ba/pressure-summary.json)

## 4. BND-01：超长输入边界缺陷（FAIL）

- 输入100000字符，经同一chat tokenizer为**50012token**，max_tokens=1。
- 主KV池221可用页/56576token，prompt需196页，所以仅按KV页数的门控放行。
- 模型配置上下文40960，Graph只预留160个256-token逻辑页。API未在前面拒绝这个不支持的上下文。
- 实测没有预期4xx，HTTP记录000；FB达到11526MiB，保护器终止服务。**这是外部保护终止，未宣称引擎自行CUDA OOM或已实际观察到Graph decode越界异常。**
- 源码：miniengine/engine.py:271的validate_request_capacity只核对KV页数；cuda_graph.py:75固定max_blocks，149行后在decode才检查block_columns；server.py:178经该门控入队。
- 应在昂贵forward前按当前支持的上下文拒绝，或明确支持扩展路径。本轮只定位记录，没有修复。

[精确输入/限制/HTTP状态](../outputs/2026-12-07/final-acceptance-b8cd9ba/boundary-summary.json)，请求及服务日志位于stability/30min/F/。

## 5. 其他检查、未覆盖项与结论

- Page256/512，P/F各一轮16/16；P吞吐456.7/513.0，F665.7/654.1tok/s。仅短跑，不能证明512更优。原M2默认32与当前CLI默认256/只接受256倍数存在规格差异。
- Graph实际c3/7/15分别6/6、14/14、30/30；包含自然结束和batch缩小，是HTTP完成冒烟，不替代完整模型数值等价。
- 活动stream取消：客户端退出28，已收36537字节SSE；服务明确记录Cancelled 1 disconnected request(s)。取消后的资源恢复检查被后续超长探针阻断，属部分验证。
- sampling-conflict和正常followup因服务已被终止而未验证，不将连接失败解释成独立接口缺陷。
- 正常30分钟长稳未验证：前置边界探针中断服务，计时后3秒失败循环不算长稳。用户明确选择不另起30分钟、直接收尾。
- N/S真实服务性能、剩余c1、密集长短输入组合、C/G/R GSM8K，以及暂停/撤回特性均不补造通过状态。没有做path-compression/heap前后版本A/B，不归因其独立加速。

[其他探针](../outputs/2026-12-07/final-acceptance-b8cd9ba/targeted-checks-summary.json) · [长稳决定](../outputs/2026-12-07/final-acceptance-b8cd9ba/stability-decision.json) · [范围调整](../outputs/2026-12-07/final-acceptance-b8cd9ba/scope-update.json)

G是高性能无缓存参照，F是完整组合。普通标准负载二者接近，不能证明F稳定更快；高复用负载F/G达3.15x与2.56x。普通低复用尾延迟非劣仍不足，因此不修改默认配置，不发布或提交代码。

本模型每token全层KV=2(K/V)×28层×8heads×128维×2bytes=114688bytes（112KiB）；256token全层逻辑页28MiB。主池221可用页加scratch，共222×28=6216MiB；不包含权重、临时激活、graph工作区和设备其他占用，不能当峰值VRAM。Cache保留页仍属于这一个池，不是再分配一份KV。

测量覆盖HTTP全链路，未用独立profile分摊内部优化贡献。已有加速和质量证据成立；输入边界缺陷、低复用置信不足及未覆盖项阻止“全部达标”结论。

[原始结果索引](../outputs/2026-12-07/final-acceptance-b8cd9ba/evidence-index.json) · [最终状态](../outputs/2026-12-07/final-acceptance-b8cd9ba/final-status.json)



## 补充：独立取消与恢复验证

最终组合F独立服务上20次活动stream断连均收到SSE，客户端超时退出28；每次后续正常请求均HTTP200，响应结构有效。每轮静止时free_pages+cached_pages=usable_pages，evictable_pages=cached_pages，未见私有页或pin遗留。此项短prompt场景判定 PASS。本次不夹入超长输入；不替代30分钟长稳，也没有专门构造借用共享前缀后取消的场景。数据：`outputs/2026-12-07/final-acceptance-b8cd9ba/cancellation-isolated/F/summary.json`。Compile首批额外开销按用户决定暂不补测。


后续必要补测已完成，取消/恢复与Compile诊断、100请求低复用结果以 [必要补测报告](necessary-followup-2026-12-07.md) 为准。
