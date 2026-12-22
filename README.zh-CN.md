# LLMs on Apple Neural Engine

[English](README.md) | 中文

**完整 LLM 在 Apple Neural Engine 上能跑多快，完成同样的工作需要多少能量？**

在一台 M5 Pro 上，Qwen3-4B FP16 通过 Core AI 分别运行于 ANE 和 GPU，ANE 为每档输入使用容量匹配的固定图。<!-- claim:g4a.all-contexts@g4a-001 -->500–16K<!-- /claim --> 的每档输入都是 GPU 更快：decode 快 <!-- claim:g4a.decode-gpu-faster@g4a-002 -->2.0–3.9×<!-- /claim -->，prefill 快 <!-- claim:g4a.prefill-gpu-faster@g4a-003 -->2.9–15.9×<!-- /claim -->。

能量不跟着速度走。<!-- claim:g4a.short-contexts@g4a-004 -->500–2K<!-- /claim --> prefill 时，两次运行中 ANE 每输入 token 的组件能量为 GPU 的 <!-- claim:g6.two-run.short-prefill-energy-x@g6-001 -->0.68–0.81×<!-- /claim -->；decode 为 <!-- claim:g6.two-run.decode-energy-x@g6-002 -->0.86–1.18×<!-- /claim -->。

导出的写法会改变速度。同一个 MLP 换一种 token 排布，在 ANE 上的速度是原来的 <!-- claim:layout.mlp.64.speeds@layout-001 -->1.59–2.07×<!-- /claim -->；attention 在 16K 上下文、每次处理 8 个 token 时换写法，最快达到 <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03×<!-- /claim -->。本页的完整模型数字早于这项对照，用的是旧的 MLP 排布和 attention 写法，尚未重测。

<table>
<tr>
<td><b><!-- claim:g4a.decode.1024.ane-rate@g4a-011 -->14.56 token/s<!-- /claim --></b><br><sub>从 <!-- claim:g4a.n.1024@g4a-012 -->1K<!-- /claim --> KV 开始的 ANE decode；GPU 为 <!-- claim:g4a.decode.1024.gpu-rate@g4a-013 -->30.09 token/s<!-- /claim --></sub></td>
<td><b><!-- claim:g4a.prefill.500.energy-x@g4a-014 -->0.69×<!-- /claim --></b><br><sub><!-- claim:g4a.n.500@g4a-015 -->500<!-- /claim --> 输入时 prefill 的 ANE / GPU 每输入 token 能量</sub></td>
<td><b><!-- claim:g4a.vs-g3.decode.2048.speed@g4a-016 -->4.40×<!-- /claim --></b><br><sub>从 <!-- claim:g4a.n.2048@g4a-017 -->2K<!-- /claim --> 开始的 ANE decode，匹配容量图对比 32K 图的 <!-- claim:g4a.g3.decode.2048.ane-rate@g4a-018 -->3.11 token/s<!-- /claim --></sub></td>
<td><b><!-- claim:layout.mlp.64.speeds@layout-003 -->1.59–2.07×<!-- /claim --></b><br><sub>同一个 MLP 把 token 放在宽度轴上的 ANE 速度，每次 64 个；<a href="findings/ane-export-layout/">导出写法</a></sub></td>
</tr>
</table>

**从这里开始：** [完整模型结果](findings/qwen3-4b-graph-capacity/) · [我该用它吗？](#简短的答案) · [什么能用](workarounds/) · [自己导出模型](#如果你要自己导出模型) · [全部发现](findings/) · [复现方法](docs/REPRODUCING.md) · [研究文章](articles/zh/README.md)

![Qwen3-4B 六档输入下的 prefill 与 decode 速度：GPU、按输入匹配容量图的 ANE，以及此前 256 / 2K / 32K 三档图上的 ANE。](docs/figures/g4a-speed.svg)

<!-- claim:g4a.n.1024@g4a-022 -->1K<!-- /claim --> 输入时，<strong>ANE prefill 为 <!-- claim:g4a.prefill.1024.ane-rate@g4a-023 -->887.7 token/s<!-- /claim --></strong>，<strong>GPU 为 <!-- claim:g4a.prefill.1024.gpu-rate@g4a-024 -->3,177.1 token/s<!-- /claim --></strong>，GPU 快 <!-- claim:g4a.prefill.1024.gpu-faster@g4a-025 -->3.58×<!-- /claim -->。输入越长 ANE 降得越多，到 <!-- claim:g4a.n.16384@g4a-026 -->16K<!-- /claim --> 时 GPU 的 prefill 快 <!-- claim:g4a.prefill.16384.gpu-faster@g4a-027 -->15.94×<!-- /claim -->，decode 快 <!-- claim:g4a.decode.16384.gpu-faster@g4a-028 -->3.87×<!-- /claim -->。虚线是此前在 256 / 2K / 32K 三档图中选择的那次运行。速度包含宿主和框架的工作，比较的是当前实现，不是硬件上限；能量是 CPU、GPU、ANE 软件计数器之和，不是整机功耗。[测试条件、能量与模型工作量](findings/qwen3-4b-graph-capacity/)。

## 在什么机器上测的

| 机器 | 内存 | 系统 | Xcode | 工具链 |
|---|---|---|---|---|
| **Apple M5 Pro** | 48 GiB | macOS 27.0；导出写法为 27.2.1 | 27.0、26.6 | Core AI · MLX 0.32.2 · coremltools 9.0 · coreai-torch 0.4.1、0.4.2、0.4.4 |

每轮实验的版本随各自结果保存，按轮次的汇总见 [SCOPE.md](docs/SCOPE.md)。

## 简短的答案

| 如果你的模型是…… | 在当前工具链上 |
|---|---|
| **完整 Qwen3-4B FP16** | [GPU 在每档已测输入都更快](findings/qwen3-4b-graph-capacity/)，ANE 用上按输入匹配的图也一样。短 prefill 的 ANE 组件能耗较低；decode 每 token 能量接近。在[直接跳到 32K 的三档图](findings/qwen3-4b-prefill-decode/)上，长输入在 ANE 上慢得多，也更耗能 |
| **自己把 transformer 导出到 ANE** | [先比较等价写法，再测整个模型](findings/ane-export-layout/)。同一个 MLP 每次处理 64 个 token 时，把 token 放在宽度轴上，速度为原来的 <!-- claim:layout.mlp.fp16.64.speed@layout-004 -->1.59×<!-- /claim -->（FP16）和 <!-- claim:layout.mlp.w4.64.speed@layout-005 -->2.07×<!-- /claim -->（4-bit）；attention 每次处理 8 个 token 时，分块写法最快达到 <!-- claim:layout.attention.8.16640.blocked-speed@layout-006 -->2.03×<!-- /claim --> |
| **本次新增 1 或 2 个位置 decode 函数的 Qwen3 静态图** | [ANE 请求失败](findings/ane-short-decode-query/)，返回 `0xe00002c2` 后宿主退出；4 和 8 个位置的对照可以运行。Qwen3-4B 用 4 个位置代替 8 个，decode 速度为原来的 <!-- claim:g6.q4-q8-speed@g6-014 -->1.001–1.008×<!-- /claim --> |
| **连续多次加载 ANE 模型** | [ANE 编译服务可能一直开着每个已删除的编译输入](findings/ane-compiler-service-disk/)：一次运行中被占住 <!-- claim:g4a.disk.held@g4a-050 -->178.4 GiB<!-- /claim -->，直到服务退出才释放。[回收方法](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) |
| **使用 iOS 4-bit palettization 预设的 Qwen3-4B**，经 Core AI、首选 ANE | [ANE 编译失败，模型改在 GPU 上运行](findings/coreai-palettized-weights-gpu/)，宿主收不到错误，检查的首输出通过导出码对应的 CPU 参考：<!-- claim:g6.n.1024@g6-015 -->1K<!-- /claim --> decode 为 <!-- claim:g6.w4.decode.1024.rate@g6-016 -->2.87 token/s<!-- /claim -->，ANE 上的 FP16 快 <!-- claim:g6.w4.fp16-faster-decode@g6-017 -->5.1–8.1×<!-- /claim --> |
| **测过的 Core ML direct signed-INT4 K64 图**，每行两个 K32 scale | 数值正确、选择 CPU。相关历史图报告 `ANE only support per-cout/per-tensor quantization`，不是所有 Q4 格式或表示的测试 |
| **K32 拆分**为按输出通道的 scale | Core AI 小型兼容探针通过；独立合成消融[慢约 4 倍](findings/split-decomposition-cost/)，不是通用代价 |
| **分组 4-bit 走 Core AI 原生 LUT 路径** | 接受、确有 ANE 活动，[并且算错](findings/coreai-flattened-scale/)——4096 个值里错 1921 个，且可预测 |
| **原生 ANE 宿主上的 W4A16 服务** | [约为 GPU 速度的四分之一](findings/w4a16-service-tradeoffs/)。相同负载下两侧风扇都在怠速；前台矩阵负载与 ANE 同跑时尾延迟代价更小。能耗未判定 |
| **常驻执行** | 历史 Python gate 每调用保留 1,966,080 字节；两个原生 W4A16 服务宿主各做了 33,728 次 stage 调用，进程内存占用在结束时比开始时低 60–62 MiB；[无限期常驻未测](findings/iosurface-per-call-growth/) |
| **W4A16 对比 A8W4** | 取决于每次调用的位置数。一个真实 E4B gate 走 Core AI 时，A8W4 在 64 个位置下为 W4A16 速度的 <!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-101 -->0.976–0.990×<!-- /claim -->，[在 1024 个位置下为 <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-102 -->1.359–1.360×<!-- /claim -->](findings/quantized-speedup-conditions/#positions-per-call-on-a-real-projection)。历史 4K 配对循环调用 64 个位置的资产，[为 1.013×](findings/ane-vs-gpu-prefill/) |
| **测过的 W8A8 合成控制** | 可加速——Core AI 受控 128 层链相对自身 FP16 基线为 **1.86–1.87×**。[收益取决于每次调用的工作量，也取决于权重](findings/quantized-speedup-conditions/)：A8W4 单层时速度为 W4A16 的 <!-- claim:g1w.depth.both-1.speed@g1w-001 -->0.86×<!-- /claim -->，128 层时 <!-- claim:g1w.depth.both-128.speed@g1w-002 -->1.33×<!-- /claim -->；精确零权重让 FP16 本身快 <!-- claim:g1w.density.old.speed@g1w-003 -->1.88×<!-- /claim --> |
| **Gemma 4 E4B mobile QAT A8W4**，首层 MLP | [算错，而且不更快](findings/quantized-speedup-conditions/#a-released-qat-checkpoint)。ANE 上的 QDQ 乘法[用了另一个 QDQ 的 scale](findings/coreai-qdq-multiply-scale/)，走 Core ML 和走 Core AI 都一样：单个 MLP 偏差 <!-- claim:g1w.e4b.1.native.l2@g1w-004 -->339%<!-- /claim -->。加乘积裁剪后，重复八个 MLP 仍偏差 <!-- claim:g1w.e4b.8.clip-product.l2@g1w-005 -->21.6%<!-- /claim -->，速度为 W4A16 的 <!-- claim:g1w.e4b.clip-product.speed@g1w-006 -->0.976×<!-- /claim --> |
| **用 Core ML 代替 Core AI**，同一份 E4B 码在 ANE 上 | [FP16 与 gate 的 W8A8 速度接近](findings/coreml-coreai-same-codes/)（分别为 Core AI 的 <!-- claim:g7.ml-over-ai.fp16.speed@g7-103 -->0.979–0.998×<!-- /claim --> 和 <!-- claim:g7.ml-over-ai.w8a8.speed@g7-104 -->0.962–0.967×<!-- /claim -->）。Core ML 的 4-bit 查表图只有 Core AI 速度的 <!-- claim:g7.ml-over-ai.four-bit.speed@g7-105 -->0.065–0.280×<!-- /claim -->，比 Core ML 自己的 FP16 还慢。[改存为直接 INT4](findings/coreml-direct-int4/) 后，同一份码的速度为 Core AI 4-bit 的 <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-101 -->0.952–0.985×<!-- /claim --> |

## 如果你要自己导出模型

![每次 ANE 调用的毫秒数。每次 64 个 token 时，token 放在宽度轴上的 MLP 更快，每次 8 个时相同。每次 8 个 token 时，按行和分块的 attention 比通道轴写法快；每次 64 个时，只有 16,640 个键时才更快。](docs/figures/export-forms.svg)

先比较一个部件的几种等价写法，再测整个模型。这只要几分钟，而最快的写法取决于每次处理多少 token 和上下文多长。先确认每个图真的发出了 ANE 请求：被拒绝的图会在别处运行，而且不报错。[对照结果](findings/ane-export-layout/) · [在自己的 Mac 上运行](findings/ane-export-layout/repro/README.md)，不用下载模型。

## 这个仓库适合谁

- 🟡 **想把推理从 GPU 挪走，正在判断值不值。**
  → [简短的答案](#简短的答案)，然后是[完整模型对照](findings/qwen3-4b-graph-capacity/)。
- 🟢 **正在自己把 transformer 导出到 ANE。**
  → [哪些写法更快](findings/ane-export-layout/)，然后是[其他可用的办法](workarounds/)。
- 🔴 **分组量化模型能编译却跑在 CPU 上，或者输出是乱的。**
  → 先看[能怎么办](workarounds/)，再看
  [Core ML 的约束](findings/coreml-grouped-scale-cpu/)与
  [Core AI 的 scale bug](findings/coreai-flattened-scale/)。
- 🟠 **长时间运行的 ANE 进程一直在涨。**
  → 历史 Python 绑定每次调用保留 [1.875 MiB](findings/iosurface-per-call-growth/)，页面里有无效的缓解尝试和外部报告；
  两个原生 Swift 宿主各做了 33,728 次 stage 调用，没有出现这种增长。
- 🟠 **跑 ANE 模型时磁盘被占满，`du` 却找不到文件。**
  → [开着已删除输入的编译服务](findings/ane-compiler-service-disk/)与[回收方法](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service)。
- 🔬 **在调量化数值，分不清是舍入差异还是 bug。**
  → [执行模型](findings/execution-model/)（未匹配 <!-- claim:arithmetic.q8-summary@arithmetic-card -->13 / 7,163,904<!-- /claim --> 个输出）、[那个残差](findings/fp16-dot-residual/)与[注意力小乘积的精度](findings/attention-product-precision/)。
- 🧪 **想复现或推翻这些结论。** → [REPRODUCING.md](docs/REPRODUCING.md)。
  已注册陈述可从随仓库记录离线核对；历史完整数组重放仍需原资产。

**状态。** 研究产物，不是受支持的产品：只有一台机器，尚无外部复现，也没有评测生成文本的质量。

## 快速开始

```sh
uv sync --locked --extra apple
.venv/bin/ane-scope doctor
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

这会在你的 Mac 上运行合成的工具链探针，需要 Python 3.12 和 Apple SDK。跑完的套件里可以有数值失败和落到 CPU 的用例，那些就是发现本身，不是执行错误。[其他套件、环境要求与命令对应表](docs/REPRODUCING.md#run)。

## 无需设备的核对

```sh
python scripts/summarize.py                # 重算已发布的表格和带标记的数字
python -m unittest discover -s tests -v    # 舍入、饱和、被篡改的证据
```

只需标准库加 NumPy，可在任意平台运行。[每个实验各有一条命令](docs/REPRODUCING.md#checks-that-need-no-device)，CI 会全部执行。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `findings/` | 每个结论一个目录：结论、边界，导入的实验另有方法和完整表格 |
| `workarounds/` | 真正能用的办法，含代价与边界 |
| `results/` | 数字背后的记录；[索引](results/README.md) |
| `docs/`、`articles/` | 共用的边界与方法、未解决的问题、相关工作；中英文长文 |

## 更正记录

- **（2026-12-22）Qwen3-4B 的 ANE 速度来自旧版导出。** 它的 MLP 把每次调用的 token 放在 batch 轴上，attention 写法在长上下文下也比另外两种慢。[导出写法的对照](findings/ane-export-layout/)测了这两个部件，完整模型的页面写明了哪些数字受影响。完整模型尚未重测。
- **（2026-09-15）QDQ 乘法缺陷曾被归到 Core AI。** 该 finding 原标题为"A Core AI QDQ multiply
  dequantizes with another QDQ's scale"。用 coremltools 构造同一张图，Core ML 在 ANE 上返回同样的错误值，
  在 CPU 上返回正确值，所以[该 finding](findings/coreai-qdq-multiply-scale/) 现在指向 ANE 这条路径。
- **（2026-09-15）曾写单个 gate 不是寻找 A8 收益的地方。** 量化加速条件 finding 依据 512 通道合成链这样写，
  标题也写的是层数。真实 E4B gate 在 1024 个位置下有收益，[该 finding](findings/quantized-speedup-conditions/)
  现在写的是每次调用的工作量。

更早的更正、未完成的运行和证据中的已知缺陷见 [CORRECTIONS.md](docs/CORRECTIONS.md)（英文）。

## 什么会改变这个答案

用更快的写法重测完整模型、换一颗 Apple 芯片，以及评测生成文本的质量。[未解决的问题与判定条件](docs/RESEARCH.md) · [相关工作](docs/RELATED_WORK.md)

## 贡献与许可

[CONTRIBUTING.md](CONTRIBUTING.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) ·
[代码来源](docs/code-origins.json)。项目代码与生成的实验记录使用 MIT；依赖保留各自的许可，
不再分发任何模型权重、Apple 框架二进制或编译后的模型。这是一个独立项目，与 Apple 无关。
