# LLMs on Apple Neural Engine

[English](README.md) | 中文

**在 Mac 上，大模型该放在神经引擎（ANE）还是 GPU 上跑？**

要速度，选 GPU。在一台 M5 Pro 上跑完整的 Qwen3-4B（FP16），我们测了 <!-- claim:g4a.all-contexts@g4a-001 -->500–16K<!-- /claim --> token 的六档提示词，每一档都是 GPU 更快：生成阶段的速度是 ANE 的 <!-- claim:g4a.decode-gpu-faster@g4a-002 -->2.0–3.9 倍<!-- /claim -->，读入提示词是 <!-- claim:g4a.prefill-gpu-faster@g4a-003 -->2.9–15.9 倍<!-- /claim -->。

要省电，看用法。提示词为 <!-- claim:g4a.short-contexts@g4a-004 -->500–2K<!-- /claim --> token 时，ANE 每读入一个 token，只用 GPU <!-- claim:g6.two-run.short-prefill-energy-share@g6-018 -->68–81%<!-- /claim --> 的能量；生成阶段两边差不多，是 GPU 的 <!-- claim:g6.two-run.decode-energy-share@g6-019 -->86–118%<!-- /claim -->。

自己导出模型的话，先换几种等价写法试试。每次处理 64 个 token 时，只改 token 的排布，同一个 MLP 在 ANE 上的速度就能到原来的 <!-- claim:layout.mlp.64.speeds-rounded@layout-007 -->1.6–2.1 倍<!-- /claim -->。上面的完整模型还没用上这些写法。

<table>
<tr>
<td><b><!-- claim:g4a.decode.1024.ane-rate@g4a-011 -->14.56 token/s<!-- /claim --></b><br><sub><!-- claim:g4a.n.1024@g4a-012 -->1K<!-- /claim --> 提示词之后，ANE 的生成速度；GPU 是 <!-- claim:g4a.decode.1024.gpu-rate@g4a-013 -->30.09 token/s<!-- /claim --></sub></td>
<td><b><!-- claim:g4a.prefill.500.energy-x@g4a-014 -->0.69 倍<!-- /claim --></b><br><sub>ANE 读入 <!-- claim:g4a.n.500@g4a-015 -->500<!-- /claim --> token 提示词的能量，与 GPU 相比</sub></td>
<td><b><!-- claim:g4a.vs-g3.decode.2048.speed@g4a-016 -->4.40 倍<!-- /claim --></b><br><sub><!-- claim:g4a.n.2048@g4a-017 -->2K<!-- /claim --> 提示词之后，图的大小合适时 ANE 的速度，与原先的 <!-- claim:g4a.g3.decode.2048.ane-rate@g4a-018 -->3.11 token/s<!-- /claim --> 相比</sub></td>
<td><b><!-- claim:layout.mlp.64.speeds@layout-001 -->1.59–2.07 倍<!-- /claim --></b><br><sub>MLP 换一种 token 排布后在 ANE 上的速度，与原来相比（每次 64 个）；<a href="findings/ane-export-layout/">更多写法</a></sub></td>
</tr>
</table>

**从这里开始：** [完整结果](findings/qwen3-4b-graph-capacity/) · [各种情况会怎样](#各种情况会怎样) · [自己导出模型](#自己导出模型) · [可行的办法](workarounds/) · [全部发现](findings/) · [怎么复现](docs/REPRODUCING.md) · [文章](articles/zh/README.md)

![Qwen3-4B 在六种提示词长度下读入提示词和生成文本的速度：GPU、按提示词长度选图的 ANE，以及早先只有三种图可选的 ANE。](docs/figures/g4a-speed.svg)

提示词越长，ANE 落后越多。<!-- claim:g4a.n.1024@g4a-022 -->1K<!-- /claim --> 时，ANE 读入提示词的速度是 <!-- claim:g4a.prefill.1024.ane-rate@g4a-023 -->887.7 token/s<!-- /claim -->，GPU 是 <!-- claim:g4a.prefill.1024.gpu-rate@g4a-024 -->3,177.1 token/s<!-- /claim -->。到 <!-- claim:g4a.n.16384@g4a-026 -->16K<!-- /claim --> 时，GPU 读入的速度是 ANE 的 <!-- claim:g4a.prefill.16384.gpu-faster@g4a-027 -->15.94 倍<!-- /claim -->，生成是 <!-- claim:g4a.decode.16384.gpu-faster@g4a-028 -->3.87 倍<!-- /claim -->。虚线是早先的一次测试，当时 ANE 只有三种大小的图可选。

这些数字反映的是这套软件在这台 Mac 上的表现，不是芯片的极限。能量来自 Apple 对 CPU、GPU 和 ANE 的软件计数，不是用功率计量的。[测量方法](findings/qwen3-4b-graph-capacity/METHOD.md)

## 各种情况会怎样

| 你的情况 | 我们测到的结果 |
|---|---|
| **跑 FP16 完整模型** | [GPU 在每种提示词长度下都更快](findings/qwen3-4b-graph-capacity/)，ANE 只在短提示词时明显省电。给 ANE 的图要和提示词长度匹配：[只有 256、2K、32K 三种图时](findings/qwen3-4b-prefill-decode/)，长提示词会慢好几倍 |
| **自己导出模型到 ANE** | [先试几种等价写法](#自己导出模型)。每次处理 64 个 token 时，同一个 MLP 能到原来速度的 <!-- claim:layout.mlp.fp16.64.speed@layout-004 -->1.59 倍<!-- /claim -->（FP16）和 <!-- claim:layout.mlp.w4.64.speed@layout-005 -->2.07 倍<!-- /claim -->（4-bit）；每次 8 个时，长上下文的 attention 能到 <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03 倍<!-- /claim --> |
| **用 coreai-models 的 4-bit iOS 预设** | [模型悄悄退回了 GPU，没有报错](findings/coreai-palettized-weights-gpu/)。结果是对的，但 <!-- claim:g6.n.1024@g6-015 -->1K<!-- /claim --> 提示词之后的生成速度只有 <!-- claim:g6.w4.decode.1024.rate@g6-016 -->2.87 token/s<!-- /claim -->；ANE 上的 FP16 是它的 <!-- claim:g6.w4.fp16-faster-decode@g6-017 -->5.1–8.1 倍<!-- /claim --> |
| **4-bit 权重，每个输出通道有多个 scale** | 在一个小测试图上，Core ML [放在 CPU 上跑](findings/coreml-grouped-scale-cpu/)，结果正确。Core AI [放在 ANE 上跑，4096 个值算错 1921 个](findings/coreai-flattened-scale/)。把权重拆开，在 Core AI 上能算对，但合成测试里耗时[约为原来的 4 倍](findings/split-decomposition-cost/) |
| **在 Core ML 和 Core AI 之间选** | FP16 和 8-bit [速度差不多](findings/coreml-coreai-same-codes/)，Core ML 分别是 Core AI 的 <!-- claim:g7.ml-over-ai.fp16.speed@g7-103 -->0.979–0.998 倍<!-- /claim -->和 <!-- claim:g7.ml-over-ai.w8a8.speed@g7-104 -->0.962–0.967 倍<!-- /claim -->。4-bit 权重在 Core ML 里要[直接存成 INT4](findings/coreml-direct-int4/)，能到 Core AI 的 <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-101 -->0.952–0.985 倍<!-- /claim -->；存成查找表只有 <!-- claim:g7.ml-over-ai.four-bit.speed@g7-105 -->0.065–0.280 倍<!-- /claim --> |
| **想靠 8-bit 激活提速** | [要看每次调用做多少事](findings/quantized-speedup-conditions/)。在一个真实的 4-bit 层上，每次 64 个位置时几乎没变化（<!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-101 -->0.976–0.990 倍<!-- /claim -->），1024 个时才有用（<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-102 -->1.359–1.360 倍<!-- /claim -->） |
| **用 Gemma 4 E4B 的移动端 QAT 模型** | [第一个 MLP 在 ANE 上就算错了](findings/quantized-speedup-conditions/#a-released-qat-checkpoint)，偏差 <!-- claim:g1w.e4b.1.native.l2@g1w-004 -->339%<!-- /claim -->，因为[有一步乘法用错了 scale](findings/coreai-qdq-multiply-scale/)，Core ML 和 Core AI 都一样。加一步截断能消除大部分误差，但不会更快 |
| **每次只解码 1 或 2 个 token** | [ANE 请求失败，程序直接退出](findings/ane-short-decode-query/)（`0xe00002c2`）。4 个和 8 个都能跑，生成速度也一样（<!-- claim:g6.q4-q8-speed@g6-014 -->1.001–1.008 倍<!-- /claim -->） |
| **连续加载好几个 ANE 模型** | [磁盘可能被占满](findings/ane-compiler-service-disk/)。有一次测试中，Apple 的编译服务一直占着 <!-- claim:g4a.disk.held@g4a-050 -->178.4 GiB<!-- /claim --> 已删除的文件。[怎样收回空间](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) |
| **程序要连续几小时调用 ANE** | 用 Python 调用时，[每次多占一个输出缓冲区的内存](findings/iosurface-per-call-growth/)（1,966,080 字节），而且不会释放。换成 Swift 后，两个程序各调用 33,728 次都没有增长；更久没有测过 |
| **让一个 4-bit 层在后台运行** | 放在 ANE 上，速度[约为 GPU 的四分之一](findings/w4a16-service-tradeoffs/)。负载相同时，两边的风扇都不用加速；和放在 GPU 上相比，同时在 GPU 上跑的矩阵任务受的拖累更小。哪边更省电还不能下结论，因为那次功率记录没有通过检查 |

## 自己导出模型

![每次 ANE 调用的毫秒数。每次 64 个 token 时，把 token 放在宽度轴上的 MLP 更快，每次 8 个时没有差别。每次 8 个 token 时，另外两种 attention 写法都比现用的快；每次 64 个时，只有键达到 16,640 个才更快。](docs/figures/export-forms.svg)

测整个模型之前，先拿一个部件比较几种等价写法。这只要几分钟，而且没有哪种写法总是最快，要看每次处理多少 token、上下文多长。计时前先确认图真的在 ANE 上运行：不被 ANE 接受的图会换到别处跑，而且没有任何提示。[测试结果](findings/ane-export-layout/) · [在自己的 Mac 上试](findings/ane-export-layout/repro/README.md)，不需要模型

## 按问题找

- 🟡 **在考虑要不要离开 GPU：** 先看[各种情况会怎样](#各种情况会怎样)，再看[完整模型的结果](findings/qwen3-4b-graph-capacity/)。
- 🟢 **正在把 transformer 导出到 ANE：** 先看[哪些写法更快](findings/ane-export-layout/)，再看[其他可行的办法](workarounds/)。
- 🔴 **量化模型跑到了 CPU 上，或者输出乱码：** 先看[能怎么办](workarounds/)，原因在 [Core ML](findings/coreml-grouped-scale-cpu/) 和 [Core AI](findings/coreai-flattened-scale/) 两页。
- 🟠 **内存一直涨，或者磁盘满了但 `du` 查不出来：** 见 [Python 调用时的内存增长](findings/iosurface-per-call-growth/)和[编译服务占用磁盘](findings/ane-compiler-service-disk/)。
- 🔬 **分不清是舍入误差还是 bug：** 见 [ANE 的算术模型](findings/execution-model/)（<!-- claim:arithmetic.q8-summary@arithmetic-card -->13 / 7,163,904<!-- /claim --> 个输出对不上）、[它解释不了的那一例](findings/fp16-dot-residual/)，以及 [attention 里丢失的精度](findings/attention-product-precision/)。
- 🧪 **想验证或者推翻这些结论：** 见[怎么复现](docs/REPRODUCING.md)。

这是研究项目，不是有人维护支持的产品。所有数据都来自同一台 Mac，还没有别人复现过，也没有评测生成文本的质量。

## 测试环境

| 机器 | 内存 | 系统 | Xcode | 工具 |
|---|---|---|---|---|
| **Apple M5 Pro** | 48 GiB | macOS 27.0；比较写法时为 27.2.1 | 27.0、26.6 | Core AI · MLX 0.32.2 · coremltools 9.0 · coreai-torch 0.4.1、0.4.2、0.4.4 |

每项实验用的具体版本见 [SCOPE.md](docs/SCOPE.md)。

## 快速开始

```sh
uv sync --locked --extra apple
.venv/bin/ane-scope doctor
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

需要 Python 3.12 和 Apple SDK，不会下载模型。它会在你的 Mac 上检查几个小图，其中有些会算错，有些会跑到 CPU 上，这正是要展示的问题。[其他测试和命令](docs/REPRODUCING.md#run)

没有 Apple 设备，也可以用仓库里的数据核对已发布的数字：

```sh
python scripts/summarize.py
python -m unittest discover -s tests -v
```

只需要 NumPy。[每项实验都有单独的命令](docs/REPRODUCING.md#checks-that-need-no-device)

## 仓库里有什么

| 路径 | 内容 |
|---|---|
| `findings/` | 每个结论一个目录，写明适用范围；较大的实验另附测量方法和完整表格 |
| `workarounds/` | 可行的办法，以及各自的代价 |
| `results/` | 数字背后的数据（[索引](results/README.md)） |
| `docs/`、`articles/` | 通用的方法和限制、[还没解决的问题](docs/RESEARCH.md)、[相关工作](docs/RELATED_WORK.md)；中英文长文 |

## 更正

- **2026-12-22：Qwen3-4B 的结果用的是旧版导出。** 它的 MLP 排布和 attention 写法，在不少情况下比[新写法](findings/ane-export-layout/)慢。目前只单独测了这两个部件，还没有重测完整模型。
- **2026-09-15：乘法用错 scale，不只是 Core AI 的问题。** 我们最初归咎于 Core AI，后来发现同一张图走 Core ML 也会算错，所以问题出在 [ANE 这条路径上](findings/coreai-qdq-multiply-scale/)。
- **2026-09-15：单独一层也能从 8-bit 激活中获益。** 我们曾根据一个很小的合成层断定不行，后来发现[更大的真实层可以](findings/quantized-speedup-conditions/)。

[全部更正和数据中的已知问题](docs/CORRECTIONS.md)（英文）

## 贡献与许可

[CONTRIBUTING.md](CONTRIBUTING.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) ·
[代码来源](docs/code-origins.json)。项目代码与生成的实验记录使用 MIT；依赖保留各自的许可，
不再分发任何模型权重、Apple 框架二进制或编译后的模型。这是一个独立项目，与 Apple 无关。
