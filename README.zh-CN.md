# LLMs on Apple Neural Engine

[English](README.md) | 中文

**苹果神经引擎（ANE）跑大模型的实测记录：有多快、多省电，以及它会在哪些地方悄悄算错。**

完整的 Qwen3-4B 在 M5 Pro 上，GPU 始终比 ANE 快：生成文本的速度是 ANE 的 <!-- claim:g4a.decode-gpu-faster@g4a-051 -->2.0–3.9 倍<!-- /claim -->，读提示词是 <!-- claim:g4a.prefill-gpu-faster@g4a-052 -->2.9–15.9 倍<!-- /claim -->。ANE 只在读短提示词时明显省电，约为 GPU 的 <!-- claim:g6.two-run.short-prefill-energy-share@g6-018 -->68–81%<!-- /claim -->。

更需要留意的是结果对不对。ANE 会把矩阵乘里的每个乘积舍入到固定的刻度，提示词到 16K 时，attention 的误差可达 <!-- claim:rounding.error.max@rounding-007 -->17%<!-- /claim -->。目前只能绕开：把 V 放大 64 倍，误差最多约 <!-- claim:rounding.error.v64@rounding-002 -->1.0%<!-- /claim -->，几乎不影响速度。

<table>
<tr>
<td><b><!-- claim:g4a.decode-gpu-faster@g4a-053 -->2.0–3.9 倍<!-- /claim --></b><br><sub>跑完整的 Qwen3-4B，生成文本时 GPU 与 ANE 的速度之比</sub></td>
<td><b><!-- claim:g6.two-run.short-prefill-energy-share@g6-019 -->68–81%<!-- /claim --></b><br><sub>读 <!-- claim:g4a.short-contexts@g4a-054 -->500–2K<!-- /claim --> token 的提示词时，ANE 的能量占 GPU 的比例</sub></td>
<td><b><!-- claim:rounding.error.max@rounding-008 -->17%<!-- /claim --> → <!-- claim:rounding.error.v64@rounding-009 -->1.0%<!-- /claim --></b><br><sub>16K 时 attention 的误差，<a href="workarounds/#5-scale-the-values-before-attention">放大 V</a> 之前和之后</sub></td>
<td><b><!-- claim:layout.mlp.64.speeds@layout-006 -->1.59–2.07 倍<!-- /claim --></b><br><sub>MLP 换一种 token 排布后在 ANE 上的速度，与原来相比（M5 Pro，每次 64 个）；<a href="findings/ane-export-layout/">更多写法</a></sub></td>
</tr>
</table>

**从这里开始：** [各种情况会怎样](#各种情况会怎样) · [可行的办法](workarounds/) · [自己导出模型](#自己导出模型) · [全部发现](findings/) · [怎么复现](docs/REPRODUCING.md) · [文章](articles/zh/README.md)

![左：16K 时三种 attention 写法的误差，V 放大 64 倍之前和之后。右：提示词越长，被改变的下一个 token 越多，放大后几乎消失。](docs/figures/product-rounding.svg)

这是研究项目，不是有人维护支持的产品。绝大部分数据来自同一台 M5 Pro，另用一台 M1 Pro 核对了算术和写法。还没有别人复现过，也没有评测生成文本的质量。

## 各种情况会怎样

### 结果错了，却不报错

| 你的情况 | 我们测到的结果 |
|---|---|
| **长提示词下的 attention** | [ANE 会丢掉太小的乘积](findings/ane-product-rounding/)，用真实数据测，attention 的误差为 <!-- claim:rounding.error.base@rounding-005 -->4–17%<!-- /claim -->。可以绕开：把 V 放大 64 倍再写入缓存，误差最多约 <!-- claim:rounding.error.v64@rounding-006 -->1.0%<!-- /claim -->，速度几乎不变 |
| **用 Gemma 4 E4B 的移动端 QAT 模型** | [第一个 MLP 在 ANE 上就算错了](findings/quantized-speedup-conditions/#a-released-qat-checkpoint)，偏差 <!-- claim:g1w.e4b.1.native.l2@g1w-004 -->339%<!-- /claim -->，因为[有一步乘法用错了 scale](findings/coreai-qdq-multiply-scale/)，Core ML 和 Core AI 都一样。加一步截断能消除大部分误差，但不会更快 |
| **4-bit 权重，每个输出通道有多个 scale** | 在一个小测试图上，Core ML [放在 CPU 上跑](findings/coreml-grouped-scale-cpu/)，结果正确。Core AI [放在 ANE 上跑，4096 个值算错 1921 个](findings/coreai-flattened-scale/)。把权重拆开，在 Core AI 上能算对，但合成测试里耗时[约为原来的 4 倍](findings/split-decomposition-cost/) |

### 退回 GPU，或者崩溃

| 你的情况 | 我们测到的结果 |
|---|---|
| **用 coreai-models 的 4-bit iOS 预设** | [模型悄悄退回了 GPU，没有报错](findings/coreai-palettized-weights-gpu/)。结果是对的，但 <!-- claim:g6.n.1024@g6-015 -->1K<!-- /claim --> 提示词之后的生成速度只有 <!-- claim:g6.w4.decode.1024.rate@g6-016 -->2.87 token/s<!-- /claim -->；ANE 上的 FP16 是它的 <!-- claim:g6.w4.fp16-faster-decode@g6-017 -->5.1–8.1 倍<!-- /claim --> |
| **每次只解码 1 或 2 个 token** | [ANE 请求失败，程序直接退出](findings/ane-short-decode-query/)（`0xe00002c2`）。4 个和 8 个都能跑，生成速度也一样（<!-- claim:g6.q4-q8-speed@g6-014 -->1.001–1.008 倍<!-- /claim -->） |
| **在 M1 Pro 上用 row 写法的 attention** | 键有 16,640 个、每次 8 个 token 时，[ANE 请求失败，程序直接退出](findings/ane-export-layout/#on-an-m1-pro)（`0xe00002bc`）。M5 Pro 上正常 |

### 速度和能耗

| 你的情况 | 我们测到的结果 |
|---|---|
| **跑 FP16 完整模型** | [GPU 在每种提示词长度下都更快](findings/qwen3-4b-graph-capacity/)，ANE 只在短提示词时明显省电。给 ANE 的图要和提示词长度匹配：[只有 256、2K、32K 三种图时](findings/qwen3-4b-prefill-decode/)，长提示词会慢好几倍 |
| **自己导出模型到 ANE** | [先试几种等价写法](#自己导出模型)。每次处理 64 个 token 时，同一个 MLP 能到原来速度的 <!-- claim:layout.mlp.fp16.64.speed@layout-004 -->1.59 倍<!-- /claim -->（FP16）和 <!-- claim:layout.mlp.w4.64.speed@layout-005 -->2.07 倍<!-- /claim -->（4-bit）；每次 8 个时，长上下文的 attention 能到 <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03 倍<!-- /claim -->。[在 M1 Pro 上](findings/ane-export-layout/#on-an-m1-pro)提速幅度不同，最快的写法也不一样 |
| **在 Core ML 和 Core AI 之间选** | FP16 和 8-bit [速度差不多](findings/coreml-coreai-same-codes/)，Core ML 分别是 Core AI 的 <!-- claim:g7.ml-over-ai.fp16.speed@g7-103 -->0.979–0.998 倍<!-- /claim -->和 <!-- claim:g7.ml-over-ai.w8a8.speed@g7-104 -->0.962–0.967 倍<!-- /claim -->。4-bit 权重在 Core ML 里要[直接存成 INT4](findings/coreml-direct-int4/)，能到 Core AI 的 <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-101 -->0.952–0.985 倍<!-- /claim -->；存成查找表只有 <!-- claim:g7.ml-over-ai.four-bit.speed@g7-105 -->0.065–0.280 倍<!-- /claim --> |
| **想靠 8-bit 激活提速** | [要看每次调用做多少事](findings/quantized-speedup-conditions/)。在一个真实的 4-bit 层上，每次 64 个位置时几乎没变化（<!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-101 -->0.976–0.990 倍<!-- /claim -->），1024 个时才有用（<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-102 -->1.359–1.360 倍<!-- /claim -->） |
| **让一个 4-bit 层在后台运行** | 放在 ANE 上，速度[约为 GPU 的四分之一](findings/w4a16-service-tradeoffs/)。负载相同时，两边的风扇都不用加速；和放在 GPU 上相比，同时在 GPU 上跑的矩阵任务受的拖累更小。哪边更省电还不能下结论，因为那次功率记录没有通过检查 |

![Qwen3-4B 在六种提示词长度下读入提示词和生成文本的速度：GPU、按提示词长度选图的 ANE，以及早先只有三种图可选的 ANE。](docs/figures/g4a-speed.svg)

提示词越长，ANE 落后越多。<!-- claim:g4a.n.1024@g4a-022 -->1K<!-- /claim --> 时，ANE 读入提示词的速度是 <!-- claim:g4a.prefill.1024.ane-rate@g4a-023 -->887.7 token/s<!-- /claim -->，GPU 是 <!-- claim:g4a.prefill.1024.gpu-rate@g4a-024 -->3,177.1 token/s<!-- /claim -->。到 <!-- claim:g4a.n.16384@g4a-026 -->16K<!-- /claim --> 时，GPU 读入的速度是 ANE 的 <!-- claim:g4a.prefill.16384.gpu-faster@g4a-027 -->15.94 倍<!-- /claim -->，生成是 <!-- claim:g4a.decode.16384.gpu-faster@g4a-028 -->3.87 倍<!-- /claim -->。虚线是早先的一次测试，当时 ANE 只有三种大小的图可选。

这些数字反映的是这套软件在这台 Mac 上的表现，不是芯片的极限。能量来自 Apple 对 CPU、GPU 和 ANE 的软件计数，不是用功率计量的。[测量方法](findings/qwen3-4b-graph-capacity/METHOD.md)

### 内存和磁盘

| 你的情况 | 我们测到的结果 |
|---|---|
| **连续加载好几个 ANE 模型** | [磁盘可能被占满](findings/ane-compiler-service-disk/)。有一次测试中，Apple 的编译服务一直占着 <!-- claim:g4a.disk.held@g4a-050 -->178.4 GiB<!-- /claim --> 已删除的文件。[怎样收回空间](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) |
| **程序要连续几小时调用 ANE** | 用 Python 调用时，[每次多占一个输出缓冲区的内存](findings/iosurface-per-call-growth/)（1,966,080 字节），而且不会释放。换成 Swift 后，两个程序各调用 33,728 次都没有增长；更久没有测过 |

## 自己导出模型

![每次 ANE 调用的毫秒数。每次 64 个 token 时，把 token 放在宽度轴上的 MLP 更快，每次 8 个时没有差别。每次 8 个 token 时，另外两种 attention 写法都比现用的快；每次 64 个时，只有键达到 16,640 个才更快。](docs/figures/export-forms.svg)

测整个模型之前，先拿一个部件比较几种等价写法。这只要几分钟，而且没有哪种写法总是最快，要看每次处理多少 token、上下文多长。计时前先确认图真的在 ANE 上运行：不被 ANE 接受的图会换到别处跑，而且没有任何提示。[测试结果](findings/ane-export-layout/) · [在自己的 Mac 上试](findings/ane-export-layout/repro/README.md)，不需要模型

## 测试环境

| 机器 | 内存 | 系统 | Xcode | 工具 |
|---|---|---|---|---|
| **Apple M5 Pro** | 48 GiB | macOS 27.0；比较写法和舍入时为 27.2.1 | 27.0、26.6 | Core AI · MLX 0.32.2 · coremltools 9.0 · coreai-torch 0.4.1、0.4.2、0.4.4 |
| **Apple M1 Pro** | 16 GiB | macOS 27.3.1 | — | 同一批舍入、乘法和写法的测试图 |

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

- **2027-01-01：分块写法的 attention 不是误差最小的。** 那是用随机数据得到的结论，换成真实数据后，它的误差反而[最大](findings/ane-export-layout/#attention-which-axis-the-softmax-uses)。
- **2027-01-01：4-bit 权重的公式有两步顺序反了。** 原来有 <!-- claim:arithmetic.q8-summary@arithmetic-card -->13 / 7,163,904<!-- /claim --> 个输出对不上，改成最后才乘 scale 之后，[全部吻合](findings/execution-model/)。
- **2026-12-22：Qwen3-4B 的结果用的是旧版导出。** 它的 MLP 排布和 attention 写法，在不少情况下比[新写法](findings/ane-export-layout/)慢。目前只单独测了这两个部件，还没有重测完整模型。
- **2026-09-15：乘法用错 scale，不只是 Core AI 的问题。** 我们最初归咎于 Core AI，后来发现同一张图走 Core ML 也会算错，所以问题出在 [ANE 这条路径上](findings/coreai-qdq-multiply-scale/)。
- **2026-09-15：单独一层也能从 8-bit 激活中获益。** 我们曾根据一个很小的合成层断定不行，后来发现[更大的真实层可以](findings/quantized-speedup-conditions/)。

[全部更正和数据中的已知问题](docs/CORRECTIONS.md)（英文）

## 贡献与许可

[CONTRIBUTING.md](CONTRIBUTING.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) ·
[代码来源](docs/code-origins.json)。项目代码与生成的实验记录使用 MIT；依赖保留各自的许可，
不再分发任何模型权重、Apple 框架二进制或编译后的模型。这是一个独立项目，与 Apple 无关。
