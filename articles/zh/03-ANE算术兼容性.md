# ANE 的输出对不上时：是舍入、用错 scale，还是模型变差了？

[English](../03-arithmetic-compatibility.md) | 中文

2026-09-10 · [系列索引](README.md)

**说输出“错了”之前，先说清楚是和什么比。** 我们在 ANE 上遇到过两种完全不同的偏差：一种换成正确的舍入规则就消失了；另一种是真的算错，输入根本不需要舍入也会出现。如果都叫“8-bit 精度损失”，就看不出该修什么。

本文用我们的卷积链、量化乘法和分组权重测试，说明怎样得到一份可以拿来核对的正确答案。主要测试在 M5 Pro 上进行，环境为 macOS 27.0 build 26A428、Xcode 27.0、coreai-torch 0.4.1 / coreai-core 1.0.0b2 和 coremltools 9.0。来自更早测试的结果，文中会注明。

## 1. 误差总是相对某个答案而言的

我们用相对 L2 表示误差：

```text
relative_L2(actual, reference) = ||actual − reference||₂ / ||reference||₂
```

它说明两份输出相差多远，不是有多少个值算错，也不是有多少个 token 出错。正确答案为零时，这个公式不能用，所以全零输入时直接要求输出也是零。

你想知道的可能是三件不同的事。设备有没有把量化后的图算对？要和这张图的正确算法比。量化让数值变了多少？要和 FP16 比。模型还好不好用？要测 KL、NLL 或具体任务。前两种有助于解释第三种，但不能代替它。

正确答案还必须写明在哪里舍入。可以用 FP32 加完再舍入一次，可以每一部分都先舍入到 FP16，也可以中间再舍入到 8 位。公式相同，结果却不同。[我们的参考代码](../../src/ane_scope/references/prepare.py)把每一步都写了出来。[实验方法](../../docs/METHODS.md)

![设备有没有算对、量化改变了多少、模型还好不好用，这三个问题要分别和不同的对象比。](../../docs/figures/arithmetic-levels.svg)

图 1：三个不同的问题。换一份参考答案，改变的是比较，不是设备已经给出的输出。

## 2. 遇到正中间怎么舍入，会影响长链的最后结果

以 zero point 为 0、scale 为 0.125 的 8-bit 量化为例：先用 `x` 除以 scale，再舍入到整数，最后限制在 INT8 范围内。如果结果恰好落在两个整数正中间，常见的规则有两种：

| 输入 x | x / scale | 取偶数：RNE | 远离零：RZA |
|---:|---:|---:|---:|
| 0.0625 | 0.5 | 0 | 1 |
| −0.0625 | −0.5 | 0 | −1 |
| 0.1875 | 1.5 | 2 | 2 |

RZA 是舍入到最近的整数，正好在中间时取离零更远的那个，并不是向零截断。两种规则的 scale 和位数都一样，只在正中间时不同。但结果还要进入下一层卷积，再舍入一次，所以在长链里差异会扩散。

在早期的一次测试里，<!-- claim:g1w.qdq.ties-even-mismatches@g1w-001 -->128<!-- /claim --> 层 W8A8 的输出与 RNE 参考答案相差 **0.232654**，所以没有计时。之后我们拿同一份输出去比另一份参考答案，它只改了正中间的舍入规则。和 RZA 相比，差异只有约 **0.000091523**。

**输出并没有变好，只是我们找到了更准确的描述。** 看过输出再挑参考答案，说服力不够，所以那次测试仍然算失败。之后我们先定好新的输入（seed 20260912）、两份参考答案和同样的误差上限，再去跑新的测试。[早期测试的记录](../../results/historical/arithmetic-reference-evidence.json)

新测试的结果和 RZA 一致，[主要的速度测试](../../results/fresh/throughput.json)也是：

| 同一份 <!-- claim:g1w.qdq.ties-even-mismatches@g1w-002 -->128<!-- /claim --> 层 W8A8 输出 | 相对 L2 |
|---|---:|
| 与事先选定的 RZA 相比 | 0.000109 |
| 与 RNE 相比，仅作对照 | 0.211 |

Core ML 和 Core AI 都是这个结果，Core AI 的 A8W4 也一样。在 [`throughput.json`](../../results/fresh/throughput.json) 里，`numerical.comparisons` 和 `RNE-not-gate.comparisons` 记录的输出哈希相同，说明两行比的是同一份输出。RNE 不决定是否通过。

这只说明哪条规则适合这条链，不代表 ANE 处处都这样舍入。这条链的参考答案在转成 FP16 时仍然用 RNE，拆分卷积的参考答案在那里也用 RZA。而且还剩 0.000109 的差异没有解释。[各份参考答案在哪里舍入](../../docs/METHODS.md)

后来又对单独一步测了所有可能的输入：在 scale 为 1 时，把全部 <!-- claim:g1w.qdq.finite-values@g1w-003 -->63,488<!-- /claim --> 个有限 FP16 值交给 ANE 上的一个 Core AI QDQ，结果全部符合 RZA。如果用 RNE，其中 <!-- claim:g1w.qdq.ties-even-mismatches@g1w-004 -->128<!-- /claim --> 个会不同，也就是 ±0.5、±2.5 这样正好在中间的值。[统计记录](../../results/historical/g1w-e4b-mobile-qat/evidence.json)

![同一份 Core AI W8A8 输出，与 RZA 参考答案相差约 0.000109，与 RNE 相差约 0.211。](../../docs/figures/rounding-reference.svg)

图 2：横轴是对数刻度。两个点都来自第一个进程的同一份输出，比较的是两份参考答案，中间没有修复什么，也没有变快。[图中数据](../../docs/figures/manifest.json)

## 3. 量化图算对了，也可能和 FP16 相差很远

在前面那次新测试里，W8A8 的输出与 FP16 相差约 **0.68**（以 FP16 为基准），与自己的 RZA 参考答案却非常接近。两者并不矛盾：ANE 把量化后的图算对了，只是量化后的图本来就是另一种计算。[来源与定义](../../results/historical/arithmetic-reference-evidence.json)

[35 T ops/s 的那条链](01-如何验证ANE的量化加速.md)也是如此：它说明 ANE 能把一张量化图算对，而且更快。这条 <!-- claim:g1w.qdq.ties-even-mismatches@g1w-005 -->128<!-- /claim --> 层的链没有语言任务，也没有 attention、KV cache 和词表，所以 0.68 不表示模型的能力下降了 68%。

所以我们用两套标准：一套判断有没有算对，一套判断模型还好不好用。换一份更准确的参考答案，不会改变已经测到的 KL、NLL 或 MLP 质量，但能告诉你下一步该查什么：是图的运行方式，还是量化的方法。

## 4. 不需要舍入也会算错的乘法

为了排除舍入的影响，我们做了一个更小的测试：`g = 2` 乘 `u = 8`，应该得 16。两个输入都先量化再反量化（QDQ），然后相乘。

scale 为 0.5 和 2 时，两个输入都正好变成 4，离 INT8 的边界很远，也不在正中间，反量化后必须恢复成 2 和 8。作为对照，再让两边的 scale 都是 2，得到的正好是 1 和 4。对这些数，RNE 和 RZA 没有区别。

每个版本都试了正常输入、全零、符号取反和重复输入。正常输入的结果是：

| Core AI 的图 | 两边的 scale | L2 误差 | 最大误差 | 四次调用都有 ANE 请求 |
|---|---|---:|---:|---|
| `equal` | 2、2 | 0 | 0 | 是 |
| `unequal` | 0.5、2 | 0.75 | 12 | 是 |
| `reverse_order` | 0.5、2 | 3.0 | 48 | 是 |
| `explicit_q` | 0.5、2 | 0 | 0 | 是 |

`reverse_order` 只是调换了两个输入的构造顺序，答案仍应是 16。`explicit_q` 把量化写成除法、舍入、截断和类型转换四步，反量化不变。它在这里是对的，说明换一种写法可以避开这个错误。其他输入和速度都没有测过。[代码](../../src/ane_scope/_coreai.py) · [四组结果](../../results/fresh/smoke.json)

所以会不会出错取决于图怎么写，用舍入解释不通。调换构造顺序，错误也会跟着变，说明编译时很可能把 scale 弄错了。但仅凭这些结果，还看不出具体是哪里。

后来的测试找到了规律。两个错误的输出是 4 和 64：每份输出里的值全都相等，所以用记录里的哈希就能确定。两个输入的整数码都是 4，反量化时却用了同一个 scale：先构造 `g` 时是 0.5，先构造 `u` 时是 2。另一张小图在全 1 输入上计算 `Q_out(a × Q_1/16(b))`，输出的 scale 从 1/16 升到 1/2 时，依次返回 1、2、4、8，正好是 `b` 的整数码用输出的 scale 反量化的结果。把乘积限制在输出那一步能表示的范围内，四个结果就都对了。一条规律可以解释两个测试里的所有错值：某个输入反量化时，用了另一步的 scale。这是从输出推断的，我们没有看到内部。[详细页面](../../findings/coreai-qdq-multiply-scale/)还包括一个有同样问题的已发布 QAT 模型、两种办法各自的局限，以及 Core ML 的测试：在 ANE 上错得一样，在 CPU 上正确（2026-09-15 补充）。

日志只能说明 ANE 参与了这些调用，不能说明是硬件还是软件的哪一部分出了错。这里只测了 coreai-torch 0.4.1。更早对 0.4.1 和 0.4.2 的比较见[版本对照表](../../results/historical/quantization-expected-results.json)和它的[来源](../../results/historical/quantization-provenance.json)。

![乘法测试的四种情况：scale 相同、scale 不同、调换构造顺序、把量化步骤写开。](../../docs/figures/qdq-scale-controls.svg)

图 3：误差只针对正常输入；ANE 一列要求四次调用都有请求。这些输入既不在正中间，也不会被截断。

## 5. 分组权重：先猜是怎么错的，再去验证

另一个小测试有 64 个输入、64 个输出，每个输出行有两个 scale，输入是单位矩阵。这样每个输出值正好对应一个权重，不会混入长求和的误差。

用 Core AI 保存的 4-bit 索引、查找表、scale 和连接关系都是对的，但输出有 **1921 / 4096** 个值是错的，相对 L2 误差为 **0.450247**。我们猜测：二维的 scale 表被当成一长串来读，前 64 个值被当成了每行的 scale。按这个猜测算出的结果，和 ANE 的输出完全一致。把权重拆开的版本则完全正确。[两种比较](../../results/fresh/smoke.json)

也就是说，这个猜测能说中每一个错值，而正确的版本和它对不上。但这仍不等于看到了内部发生的事。Core ML 用另一种方式保存这些权重，算得对，却是在 CPU 上算的，所以还不知道那种方式在 ANE 上对不对。哪种权重在哪里跑，见[第二篇](02-分组量化如何改变ANE的执行图.md)。

## 6. 自己核对

没有设备，也可以核对已发布的表格和记录：

```sh
.venv/bin/python scripts/summarize.py
.venv/bin/python results/historical/tests/verify_historical.py
.venv/bin/python -m unittest discover -s tests -v
```

第一条命令核对表格和正文里的数字，第二条核对更早的速度记录，第三条运行不需要设备的测试，包括正中间舍入、截断和记录损坏的情况。它们都不会调用 ANE。早期舍入测试的记录里还列出了来源文件和哈希。

在[受支持的 Mac](../../docs/REPRODUCING.md) 上，用一个新的输出目录运行：

```sh
.venv/bin/ane-scope run --suite compatibility --output runs/article-arithmetic
.venv/bin/ane-scope verify runs/article-arithmetic
.venv/bin/ane-scope report runs/article-arithmetic
```

这会运行分组权重和乘法测试。要重新得到 <!-- claim:g1w.qdq.ties-even-mismatches@g1w-006 -->128<!-- /claim --> 层的 RNE 和 RZA 比较，请用 `--suite throughput` 和另一个新目录，它还包含全部计时，耗时更长。所有步骤依次执行，并有资源限制。

如果 Apple 修好了这些问题，就把正确的输出记为新结果，测试并不要求错误一直存在。参考答案要在看到新输出之前定好；如果必须改，就另记一个版本，用新的输入验证，并保留原来的失败记录。这样才分得清变的是设备、参考答案还是模型。

[下一篇](04-W4A16留在ANE上值得吗.md)让一个 4-bit MLP 长时间运行，测量发热和它对其他 GPU 任务的影响。
