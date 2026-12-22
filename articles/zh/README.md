# LLMs on Apple Neural Engine 研究文章

[English](../README.md) | 中文

如果想判断是否把 LLM 推理挪到 ANE，先读[第 06 篇](06-按输入匹配的ANE固定图.md)，再读[第 05 篇](05-Qwen3-4B的Prefill、Decode与能耗.md)了解更早只有三种图时的结果。想了解量化和测量方法，从第 01 篇读起。每篇标题下都有英文入口。

| 文章 | 主要问题 |
|---|---|
| [01 · 怎样确认量化模型在 ANE 上真的变快了](01-如何验证ANE的量化加速.md)  |  相信一个计时结果之前，要检查什么？ |
| [02 · 分组量化的权重在 ANE 上：哪些能跑，哪些会出错，拆分要多少代价](02-分组量化如何改变ANE的执行图.md)  |  每个输出通道有多个 scale 的权重，ANE 能跑吗？ |
| [03 · ANE 的输出对不上时：是舍入、用错 scale，还是模型变差了？](03-ANE算术兼容性.md)  |  一个误差数字到底说明了什么？ |
| [04 · 把 4-bit MLP 放在 ANE 上值得吗：速度、发热和 GPU 共用](04-W4A16留在ANE上值得吗.md)  |  慢一些但更凉，划算吗？ |
| [05 · Qwen3-4B 在 ANE 上的 Prefill、Decode 与能耗](05-Qwen3-4B的Prefill、Decode与能耗.md)  |  完整 LLM 的低功率何时意味着低能耗？ |
| [06 · Qwen3-4B 在 ANE 上：按输入匹配的固定图](06-按输入匹配的ANE固定图.md)  |  ANE 在长提示词上变慢，有多少是因为只有三种图？ |

更短的专题页（英文）包括：[8-bit 激活什么时候有用](../../findings/quantized-speedup-conditions/)、[用错 scale 的乘法](../../findings/coreai-qdq-multiply-scale/)、[attention 的精度](../../findings/attention-product-precision/)，以及[加载 ANE 模型为什么会占满磁盘](../../findings/ane-compiler-service-disk/)。[全部发现](../../findings/)

精确数值和不需要设备的核对方法见[测量表](../../docs/MEASUREMENTS.md)和[复算命令](../../docs/REPRODUCING.md)。[边界](../../docs/SCOPE.md)、[方法](../../docs/METHODS.md)和[来源](../../docs/PROVENANCE.md)说明测了什么、记录来自哪里。两种语言的图内均使用英文标签，来源列在[图表目录](../../scripts/figures/README.md)。[后续研究问题](../../docs/RESEARCH.md)。
