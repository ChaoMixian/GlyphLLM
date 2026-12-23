# 从 Geist Mono Highlight 到 GlyphGPT

## 1. 站点到底做了什么

Geist Mono Highlight 的公开页面写明：它把压缩后的 `gpu-lexer` 模型放进 **Geist Mono** 字体；高亮时浏览器并没有运行高亮 JavaScript，而是在 OpenType shaping 过程中执行字体里的模型。页面还给出两个关键事实：

- 这不是语言词典或语法解析器，而是按局部上下文做近似词法判断；
- 原生 textarea 可能逐可见行 shaping，跨行预览把多行文本一次交给字体，因此 `/*` 的注释状态能影响后续行。

这个结论不能只靠宣传语，所以可以直接拆 TTF。对站点提供的 `GeistMonoHighlight.ttf` 运行 `python3 -m glyph_gpt.inspect_font --font ...`，读到：

| 项目 | 数值 |
|---|---:|
| glyph 总数 | 49,563 |
| 可变轴 | `THME` 0–6（默认 1）、`DPTH` 0–100（默认 0） |
| GSUB lookup | 3,603 |
| GSUB 解包后的 subtable | 6,458 |
| — `SingleSubst` | 3,090 |
| — `ChainContextSubst` | 2,154 |
| — `ReverseChainSingleSubst` | 927 |
| — `ContextSubst` | 256 |
| — `MultipleSubst` | 18 |
| — `LigatureSubst` | 13 |
| GPOS lookup | 129 |
| GPOS 解包后的 subtable | 137 |
| — `SinglePos` / `ContextPos` / `ChainContextPos` | 62 / 61 / 14 |
| COLR | v1，可解析 |
| CPAL | 2 个调色板，每个 48 项 |

普通字体只有几千个字形；这里多出的数万个 glyph 主要是“同一个字符在不同上下文状态下的版本”。`cmap` 先把输入字符映射成初始 glyph，随后 GSUB 按文本左右上下文把这些 glyph 变换到其他状态。

### 1.1 与高亮直接对应的 OpenType 机制

| OpenType 机制 | 计算含义 |
|---|---|
| `SingleSubst` | 无条件状态翻转：`state -> other_state` |
| `ContextSubst` / `ChainContextSubst` | 检查输入及左、右相邻 glyph class，匹配时调用后续 lookup |
| `ReverseChainSingleSubst` | 从右向左运行上下文替换，避免右邻状态尚未确定 |
| `MultipleSubst` / `LigatureSubst` | 把单字符拆成多槽，或把一段输入压成联合状态 |
| `GPOS` | 在字形完成状态选择后定位或选择对应层 |
| `COLR` / `CPAL` | 给最终字形选彩色层和主题调色板 |

因此，从计算抽象看，字体在高亮时做的不是“运行 JavaScript 分支”，而是：

```text
输入 glyph 序列
  -> 有序 lookup 队列
  -> 匹配有限上下文
  -> 替换成另一个状态 glyph
  -> 最终 glyph 决定颜色层
```

页面上的 `demo.js` 主要负责示例切换、textarea/预览布局、换行处理和字体加载；它没有遍历字符并添加 `<span>`。浏览器排版器才是规则的执行引擎。

## 2. “能表达逻辑”与“图灵完备”之间差了什么

有限上下文换形非常强：用 glyph class 编码 0/1，用不同上下文 lookup 实现 AND、OR、NOT，便能计算任何事先限定好大小的布尔电路，也能模拟有限状态自动机。若把颜色深度也编码成状态，还能同时输出多个结果。

但一份固定字体只有有限多个 glyph、有限多个 lookup，每个 lookup 只检查有限长度上下文。因此单份字体的高亮规则等价于一个大但固定的有限状态转换器：

- 它能求固定位宽的算术、固定层数的公式、正则语言与有限状态词法；
- 它不能仅凭这份有限表处理任意深度的括号匹配、任意长度的计数或任意长纸带模拟；
- 要成为图灵机，规则系统必须能访问**不受预设上限约束的存储/递归**。规则 110 之所以图灵完备，是因为它定义在无限一维纸带上；只取 24 格后，它也只有 `2^24` 个状态，是一个有限自动机。

所以更准确的说法是：

> 高亮字体的“上下文规则 -> 换形 -> 状态传递”是通用计算的局部算子，但有限字体实例不等于图灵完备。它可以在有限资源内实现任意给定逻辑电路，而任意计算需要把状态空间、上下文或反馈循环扩展到无固定上限。

这个区分也直接适用于 Transformer。固定层数、固定权重、固定输入长度的一次前向是有限深度电路。GPT 之所以能执行长推理，是因为 Decoder 每一步都维护不断增长的 token 历史：前面生成的字符会出现在下一步的 attention key/value 中，序列长度本身充当外部工作记忆。只要任务允许模型生成中间状态，它就可以把复杂计算展开为多步。换言之，通用性来自“有限局部算子 + 图灵机式外部反馈”，不是来自 66 万参数里的某个神奇神经元。

## 3. 为什么选 Rule 110

初等元胞自动机在一维二进制纸带上运行。每个位置只看上一行左、中、右三格 `(l, c, r)`，按一个三位真值表输出下一格的 0/1。规则编号是该表按 `111..000` 排成的 8 位二进制数：

```text
Rule 110 = 01101110₂

邻域  111  110  101  100  011  010  001  000
输出    0    1    1    0    1    1    1    0
```

边界外补 0。Rule 110 已被证明可在无限纸带上模拟通用计算；Rule 90 是左右邻居 XOR，适合检查线性逻辑；Rule 30 混沌，Rule 204 恒等，Rule 255 恒全 1，能检查模型是否真的按规则前缀切换，而不是只记住一种变换。

这正好和字体换形同构：

| OpenType 高亮 | 元胞自动机 |
|---|---|
| backtrack / input / lookahead | 左 / 中 / 右邻居 |
| 多个 glyph class | 二进制状态及邻域编码 |
| lookup 把 glyph 换成状态 glyph | 真值表输出下一状态 |
| 一次 shaping 处理整行 | 一次并行更新整行 |
| 下一篇文本继续 shaping | 新行成为下一轮输入 |

## 4. GlyphGPT 架构

这里用的是标准 Decoder-only Transformer（GPT 式 next-token LM）：

| 项目 | 设置 |
|---|---|
| tokenizer | 字符级，14 个有效字符 + PAD |
| 有效字母表 | `0123456789@`、换行、`.`、`#` |
| `d_model` | 128 |
| Transformer blocks | 4 |
| attention heads | 4 |
| FFN 宽度 | 384，GELU(tanh) |
| 归一化 | Pre-LayerNorm |
| 位置编码 | RoPE，旋转相对位置 |
| 注意力 | causal self-attention + padding mask |
| 输出层 | tied token embedding，无额外输出偏置 |
| 最大上下文 | 512 token |
| 总参数 | **661,632** |

每条样本形式如下：

```text
规则控制前缀          被训练的目标后缀
@110\n<初始行>\n  ->  <下一行>\n<再下一行>\n...
```

只有目标后缀计入交叉熵，前缀只作为条件。一个 batch 随机选择：

- 8 条规则之一；
- 12–28 列初始状态；
- 1–6 步演化长度；
- 独立的随机 0/1 初始行。

训练时对目标后缀做 teacher forcing；推理时每一步都取当前 logits 的 argmax，把生成字符接到历史末尾再预测下一字符。生成满一行后输出换行，共循环若干行。规则前缀、上一行所有比特和当前行已生成前缀都在同一个 causal context 中，因此模型可以用注意力读取上一行局部三格，并沿当前行传播输出位置。

模型没有手工写死的局部 mask、槽位或规则表。真正的“图灵完备规则”只是语料生成器定义的标签；模型必须从交叉熵和 66 万参数中自己学出跨行对齐、8 条规则选择和三格真值表。

## 5. 训练现象

命令：

```bash
python3 -m glyph_gpt.train \
  --steps 3000 --batch-size 64 \
  --min-width 12 --max-width 28 --max-horizon 6 \
  --out artifacts/glyph_gpt.pt
```

在本机 Apple Silicon MPS 上耗时约 245 秒。损失不是平滑单调下降，而是带有明显阶段变化：前 1,000 多步停在较高平台，约 1,500–2,000 步快速转入精确拟合，最终训练损失约 `0.0001`、验证损失 `0.000108`。这种延迟形成可泛化解的现象很像 grokking：早期模型在学字符串统计，找到跨行复制和规则组合的机制后才突然精确。

## 6. 结果与解释

### 6.1 分布内精确计算

Rule 110 在行长 16、24、28 上各取 30 个随机初态并连续生成 6 行：每格、每行、每条完整 rollout 都是 100%。且单点初始行 `........#...............` 的稀疏图案也正确，说明它并非只会处理训练分布中常见的约 50% 随机密度。

固定行长 24 时，同一权重在 8 条规则、每条 20 个随机初态上都达到 100% rollout exact。控制前缀变，预测函数跟着变，证明模型确实在做条件计算。

### 6.2 分布外失效提供反证

训练范围是 12–28 列，评测 32 列时：

- 单格准确率 33.91%；
- 整行准确率 0%；
- 完整 rollout 准确率 0%。

训练 horizon 是 1–6；生成 8 步时，单点初态第 8 步也会出错。这并不矛盾：RoPE 让相对对齐更容易，但模型仍然只优化过有限宽度和长度，且有效计算受 512-token context 限制。它没有自动获得无限纸带，也没有证明长度外推。

这恰好把“有限上下文换形系统”和“真正图灵完备的系统”之间的工程距离具体化了。下一步若想更接近通用计算，需要：

1. 用固定大小循环状态或 KV 压缩，让每个时间步只依赖上一状态，而不是把整条历史塞进上下文；
2. 使用可平移的局部相对位置偏置，训练多宽度、多 horizon 和长度课程；
3. 让模型生成二进制程序并由外部解释器/图灵机执行，模型负责编译和调度；
4. 明确区分权重、上下文、外部存储各自承担的可计算性，而不是把“可学 Rule 110”直接等同于“模型本身图灵完备”。

## 7. 参考

- Geist Mono Highlight：<https://geist-mono-highlight.vercel.app/>
- Geist Mono：<https://vercel.com/font?type=mono>
- Rule 110 与初等元胞自动机：Wolfram MathWorld / Wolfram Physics 的 Elementary Cellular Automaton 条目。
- OpenType GSUB/GPOS/COLR/CPAL 规范：Microsoft OpenType 文档。

