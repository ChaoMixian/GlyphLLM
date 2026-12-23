# GlyphGPT：用局部改写规则训练一个小型 GPT

这个项目先拆解 [Geist Mono Highlight](https://geist-mono-highlight.vercel.app/) 为什么能“只靠字体做语法高亮”，再把同一种计算视角——**上下文条件换形 / 局部改写 + 状态传递**——用于一个可训练、可复现的小型 Decoder-only GPT。

模型只有 **661,632 个参数**（4 层、128 维、4 个注意力头，2.5 MB checkpoint）。它从零训练，学习 8 条初等元胞自动机规则，其中包括图灵完备的 **Rule 110**。在训练覆盖的 12–28 列行长和 1–6 步视野内，Rule 110 连续生成达到逐格 100% 精确。

> 重要结论：高亮字体的 OpenType 规则本身是有限状态/有限上下文的换形系统，**默认并不图灵完备**。本项目的 GPT 也不是单次前向就图灵完备；自回归历史充当可增长的外部存储，而当前原型仍有上下文长度、行长和步数外推边界。详见 [原理拆解](docs/principle.md)。

## GlyphLLM：纯静态预测字体 Demo

[web](web) 中附带了可直接部署到 Vercel 的 GlyphLLM demo。它把 177 个词、176 个起始状态和 243 个无歧义 bigram 转移编译进 Geist Mono 的 GSUB/COLR/CPAL 表：

- 输入 `the weather > _`，字体内部会把 `_` 替换成 `<code>feels</code>`；
- 预测词、状态箭头和不同句子路径使用 COLR/CPAL 颜色；
- 关闭 Auto 时只显示下一个词，按 Tab 插入一个词；
- 打开 Auto 后，控制器每 620 ms 插入一个词，直到完整句号；
- 预测与着色逻辑在字体中，JavaScript 只负责 Tab、定时器、开关和把 token 插入页面。

本地测试：

```bash
python3 -m http.server 8000 --directory web
```

打开 <http://127.0.0.1:8000>。Vercel 可直接读取仓库根目录的 `vercel.json`，静态输出目录为 `web`。

重新编译字体和同源模型：

```bash
python3 -m pip install -e '.[font]'
python3 scripts/build_predictive_font.py
```

产物：

- `web/GlyphLLM.woff2` / `web/GlyphLLM.ttf`
- `web/language-model.json`
- `model/language-model.json`（人工维护的语言模型源）
- `scripts/build_predictive_font.py`（OpenType 编译器）

更完整的字体结构、输入语法与交互边界见 [GlyphLLM 技术说明](docs/glyphllm.md)。

字体使用 Geist Mono 的 OFL 授权，许可证位于 [fonts/OFL.txt](fonts/OFL.txt)。

## 快速运行

环境：Python 3.10+、PyTorch 2.2+、NumPy。仓库已附训练好的 checkpoint，可直接生成：

```bash
python3 -m glyph_gpt.generate \
  --checkpoint artifacts/glyph_gpt.pt \
  --rule 110 \
  --initial '........#...............' \
  --rows 6
```

输出是标准 Rule 110、零边界下的 6 步连续演化：

```text
@110
........#...............
.......##...............
......###...............
.....##.#...............
....#####...............
...##...#...............
..###..##...............
```

从零重训（macOS MPS 上本次约 4 分钟，CPU/CUDA 也可运行）：

```bash
python3 -m glyph_gpt.train \
  --steps 3000 --batch-size 64 \
  --min-width 12 --max-width 28 --max-horizon 6 \
  --out artifacts/glyph_gpt.pt
```

测试：

```bash
python3 -m pytest -q
```

## 它到底怎么“用高亮原理”

Geist Mono Highlight 把词法模型压进字体：输入字符先由 `cmap` 映射成字形；浏览器执行 GSUB 中成千上万条 `SingleSubst`、`ChainContextSubst`、`ReverseChainSingleSubst` 等 lookup；上下文匹配后，当前字形被替换为另一个“状态字形”。GPOS 与 COLR/CPAL 再决定颜色和位置。整个过程没有高亮 JavaScript，也没有语言语法树。

GlyphGPT 保留的计算骨架是：

1. 一条规则由局部上下文决定输出（元胞自动机的 3 格邻域 ↔ OpenType 的 backtrack/input/lookahead）。
2. 一次前向并行算出整行下一状态（GSUB 批量换形 ↔ GPT 对下一行做 next-token prediction）。
3. 新状态加入历史，再计算下一状态（字体连续 shaping ↔ GPT 自回归 rollout）。

区别在于：字体里的换形表由人编译，GlyphGPT 的 8 条规则没有写进权重或注意力掩码，而是由交叉熵训练从轨迹中推断出来。`@110` 是规则控制前缀，不同规则共享同一组权重。

## 实测结果

训练配置：`3000` 步、batch size `64`、AdamW、峰值学习率 `3e-3`、余弦退火；每样本随机选 `12–28` 列、`1–6` 行、8 条规则之一。最终验证损失为 `0.000108`。

### Rule 110 连续 rollout

每个尺寸 30 条随机初始行，每条自回归生成 6 行；只有整条 trajectory 全对才算 rollout exact。

| 行长 | 训练时是否覆盖 | 单格准确率 | 整行准确率 | 完整 rollout 准确率 |
|---:|---|---:|---:|---:|
| 16 | 是 | 100.00% | 100.00% | 100.00% |
| 24 | 是 | 100.00% | 100.00% | 100.00% |
| 28 | 是 | 100.00% | 100.00% | 100.00% |
| 32 | 否 | 33.91% | 0.00% | 0.00% |

原始结果见 [evaluation-rule110.json](artifacts/evaluation-rule110.json)。

### 同一模型切换 8 条规则

行长固定 24、每条生成 6 行、每条规则 20 个随机初态（共 160 条 rollout / 960 行 / 23,040 格）：

| 规则 | 性质示例 | 单格 / 整行 / 完整 rollout |
|---:|---|---|
| 0 | 恒零 | 100% / 100% / 100% |
| 30 | 混沌 | 100% / 100% / 100% |
| 90 | 线性 XOR | 100% / 100% / 100% |
| 110 | 图灵完备 | 100% / 100% / 100% |
| 150 | XOR 变体 | 100% / 100% / 100% |
| 184 | 交通流规则 | 100% / 100% / 100% |
| 204 | 恒等 | 100% / 100% / 100% |
| 255 | 恒一 | 100% / 100% / 100% |

各规则原始结果见 `artifacts/rule-*.json`。

### 必须一起看的边界

- **行长外推失败**：训练只见过 12–28 列，32 列时模型开始错误地预测换行和错位，完整 rollout 为 0%。
- **视野外推有限**：训练 horizon 是 1–6。单点初态前 6 步完全正确，但直接生成 8 步会在第 8 步出错。
- **固定上下文**：模型的 `max_seq_len` 是 512，没有无限纸带。
- **这是规则学习原型**：它证明小模型可以学到可组合、上下文相关的逻辑改写并精确迭代，不证明 66 万参数的静态网络本身图灵完备。

## 项目结构

- [glyph_gpt/model.py](glyph_gpt/model.py)：Decoder-only GPT，RoPE、因果注意力、两层 GELU MLP、输入输出 embedding 共享。
- [glyph_gpt/rules.py](glyph_gpt/rules.py)：标准初等元胞自动机真值表、Rule 110 演化与精确 rollout。
- [glyph_gpt/data.py](glyph_gpt/data.py)：在线生成训练轨迹，只在答案后缀上计算交叉熵。
- [glyph_gpt/train.py](glyph_gpt/train.py)：训练与 checkpoint 管理。
- [glyph_gpt/evaluate.py](glyph_gpt/evaluate.py)：单格、整行、完整 rollout 的严格评测。
- [glyph_gpt/inspect_font.py](glyph_gpt/inspect_font.py)：直接读取 Geist 字体的 OpenType 表，统计 GSUB/GPOS 规则类型。
- [docs/principle.md](docs/principle.md)：源码、OpenType 表统计、图灵完备性分析、GPT 架构与实验解释。

若已下载官方 `GeistMonoHighlight.ttf`，可复现字体统计（脚本不附带或再分发字体）：

```bash
python3 -m glyph_gpt.inspect_font --font /path/to/GeistMonoHighlight.ttf
```

