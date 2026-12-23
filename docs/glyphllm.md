# GlyphLLM：把语言预测编译进字体

GlyphLLM 让 OpenType 自己完成下一步词预测的可见部分。浏览器只负责编辑文本、计时和把已知 token 插入句子；词表、上下文状态、预测词 glyph 和颜色全部位于字体文件中。

## 输入语法

字体预测探针使用：

```text
word > _
```

也可以提供两词上下文：

```text
the weather > _
```

GSUB 会把 `>` 换成状态 glyph，再把 `_` 换成该状态对应的预测词 glyph。未知上下文不会替换 `_`。

## 模型源

[model/language-model.json](../model/language-model.json) 包含 19 条句子路径。当前编译结果为：

- 177 个可见 token
- 176 个 start transition
- 243 个无歧义 bigram transition
- 4 个句子调色板

构建器同时读取这一份模型源，生成两个产物：

1. `GlyphLLM.woff2` / `GlyphLLM.ttf`
2. `web/language-model.json`

字体是预测演示的事实来源；网页控制器使用同一份编译数据驱动 Tab 和自动续写，避免演示规则与字体规则不一致。

## OpenType 结构

- `GSUB LookupType 4`：把词内字符压成单字 token glyph。
- `GSUB LookupType 6`：用一至两个上下文 token 选择隐藏状态 glyph。
- `GSUB LookupType 1`：把 `_` 替换为预测词 glyph。
- `COLR v0`：为状态与预测词提供彩色图层。
- `CPAL`：提供 light / dark 两套调色板。
- `calt` / `rlig`：让现代浏览器在默认 shaping 中启用以上规则。

## 交互边界

OpenType shaping 没有时钟、输入事件、光标或追加文本能力。因此：

- **字体负责**：词表、上下文匹配、状态转移、预测词换形、颜色。
- **约 280 行控制器负责**：Auto 开关、Tab、逐词插入、动画和句尾停止。

严格来说，这不是一个 Transformer。它是一个可读、可编辑、可重新编译的有限状态 bigram 语言模型。

## 重新构建

```bash
python3 -m pip install -e '.[font]'
python3 scripts/build_predictive_font.py
python3 -m pytest -q
python3 -m http.server 8000 --directory web
```
