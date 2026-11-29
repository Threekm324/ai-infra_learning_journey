# Attention Is All You Need · 问题与解答

> 读论文时卡住的地方都记在这里：一条问题、一条回答，按论文顺序编号。
>
> 论文：*Attention Is All You Need*，Vaswani et al.，NeurIPS 2017 ｜ [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
> 本地原文：`论文/Attention_Is_All_You_Need.pdf`（工作区根目录，未入仓库）

## 怎么用

1. 直接在对话里提问，尽量带上 **章节号 / 图号 + 卡住的原句**（例：§3.2.1 里为什么要除以 $\sqrt{d_k}$）。
2. 先在对话里回答，再把这一问一答追加到下面的「问答正文」，编号 Q1、Q2……
3. 每次追加后 commit + push 到 [ai-infra_learning_journey](https://github.com/Threekm324/ai-infra_learning_journey)，索引表同步更新。

## 问题索引

| # | 问题 | 位置 | 状态 | 日期 |
| :--- | :--- | :--- | :--- | :--- |
| — | 暂无，等第一个问题 | — | — | — |

## 论文结构速查

| 章节 | 讲什么 | 读的时候盯住 |
| :--- | :--- | :--- |
| §3.1 | Encoder / Decoder 堆叠 | 每层两个 sub-layer，都是「残差 + LayerNorm」包一层 |
| §3.2.1 | Scaled Dot-Product Attention | $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$；先问为什么除以 $\sqrt{d_k}$ |
| §3.2.2 | Multi-Head Attention | 8 个头各自投影到 $d_k=d_v=64$，拼回来再过 $W^O$ |
| §3.3 | Position-wise FFN | 两层线性 + ReLU，每个位置独立，不跨 token |
| §3.4 | Embedding + Positional Encoding | 词向量乘 $\sqrt{d_{model}}$；正弦编码怎么区分位置 |
| §3.5 | 为什么不用 RNN / CNN | 任意两位置路径长度 $O(1)$；表 1 的复杂度对比 |
| §4 | 训练设置 | Adam + warmup、dropout、label smoothing |
| §5 | 结果 | BLEU、表 2 / 3 / 4 分别消融了什么 |
| §6 | 结论 | 只靠 attention 也能做序列转换，不依赖循环和卷积 |

## 问答正文

<!-- 新条目模板：
### Q1 · 一句话问题

- **位置**：§3.2.1，图 2
- **原句**："..."
- **卡点**：...
- **答**：...
- **一句话记住**：...
- **日期**：2026-11-29
-->
