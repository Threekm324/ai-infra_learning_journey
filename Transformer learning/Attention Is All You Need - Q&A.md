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
| 1 | Q、K、V 到底是什么？打分矩阵和 softmax 是什么关系？ | §3.2.1 | 已答 | 2026-11-29 |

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

### Q1 · Q、K、V 到底是什么？打分矩阵和 softmax 是什么关系？

- **位置**：§3.2.1 Scaled Dot-Product Attention（式 1），图 2 左
- **原句**：*"The input consists of queries and keys of dimension $d_k$, and values of dimension $d_v$. We compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values."*
- **卡点**：把 Q、K、V 当成三份不同的输入；以为「Q 的行数 = K 的列数」才能相乘；也不清楚 softmax 是在哪个维度上做的。
- **答**：一次投影出三个角色，再做三步矩阵乘法：打分 → 逐行 softmax → 加权求和。拆开看。

式 1：$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$

同一个 token 向量 $x$ 分别乘三个**可学习**矩阵，得到 $q=xW^Q$（我要找什么）、$k=xW^K$（我挂什么牌子）、$v=xW^V$（我携带什么）。Q、K、V 不是三套数据，是同一批 token 的三种视图，每一行仍对应一个 token。

![Q/K/V 与注意力流程](assets/qkv-attention-flow.png)

三步矩阵乘法：

| 步骤 | 式子 | 形状 | 在干什么 |
| :--- | :--- | :--- | :--- |
| 打分 | $S=QK^\top$ | $(n\times d_k)(d_k\times n)\to n\times n$ | $S_{ij}=q_i\cdot k_j$：第 $i$ 个 token 的 query 对第 $j$ 个 key 的匹配分 |
| 归一化 | $A=\mathrm{softmax}(S/\sqrt{d_k})$ | $n\times n$ | 逐行 softmax，第 $i$ 行和为 1：token $i$ 把注意力怎么分给全句 |
| 加权 | $O=AV$ | $(n\times n)(n\times d_v)\to n\times d_v$ | 第 $i$ 行 $=\sum_j A_{ij}v_j$，按权重把所有人的 value 搬过来 |

三个容易卡住的点：

1. **转置只是书写约定。** $Q$、$K$ 都是 $n\times d_k$，直接相乘不合法（左矩阵列数 $d_k$ ≠ 右矩阵行数 $n$）；把 $K$ 转成 $d_k\times n$ 才满足「左列 = 右行」。$q$、$k$ 本身就是 $d_k$ 维行向量，转置不是把数据变形，只是把 $k$ 竖起来好做点积。
2. **softmax 是逐行做的**，不是对整个矩阵做。每一行独立归一化，所以 $A$ 每行和为 1，第 $i$ 行就是 token $i$ 的注意力分布。
3. **除以 $\sqrt{d_k}$ 是为了数值稳定。** $d_k$ 越大，点积方差越大，softmax 越尖，梯度越接近 0；缩放把分数拉回可训练区间。

一个三 token 的例子（猫 / 追 / 老鼠）：老鼠的 query 与「猫」「追」的 key 点积高 → softmax 后这两列权重大 → 老鼠这一行的输出主要是猫、追的 value 混合。这就是「指代 / 依赖」在 attention 里的样子。

论文里 $d_k=d_v=d_{model}/h=64$，所以 $QK^\top$ 是 $n\times n$，$O$ 仍是 $n\times 64$，送进 FFN 时形状不变。

- **一句话记住**：每个 token 同时发问（q）、挂牌（k）、带货（v）；$QK^\top$ 算「谁问谁」，softmax 把每行变成分配比例，再按比例把 value 搬过来。
- **日期**：2026-11-29
- **来源**：与豆包的讨论（Q/K/V 的实际含义、打分与 softmax 的关系）

<!-- 新条目模板：
### Q2 · 一句话问题

- **位置**：§3.2.1，图 2
- **原句**："..."
- **卡点**：...
- **答**：...
- **一句话记住**：...
- **日期**：2026-11-29
-->
