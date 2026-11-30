# Attention Is All You Need · 问题与解答

> 读论文时卡住的点，一问一答，按论文顺序编号。
>
> 论文：*Attention Is All You Need*，Vaswani et al.，NeurIPS 2017 ｜ [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
> 本地原文：`论文/Attention_Is_All_You_Need.pdf`（工作区根目录，未入仓库）

## 怎么用

1. 提问时尽量带上 **章节号 / 图号 + 卡住的原句**。
2. 先在对话里回答，再把这一问一答追加到「问答正文」，编号 Q1、Q2……
3. 每次追加后 commit + push 到 [GitHub 仓库](https://github.com/Threekm324/ai-infra_learning_journey)，索引表同步更新。

## 问题索引

| # | 问题 | 位置 | 状态 | 日期 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Q、K、V 到底是什么？打分和 softmax 是什么关系？ | §3.2.1 | 已答 | 2026-11-29 |
| 2 | `d_k` 是什么？为什么 query 也用 `d_k`，没有 `d_q`？ | §3.2.1 / §3.2.2 | 已答 | 2026-11-29 |
| 3 | RNN/CNN 之前是什么结构？encoder、decoder 在哪？加 attention、换 Transformer 各改了什么？ | 摘要 / §1 / §3.1 | 已答 | 2026-11-30 |

## 论文结构速查

| 章节 | 讲什么 | 读的时候盯住 |
| :--- | :--- | :--- |
| §3.1 | Encoder / Decoder 堆叠 | 每层两个 sub-layer，都是「残差 + LayerNorm」包一层 |
| §3.2.1 | Scaled Dot-Product Attention | `softmax(QK^T/√d_k)·V`；先问为什么除以 `√d_k` |
| §3.2.2 | Multi-Head Attention | 8 个头各自投影到 `d_k=d_v=64`，拼回来再过 `W^O` |
| §3.3 | Position-wise FFN | 两层线性 + ReLU，每个位置独立，不跨 token |
| §3.4 | Embedding + Positional Encoding | 词向量乘 `√d_model`；正弦编码怎么区分位置 |
| §3.5 | 为什么不用 RNN / CNN | 任意两位置路径长度 O(1)；表 1 的复杂度对比 |
| §4 | 训练设置 | Adam + warmup、dropout、label smoothing |
| §5 | 结果 | BLEU、表 2 / 3 / 4 分别消融了什么 |
| §6 | 结论 | 只靠 attention 也能做序列转换，不依赖循环和卷积 |

## 问答正文

### Q1 · Q、K、V 到底是什么？打分和 softmax 是什么关系？

- **位置**：§3.2.1 式 1，图 2 左
- **原句**："The input consists of queries and keys of dimension `d_k`, and values of dimension `d_v`. We compute the dot products of the query with all keys, divide each by `√d_k`, and apply a softmax function to obtain the weights on the values."
- **卡点**：把 Q/K/V 当成三份输入；以为「Q 行数 = K 列数」才能相乘；不清楚 softmax 对哪个维度做。
- **答**：一次投影出三个角色，再做三步矩阵乘法。

`Attention(Q,K,V) = softmax(QK^T/√d_k)·V`

同一批 token 向量 `X` 分别乘三个可学习矩阵：`Q=XW^Q`（我要找什么）、`K=XW^K`（我挂什么牌）、`V=XW^V`（我携带什么）。三者都是 n 行，一行一个 token。

![Q/K/V 与注意力流程](assets/qkv-attention-flow.png)

| 步骤 | 式子 | 形状 | 在干什么 |
| :--- | :--- | :--- | :--- |
| 打分 | `S=QK^T` | `(n×d_k)(d_k×n)→n×n` | `S[i,j]=q_i·k_j`，第 i 个 token 对第 j 个 key 的匹配分 |
| 归一化 | `A=softmax(S/√d_k)` | `n×n` | 逐行 softmax，第 i 行和为 1 |
| 加权 | `O=AV` | `(n×n)(n×d_v)→n×d_v` | 第 i 行 = 所有 `v_j` 按 `A[i,j]` 加权求和 |

三个易错点：

1. **转置只是书写约定**：Q、K 都是 `n×d_k`，直接乘不合法；K 转成 `d_k×n` 才满足「左列 = 右行」。q、k 本身就是行向量，转置只是把 k 竖起来做点积。
2. **softmax 逐行做**：每行独立归一化，A 的每行和为 1，第 i 行就是 token i 的注意力分布。
3. **除以 `√d_k` 是数值稳定**：`d_k` 越大点积方差越大，softmax 越尖、梯度越接近 0。

例（猫 / 追 / 老鼠）：老鼠的 q 与「猫」「追」的 k 点积高，softmax 后权重集中在这两列，输出主要是它俩的 v 混合。

论文取 `d_k=d_v=d_model/h=64`，所以 `QK^T` 是 n×n，O 仍是 n×64。

- **一句话记住**：每个 token 同时发问、挂牌、带货；`QK^T` 算「谁问谁」，softmax 把每行变成比例，再按比例搬 v。
- **日期**：2026-11-29
- **来源**：与豆包的讨论

### Q2 · `d_k` 是什么？为什么 query 也用 `d_k`，没有 `d_q`？

- **位置**：§3.2.1 第一段；§3.2.2
- **原句**："The input consists of queries and keys of dimension `d_k`, and values of dimension `d_v`."
- **卡点**：把 `d_k` 当成 key 专属的维度，觉得 query 该有 `d_q`。
- **答**：`d_k` 是长度（标量），不是 key 向量本身；而且是 q 和 k 共用的长度。

![为什么 Q、K 同维而 V 可以不同维](assets/why-dk-not-dq.png)

`X(n×d_model)·W^Q(d_model×d_k)→Q(n×d_k)`，`W^K` 同样输出 `d_k`。两者必须同宽，因为打分是点积 `q_i·k_j`，长度不同就没有定义。真要不同维，得插入一个 `d_q×d_k` 的矩阵做 `q_i^T W k_j`，那是双线性注意力，不是论文的点积注意力。所以只定义一个 `d_k`：`d_q` 不是省略，而是恒等于 `d_k`。

V 不参与点积，只被 A 加权求和：`A(n×n)·V(n×d_v)→n×d_v`，任意 `d_v` 都合法，`d_v` 只决定输出宽度。论文取 `d_v=d_k=64` 是为了多头拼接整齐，不是数学要求。

式 1 除 `√d_k` 而不是 `√d_v`，正因为 `d_k` 是点积的维度。

- **一句话记住**：`d_k` 是 q 和 k 共用的尺子，`d_v` 是 v 自己的宽度。
- **日期**：2026-11-29

### Q3 · RNN/CNN 之前是什么结构？encoder、decoder 在哪？加 attention、换 Transformer 各改了什么？

- **位置**：摘要前两句；§1；§3.1；图 1
- **原句**："The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism."
- **卡点**：不知道 encoder、decoder 在系统里的位置；也不清楚 attention 加进去前后到底改了什么。
- **答**：任务都是「源句 → 目标句」。encoder 在源语侧，把源句读成一排表示；decoder 在目标语侧，逐词生成译文。两者中间那条「通道」，就是每一代的差别。

![四代序列转换结构](assets/seq2seq-four-eras.png)

| 代 | 中间通道 | 关键变化 |
| :--- | :--- | :--- |
| 统计机器翻译（2014 前） | 短语表 + 搜索 | 没有神经网络：对齐、短语表离线建好，解码器靠 n-gram 打分拼译文 |
| RNN encoder-decoder（2014） | 一个固定向量 `c` | encoder 只交最后一步隐状态，长句被压扁 |
| RNN + attention（2015） | 一排 `h_i` + 每步权重 | decoder 每步回头查源句，权重可解释成对齐 |
| Transformer（2017） | 每层 cross-attention | 内部 self-attention、之间 cross-attention；没有循环，任意两位置直连 |

**换几个比喻，把四代串一遍**

- SMT 像手工作坊：零件箱（短语表）里全是切好的词块，装配工（解码搜索）按单子取件，质检员（n-gram）只认「顺不顺口」。
- RNN 像记性差的同传：听完中文只准带一张便利贴进小黑屋，凭记忆写英文；句子一长，便利贴写不下。
- RNN+attention 像允许回头瞟原文的同传：写 `chases` 时目光落在「追」，写 `cat` 时落在「猫」。
- Transformer 像圆桌会议：每个词一个座位，人手问题卡 Q、名牌 K、资料袋 V；一轮就是所有人同时互相看一遍。

**全结构对照：会议里谁在干什么**

| 组件 | 会议里的角色 | 一句话 |
| :--- | :--- | :--- |
| 词向量 + 位置编码 | 与会者 + 座位号 | 没有座位号，圆桌分不清谁先谁后 |
| self-attention | 互相看名牌、交换资料 | 每个词按相关度把别人的资料汇总到自己这页 |
| 多头 | 8 张桌子同时开 | 各组聊不同关系：语法、指代、位置、语义 |
| mask | 只许看左边 | decoder 不能偷看还没写出来的词 |
| cross-attention | 隔窗向 encoder 要纪要 | Q 是 decoder 当前这格，K/V 是 encoder 全部位置 |
| FFN | 散会回工位消化 | 逐位置独立，不跟别的座位串门 |
| 残差 + LayerNorm | 原稿别丢 + 统一格式 | 层再深也不至于开丢自己 |
| ×6 层 | 同一套会开六轮 | 越往后越抽象：词形 → 短语 → 句意 |

![圆桌会议版 Transformer](assets/transformer-roundtable.png)

**CNN 呢？它也能并行**

ConvS2S / ByteNet 把 RNN 换成卷积：训练时所有位置同时算，顺序操作 O(1)，这一点和 Transformer 一样——所以「并行」不是分水岭，分水岭是「一层能看多远、权重随不随内容变」。

| 路线 | 训练并行 | 一层连接 | 最远路径 | 每层代价 | 权重 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RNN | 否，逐词 | 上一步隐状态 | O(n) | O(n·d²) | 固定 |
| CNN | 是 | 左右 k/2 个邻居 | 普通 O(n/k)，膨胀 O(log_k n) | O(k·n·d²) | 固定卷积核 |
| self-attention | 是 | 全部 n 个位置 | O(1) | O(n²·d) | 由 Q·K 现算 |

打个比方：卷积像一排人只跟邻座交头接耳，消息一跳一跳传，传到队尾已经走样；注意力像每人手里有全场名牌，直接点名。代价是点名得给每个人发一张卡——n² 张，句长一长就贵。

所以论文不否认卷积能并行，它针对的是「局部核 + 固定权重」：想连远处得靠堆层，想换一种「怎么看」得整个重训。翻译句长通常几十，n² 比 n·d² 还便宜，注意力这时划算；n 很大时反而贵，后来的高效注意力就是在补这个。视觉里卷积仍是主力，也说明不是全面碾压。


例：`猫追老鼠` → `the cat chases the mouse`，译到 `chases` 时——

- SMT：短语表给出 `chases`，语言模型保证 `the cat` 的词序。
- RNN：只有 `c`，没有「看哪里」这回事。
- RNN+attention / Transformer：权重主要落在「追」，后者在每层 cross-attention 各做一次。

把镜头拉近到 decoder：写 `cat` 时向「猫」要资料，写 `chases` 时向「追」要资料，写 `the mouse` 时向「老鼠」要资料；每写完一个词就接到队尾，再开一轮——这就是自回归。

- **一句话记住**：encoder 读源语、decoder 写目标语；attention 把「一个固定向量」换成「一排可查询的向量」；Transformer 把这种查询开成一场所有人同时发言的圆桌会议。
- **日期**：2026-11-30

<!-- 新条目模板：
### Q4 · 一句话问题

- **位置**：§3.2.1，图 2
- **原句**："..."
- **卡点**：...
- **答**：...
- **一句话记住**：...
- **日期**：2026-11-29
-->
