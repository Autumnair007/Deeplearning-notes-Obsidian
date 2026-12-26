---
type: concept-note
tags:
  - loss-function
  - cross-entropy
  - language-model
  - max-likelihood
status: done
aliases: [语言模型交叉熵, 语言模型的交叉熵损失]
topic: 交叉熵损失在语言模型中的应用
relationship: 单个独热目标的交叉熵等于对应类别的负对数似然（NLL）
---

# 语言模型的交叉熵损失

给定前缀 `apple`，训练文本接下来写的是 `banana`。如果模型给 `banana` 的概率从 0.1 提高到 0.6，这次预测的损失（正确类别概率的负对数）就会从约 2.30 降到 0.51。这里和图像分类一样，只要知道正确类别的概率，就能算出这条样本的损失。

第 5 节只用 `apple banana` 两个词元算一次损失。如果已经给出 `apple`，就只考查模型能否预测 `banana`。如果要求它从头写出两个词元，就要把第一步的预测也算进去。

## 1. 交叉熵、信息熵与 KL 散度

设 $\mathcal X$ 为有限的可能结果集合，数据服从分布 $P$，模型在同一集合上给出预测分布 $Q$。模型给实际结果 $x$ 分配的概率越小，观察到这一结果时的**惊异度** $-\log Q(x)$ 就越大。在数据分布 $P$ 下对惊异度取期望，得到交叉熵（cross-entropy）

$$
H(P,Q)=-\sum_{x\in\mathcal X}P(x)\log Q(x).
$$

下文使用自然对数，单位为 nat。换成以 2 为底的对数，单位就是 bit。$P(x)=0$ 的项按零贡献处理。若 $P(x)>0$ 而 $Q(x)=0$，交叉熵为无穷大。

如果预测分布与数据分布完全一致，平均惊异度就是信息熵 $H(P)=-\sum_x P(x)\log P(x)$。改用 $Q$ 时，多付出的平均代价称为 KL 散度（Kullback–Leibler divergence）。

$$
\begin{aligned}
H(P,Q)-H(P)
&=\sum_{x:P(x)>0}P(x)\big[\log P(x)-\log Q(x)\big]\\
&=D_{\mathrm{KL}}(P\Vert Q)\geq 0.
\end{aligned}
$$

非负性来自 $\log u\le u-1$。当所有 $P(x)>0$ 的位置都有 $Q(x)>0$ 时，令 $u=Q(x)/P(x)$，逐项应用不等式可得

$$
D_{\mathrm{KL}}(P\Vert Q)
\ge \sum_{x:P(x)>0}\big[P(x)-Q(x)\big]
=1-\sum_{x:P(x)>0}Q(x)\ge0.
$$

以一枚均匀硬币为例。即便模型精确给出 $(0.5,0.5)$，交叉熵仍为 $\log 2$，其中来自分布失配的部分为 0。若预测改为 $(0.9,0.1)$，则两种结果对应的损失分别为 $-\log 0.9$ 和 $-\log 0.1$。在真实分布下取平均，交叉熵为 $-\tfrac12\log(0.9\times0.1)\approx1.2040$，其中约 $0.5108$ 来自分布失配。

固定数据分布 $P$ 时，$H(P)$ 与模型参数无关。因此最小化 $H(P,Q)$ 与最小化 $D_{\mathrm{KL}}(P\Vert Q)$ 有相同的最优解。这里由数据分布决定各种结果在平均值中的权重，交换 $P$ 和 $Q$ 通常会得到不同的散度。

## 2. 单标签分类与负对数似然

训练时常常只知道这一次实际观察到的类别 $k$。设共有 $C$ 类，按程序中的习惯从 0 编号。没有标签平滑时，可以用独热向量 $p_i=\mathbf 1[i=k]$ 表示单个样本的目标。设 $q_i$ 是模型给第 $i$ 类的概率。代入交叉熵定义后，只有目标类别对应的一项留下来。

$$
H(p,q)=-\sum_{i=0}^{C-1} p_i\log q_i
      =-\left(1\cdot\log q_k+\sum_{i\ne k}0\cdot\log q_i\right)
      =-\log q_k.
$$

这个值恰好是观察到类别 $k$ 的负对数似然（negative log-likelihood，NLL）。例如类别依次为猫、狗、鸟，当前标签是狗，$p=(0,1,0)$，预测 $q=(0.1,0.7,0.2)$，损失为 $-\log 0.7\approx0.3567$。程序只需保存类别索引 1，无需为每个样本分配完整的独热向量。

独热向量描述的是**单次观测**。同一段前缀可以有多种合理续写，每次观察到一个词元，就得到一个独热目标。假如同一前缀出现了 10 次，其中 7 次接 `apple`，3 次接 `banana`，则这 10 个损失的均值为 $-0.7\log q_{\rm apple}-0.3\log q_{\rm banana}$。对样本取平均，经验频率就自然成为交叉熵的权重。使用软标签或教师模型分布时，单条样本本身就可以给多个类别分配权重，此时应保留求和式。

## 3. 自回归语言模型中的词表分类

设词表大小为 $V$，词元 ID 从 0 到 $V-1$。用 $t$ 表示**目标词元在序列中的位置**，从 1 开始计数。给定起始上下文 $c$ 和前面的词元 $x_{<t}=(x_1,\ldots,x_{t-1})$，参数为 $\theta$ 的模型预测下一个词元 $X_t$。记第 $i$ 个候选的概率为 $q_{t,i}=P_\theta(X_t=i\mid c,x_{<t})$，语料中实际出现的词元 ID 为 $x_t$。常见的因果语言模型用前一个输入位置输出的原始分数（logits）做这次预测。

一条序列会产生多个这样的分类问题。相比之下，情感分类可以让整条序列只对应一个标签。两者都能用交叉熵，差别在于**哪些位置有监督目标，以及预测时能看见哪些输入**。

## 4. 从单个词元的交叉熵到序列似然

将词表中的每个候选看作一个类别，用第 2 节的结论，可以写出第 $t$ 个目标的损失。

$$
\ell_t=-\sum_{i=0}^{V-1}\mathbf 1[i=x_t]\log q_{t,i}
      =-\log P_\theta(x_t\mid c,x_{<t}).
$$

对一段包含 $n$ 个目标词元的文本，给定上下文 $c$ 后，按概率的链式法则分解这段文本出现的概率。取对数后，乘积变为求和。

$$
\begin{aligned}
P_\theta(x_{1:n}\mid c)&=\prod_{t=1}^n P_\theta(x_t\mid c,x_{<t}),\\
-\log P_\theta(x_{1:n}\mid c)&=\sum_{t=1}^n\ell_t,\qquad
\bar \ell=\frac1n\sum_{t=1}^n\ell_t.
\end{aligned}
$$

因此，当所有目标位置都参与计算时，逐词元交叉熵之和等于整段文本的条件负对数似然。再除以 $n$，得到每个目标词元的平均损失 $\bar\ell$。固定训练集、所有目标等权时，除以目标总数不改变最优解。实际计算直接累加对数概率，避免连乘许多小概率造成数值下溢。

## 5. 两个词元的似然与标签移位

设教学词表为 `["apple", "banana", "orange"]`。单独给定一个起始输入 $c$，由它预测 `apple`，再由 $c$ 和 `apple` 共同预测 `banana`。这里只计算两个目标，不计结束标记。

| 已知输入 | 按词表顺序的预测概率 | 目标 | 交叉熵 |
|---|---|---|---:|
| 起始输入 | $(0.7,0.2,0.1)$ | `apple` | $-\log 0.7\approx 0.3567$ |
| 起始输入、`apple` | $(0.1,0.6,0.3)$ | `banana` | $-\log 0.6\approx 0.5108$ |

给定 $c$，接下来两个词元依次为 `apple`、`banana` 的概率是 $0.7\times0.6=0.42$。这两个词元之后仍可以有其他内容。对于词表里有结束标记的模型，若还要求回答在此结束，就要再乘上此时生成结束标记的条件概率。对表中两个目标，先算负对数似然再除以 2，与逐项求均值的结果相同。

$$
\bar\ell=-\tfrac12\log(0.42)\approx0.4338.
$$

如果只输入 `[apple, banana]`，并让前一位置的输出预测后一位置的标签，那么 `apple` 就成了已知条件，移位后只剩 `banana` 一个目标。若仍按表中第二行的概率预测，损失就是 $0.5108$。实际模型去掉起始输入后，给出的概率也可能变化。

## 6. Softmax 归一化与各类别的梯度

接着看上表的第二行。假设三个候选的原始分数取指数后是 1、6、3，那么 `banana` 占了其中的 6 份，概率是 $6/10$。现在只把 `orange` 的那一项从 3 提高到 6，`banana` 仍然占 6 份，总数却变成了 13。它的概率降到 $6/13$，损失随之增大。其他候选正是通过这个分母影响了损失。

设模型在某一位置输出的原始分数为 $z\in\mathbb R^V$，目标索引为 $k$。把 softmax 展开可得

$$
\begin{aligned}
\ell&=-\log\frac{\exp z_k}{\sum_j\exp z_j}
     =-z_k+\log\sum_j\exp z_j,\\
\frac{\partial\ell}{\partial z_i}
    &=-\mathbf 1[i=k]+\frac{\exp z_i}{\sum_j\exp z_j}
     =q_i-\mathbf 1[i=k].
\end{aligned}
$$

所有词元都参与了 softmax 的归一化。第二步预测 `banana` 时，三个分数的梯度依次为 $(0.1,-0.4,0.3)$。若直接对这三个分数做一步梯度下降，目标分数会上升，两个非目标分数都会下降。网络训练更新的是共享参数，其他位置的梯度也会参与计算。

[PyTorch 的 CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 在类别索引、无标签平滑的情形下，等价于先做 `LogSoftmax` 再做 `NLLLoss`。输入应为原始分数。手工先做一次 softmax 再传入，损失函数会把概率当作分数重新归一化。

下面的 PyTorch 示例可以独立运行。两行分别对应上表中的两个预测位置，三列对应三个候选词元。为了复现表中的分布，用 $\log q$ 构造一组 logits，因为 $\operatorname{softmax}(\log q)=q$。

```python
import torch
import torch.nn.functional as F

q = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
logits = q.log().requires_grad_()  # [2, 3]
targets = torch.tensor([0, 1])    # apple、banana 的 ID
losses = F.cross_entropy(logits, targets, reduction="none")
print(losses.detach())         # tensor([0.3567, 0.5108])
print(losses.mean().detach())  # tensor(0.4338)

losses.sum().backward()
print(logits.grad[1])          # tensor([ 0.1000, -0.4000,  0.3000])
```

这里对两个位置的损失之和求导，因此每一行的梯度都与单个位置的推导一致。改用 `losses.mean().backward()` 时，每项梯度还要除以有效目标数 2。

## 7. 按词元平均与按样本平均

假设两条记录分别有 2 和 8 个有效目标，平均损失分别为 1 和 2。按词元统一平均得到 $(2\times1+8\times2)/10=1.8$，先在每条记录内部取平均，再对两条记录平均得到 $(1+2)/2=1.5$。后者使两条记录的总权重相同，短记录里每个词元的权重就更高。更换分词器也会改变预测单位，直接比较两种分词下的每词元损失容易误判。

在固定数据、分词方式和归约规则下，交叉熵下降意味着观测目标的平均对数概率提高，得分最高的候选却可能始终没变。多轮对话中还要根据消息来源选择哪些目标参与平均，具体可对照 [LLM 训练与对齐](../../20_Areas%20(应用领域)/NLP%20(自然语言处理)/1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md) 中的标签移位与损失掩码。
