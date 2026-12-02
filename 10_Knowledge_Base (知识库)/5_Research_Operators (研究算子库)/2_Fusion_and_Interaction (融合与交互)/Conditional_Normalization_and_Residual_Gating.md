---
type: operator-note
aliases:
  - 条件归一化与残差门控
  - adaLN-Zero
tags: [research-operator, transformer, normalization]
status: in-progress
---

# 条件归一化与残差门控

假设两个样本恰好具有相似的局部特征，但它们处在不同噪声阶段，或者目标类别不同。可以让它们继续共享同一套注意力或 MLP 权重，同时由各自的条件向量决定**分支该读取怎样的特征，以及分支结果有多少应当写回主路径**。这两次操作分别对应归一化后的缩放与平移、残差相加前的门控。

## 插在哪里，张量需要满足什么条件

考虑一个输入输出同形的残差分支 $F$，例如对 token 网格做自注意力。特征 $X$ 的布局为 $[B,T,D]$，每个样本的全局条件 $c$ 为 $[B,E]$。将条件投影为三份 $[B,D]$ 的张量 $b,s,g$ 后：

$$
U=(1+s[:,\mathrm{None},:])\odot\operatorname{LN}(X)+b[:,\mathrm{None},:],
\qquad X'=X+g[:,\mathrm{None},:]\odot F(U).
$$

**公式解释：** LayerNorm 对每个 token 的 $D$ 个通道做标准化。条件生成的 $b,s$ 决定分支输入的平移和相对增益，$g$ 倍乘分支的**输出**。每个样本都有自己的三组数，同一样本内所有位置共享它们。该写法保留 $[B,T,D]$ 接口，可以直接嵌入等宽残差栈；若 $F$ 改变通道数或网格，需要同步设计主路径投影和门的输出尺寸。

## 一个可以迁移的单分支

```python
# 简化改写。branch 接收并返回 [B,T,D]，cond 的维数可以独立于 D。
from torch import nn


class ConditionedResidual(nn.Module):
    def __init__(self, width, cond_width, branch):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.branch = branch
        self.affine = nn.Sequential(nn.SiLU(), nn.Linear(cond_width, 3 * width))
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self, x, cond):
        shift, scale, gate = self.affine(cond).chunk(3, dim=-1)
        u = self.norm(x) * (1 + scale[:, None, :]) + shift[:, None, :]
        return x + gate[:, None, :] * self.branch(u)
```

- **初始化时的约定。** $s=0$ 对应单位增益，$b=0$ 对应零平移。$g=0$ 时整个分支增量为零，因此模块初始化为恒等映射。保留 $F$ 的常规初始化，在上游梯度到达时，门可以从 $F(U)$ 得到学习信号；当门打开，分支参数也能接到梯度。如果外面还包着零初始化预测头，梯度传入这个模块的时间也会相应改变。
- **广播跟布局走。** 在 $[B,T,D]$ 上使用 $[B,1,D]$。若特征是 $[B,C,H,W]$，调制参数通常整理为 $[B,C,1,1]$，归一化层的通道或分组定义也需一同调整。用两个条件不同的样本、设 $B\ne T$ 来检查广播，可较早发现按 token 错配条件的情况。
- **门的取值表达的是更新量。** 线性输出允许负值和大于 1 的值；若改为 sigmoid，零偏置会给 $0.5$，此时分支已经参与主路径。若任务需要从恒等映射出发，应单独验证门及整个模块在初始化时的实际输出。

## DiT 在哪里用了它

`DiT.forward` 先把同维的时间步嵌入与类别嵌入相加，再把同一个条件向量传给各层。每个 `DiTBlock` 各用一个 `Linear(D,6D)`，一次生成注意力与 MLP 两套 shift、scale、gate，串联使用上述模式，所以 MLP 读到的是已经经过注意力更新的特征。最后的 `FinalLayer` 仅在读出投影前使用 shift 和 scale，直接产生输出，无需残差门。训练用的时间、类别以全局向量给定，因此每个 token 可以共享同一函数；位置间的差别仍来自各位置已有的特征，以及自注意力对其他位置的读取。[条件向量的合成与传递](https://github.com/facebookresearch/DiT/blob/main/models.py#L240-L247) · [DiTBlock 与 FinalLayer](https://github.com/facebookresearch/DiT/blob/main/models.py#L101-L142) · [零初始化](https://github.com/facebookresearch/DiT/blob/main/models.py#L207-L216) · [[DiT_paper_notes]] · [[DiT_code_notes]]

## 换到自己的模型时怎样选

| 条件或接口 | 可选写法 | 保留的信息与代价 |
|---|---|---|
| 一个类别、时间步或全局风格，注入等宽残差层 | 每样本每通道生成 shift、scale，按需加 gate | 条件投影的输出大小不随 token 数增长，调制本身需访问全部特征 |
| 希望每个空间位置自行选择相关条件词 | 保留条件序列，加入 cross-attention | 能建立查询位置到条件 token 的权重，需要为这些位置配对付出计算 |
| 已有一张与图像位置对齐的条件图 | 生成逐位置调制参数，先对齐空间网格 | 保留条件的空间变化，参数张量随空间大小增长 |
| 只需控制共享残差分支整体强弱 | 使用逐层标量门或固定可学习通道门 | 参数少，无法表达逐样本的条件差异 |
