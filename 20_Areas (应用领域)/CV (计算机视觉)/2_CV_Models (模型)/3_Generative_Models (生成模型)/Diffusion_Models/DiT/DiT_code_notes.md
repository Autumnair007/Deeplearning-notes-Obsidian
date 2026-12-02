# DiT 源码学习笔记：用条件 Transformer 预测潜空间噪声

给 DiT 一张加过噪的潜特征图、一个时间步和一个类别，它在潜图每个位置都输出一组去噪所需的数值。最值得读的是这个接口怎样做到两件事：图像块之间通过普通自注意力交换信息，而时间与类别通过每一层的归一化与残差门控制这种交换。采样器反复调用这个单步预测器，最后才由 VAE 把潜变量解码成 RGB 图像。

- [ICCV 2023 论文](https://openaccess.thecvf.com/content/ICCV2023/html/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.html) · [作者仓库 facebookresearch/DiT](https://github.com/facebookresearch/DiT) · [[DiT_Translation]] · [[DiT_paper_notes]]
- 从 [models.py](https://github.com/facebookresearch/DiT/blob/main/models.py#L233-L248) 的 `DiT.forward` 开始。输入、条件、各层和输出的调用顺序都在这里。
- 要看一次训练的监督从哪里来，读 [train.py](https://github.com/facebookresearch/DiT/blob/main/train.py#L198-L209)、[diffusion/__init__.py](https://github.com/facebookresearch/DiT/blob/main/diffusion/__init__.py#L10-L46) 和 [diffusion/gaussian_diffusion.py](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L715-L783)。要看预测怎样变成图像，读 [sample.py](https://github.com/facebookresearch/DiT/blob/main/sample.py#L49-L65)。

## 1. 先沿一个样本走一遍

以 $256\times256$ 的类别条件生成和 DiT-XL/2 为例。下文 $B$ 是样本数，$C$ 是潜图通道数，$H,W$ 是潜图高宽，$p$ 是潜空间 patch 的边长，$T$ 是 token 数，$D$ 是隐藏宽度。小写 $t$ 始终指扩散时间步。源码注释中的 `N` 有时表示 batch，本文统一写 $B$。

```mermaid
flowchart TD
    A["RGB 图像 B×3×256×256"] --> E["固定 VAE 编码、从后验采样并缩放"]
    E --> Z["干净潜图 z₀，B×4×32×32"]
    Z --> Q["抽 t 和高斯噪声 ε，合成 zₜ"]
    Q --> P["PatchEmbed + 二维位置编码，B×256×1152"]
    Y["时间步嵌入 + 类别嵌入，B×1152"] --> K["28 个 DiTBlock，各自生成调制参数"]
    P --> K
    K --> H["FinalLayer 为每个 token 输出 2×2×8 个数"]
    Y --> H
    H --> U["unpatchify，B×8×32×32"]
    U --> N["前 4 通道：预测噪声"]
    U --> V["后 4 通道：预测对数方差的插值参数"]
```

读图时可以从两端检查。训练端，`vae.encode(x).latent_dist.sample().mul_(0.18215)` 在 `torch.no_grad()` 内执行，再用 `torch.randint` 为每个样本取一个 $t$。采样端，起点是随机潜图；每个反向步骤把当前潜图送入 DiT，根据返回值计算下一张潜图。循环结束后才用 `vae.decode(samples / 0.18215)` 解码。这个常数与此处的预训练 VAE 配套，换 VAE 时应查新模型的潜空间缩放约定。[训练入口](https://github.com/facebookresearch/DiT/blob/main/train.py#L198-L207) · [采样入口](https://github.com/facebookresearch/DiT/blob/main/sample.py#L32-L65)

论文第 3.2 节比较了 in-context、cross-attention、adaLN、adaLN-Zero 四种设计，图 3 画出了三种条件路径。作者说明原始模型在 JAX/TPU 上训练，公开的 PyTorch 权重从 JAX 转换而来。这份实现为每一层实例化 `DiTBlock`，具体实现最后一种。因而沿源码看到的都是**图像 token 之间的 self-attention，以及条件向量生成的调制参数**。其余三种设计的对照见 [[DiT_paper_notes]]。[作者的版本说明](https://github.com/facebookresearch/DiT/blob/main/README.md#differences-from-jax)

## 2. PatchEmbed：一块潜图如何变成一个 token

```python
# models.py，节选自 DiT.__init__ 和 DiT.forward
self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
# ...
x = self.x_embedder(x) + self.pos_embed
```

这里的 `PatchEmbed` 导自 timm。DiT 的依赖清单没有固定 timm 版本。下文展开其内部操作时，以可查的 v0.6.12 为对照；DiT 自身的参数和调用均取自作者仓库。[models.py](https://github.com/facebookresearch/DiT/blob/main/models.py#L149-L175) · [environment.yml](https://github.com/facebookresearch/DiT/blob/main/environment.yml) · [timm 的 PatchEmbed](https://github.com/huggingface/pytorch-image-models/blob/v0.6.12/timm/models/layers/patch_embed.py#L15-L48)

1. 用 `Conv2d(C, D, kernel_size=p, stride=p)` 做不重叠的分块投影。对 XL/2 来说，一个 $2\times2$ 区域里有 $2\times2\times4=16$ 个数，每个输出通道有一组独立的 16 个权重和一个偏置。每个块用同一套投影，$[B,4,32,32]\to[B,1152,16,16]$。
2. `flatten(2)` 从空间维开始合并，先遍历一行的各列；`transpose(1, 2)` 把特征维移到末尾。所得 $[B,256,1152]$ 中，第 $16i+j$ 个 token 对应潜图第 $i$ 行、第 $j$ 列的块。把步长改成 1 会引入重叠，后面的原样拼块就不再适用。
3. 加入形状为 $[1,256,1152]$ 的固定二维正余弦位置编码，同一位置在整个 batch 共享一个向量。作者用网格的两个坐标分别生成一维频率特征再拼接，注册为 `requires_grad=False` 的参数。空间位置信息加给每个 token；扩散步 $t$ 属于整个样本，在下一节走另一条路径。[初始化与网格编码](https://github.com/facebookresearch/DiT/blob/main/models.py#L182-L198) · [两个坐标轴的编码](https://github.com/facebookresearch/DiT/blob/main/models.py#L274-L321)

**为什么改 patch 大小就能改计算量？** 同样是 $32\times32$ 潜图，$p=4$ 时 $T=64$，$p=2$ 时 $T=256$。在隐藏宽度不变时，block 内的 QKV 投影、输出投影和 MLP 处理的位置数都变为原来的 4 倍；全局注意力里的位置配对数则从 $64^2$ 增至 $256^2$，为原来的 16 倍。整个 block 的实际增幅取决于线性部分与注意力乘法各占多少。编码和输出投影的尺寸会随 $p$ 改变，但主体各层的 $D\times D$ 权重可以保持相同规格。

## 3. 条件怎样进入模型：时间是频率向量，空类别也有参数

```python
# models.py，DiT.forward
t = self.t_embedder(t)
y = self.y_embedder(y, self.training)
c = t + y
```

**时间。** `TimestepEmbedder` 接受 $[B]$。默认先取 128 个对数间隔的频率，`t[:, None] * freqs[None]` 通过 $[B,1]\times[1,128]$ 的广播，让每个时间步与每个频率相乘。在末维拼接 `cos` 和 `sin` 得 $[B,256]$，再过 `Linear(256,D) → SiLU → Linear(D,D)`。模型能用不同时间尺度上的振荡信号区分去噪阶段。位置编码与它都用正余弦，但一者随空间位置变化，这里随样本的时间步变化。[TimestepEmbedder](https://github.com/facebookresearch/DiT/blob/main/models.py#L27-L64)

**类别。** `LabelEmbedder` 输入 $[B]$ 的整数类别索引。启用默认类别丢弃率 0.1 时，1000 类会建 1001 行嵌入表。训练时 `torch.where(drop_ids, self.num_classes, labels)` 按样本把部分类别换成索引 1000，查到的是额外可学习的一行。这个样本仍然有时间条件、潜图和噪声监督。推理中 `model.eval()` 关闭随机替换，采样代码显式拼入空类索引以计算无条件预测。迁移时，空类索引应等于真实类别数，并确实为它分配一行；把类别向量直接清零会改变训练和采样的接口。[LabelEmbedder](https://github.com/facebookresearch/DiT/blob/main/models.py#L67-L94) · [采样时的标签](https://github.com/facebookresearch/DiT/blob/main/sample.py#L49-L59)

两路都投影到 $[B,D]$ 后可以逐元素相加。每个 block 收到相同的 $c$，但各自持有独立的 `Linear(D,6D)`，所以第 1 层和第 28 层能对同一条件作出不同响应。该接口适合一个时间和一个全局类别；若条件是一串词，且希望不同图像位置选择不同词，需要保留词序列及其位置到词的交互，例如论文讨论的 cross-attention。

## 4. 读透一个 DiTBlock

### 4.1 在分支之前改变输入，在分支之后控制更新量

```python
# models.py，modulate 与 DiTBlock.forward 中的关键计算
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
```

[modulate](https://github.com/facebookresearch/DiT/blob/main/models.py#L19-L20) · [DiTBlock](https://github.com/facebookresearch/DiT/blob/main/models.py#L101-L122)

- **先定标。** `LayerNorm(D, elementwise_affine=False, eps=1e-6)` 在每个 token 自己的 $D$ 个通道上计算均值和方差。这个接口把可学习的缩放和平移交给条件分支。归一化后，$v\mapsto(1+s)v+b$，其中有效增益是 $1+s$。举例，某通道 $v=2,s=-0.25,b=0.25$，调制后为 $2\times0.75+0.25=1.75$。该样本其他位置的同一通道也使用 $0.75$ 和 $0.25$。
- **再分组。** `SiLU(c) → Linear(D,6D)` 一次产生 $[B,6D]$；`chunk(6, dim=1)` 切出六个 $[B,D]$ 视图。前后三组分别服务于注意力和 MLP，依次为 shift、scale、gate。各自 `unsqueeze(1)` 后成为 $[B,1,D]$，恰好沿 $T$ 个位置广播；$B$ 个样本仍有各自的参数。省去中间的单例轴可能报错，甚至在 $B=T$ 时静默地把条件按位置对齐。
- **最后开门。** 给分支输出 $F$ 乘 $g$ 再加回残差流。门是 $D$ 个实数，没有 sigmoid 约束，能衰减、放大或反转某通道的更新。与前面的 scale 功能不同：scale 改变计算 $F$ 所看到的输入，gate 决定计算完成后向主路径写入多少。第二行更新后的 $x$ 才是下一个 MLP 分支的输入。

### 4.2 自注意力里谁和谁交互

作者调用 timm 的 `Attention(D, num_heads=h, qkv_bias=True)`。令 $u$ 表示归一化并调制过的图像 token。下面是对 timm v0.6.12 前向的形状展开：

| 操作 | XL/2 的张量形状（省略 batch） | 数据含义 |
|---|---|---|
| 对每个 token 做 QKV 联合投影 | $[256,1152]\to[256,3456]$ | 一个线性层产生三组投影参数的输出 |
| 拆 Q、K、V 并分头 | 各 $[16,256,72]$ | 16 个头，每个头每个位置各自持有 72 维向量 |
| $QK^\top/\sqrt{72}$，沿末维 softmax | $[16,256,256]$ | 每个头、每个查询位置都对 256 个键位置归一化 |
| 注意力权重乘 $V$，合并头，输出投影 | $[16,256,72]\to[256,1152]$ | 把各位置的 value 加权写回查询所在的位置 |

在实现中，联合投影先按三组投影和注意力头拆成 $[B,T,3,h,D/h]$，再用 `permute(2,0,3,1,4)` 变为 $[3,B,h,T,D/h]$。`unbind(0)` 移去大小为 3 的轴，得到三个独立视图。此时 `k.transpose(-2,-1)` 只交换位置和头内特征两轴，乘法在头内特征上求和，保留查询位置与键位置两轴。这里的 $Q,K,V$ 都来自同一个 $u$。条件会通过调制 $u$ 影响注意力权重和 value，但序列中始终是 256 个图像块。点式 MLP 随后在每个位置独立做 $D\to4D\to D$ 及近似 GELU，跨位置汇集发生在注意力中。迁移时，可以保留现成的注意力实现，把条件接到输入的归一化和输出的残差更新两处。拆头要求 $D$ 能被头数整除。[DiT 的构造参数](https://github.com/facebookresearch/DiT/blob/main/models.py#L101-L116) · [timm 对应的 QKV、softmax 与合头](https://github.com/huggingface/pytorch-image-models/blob/v0.6.12/timm/models/vision_transformer.py#L202-L227)

### 4.3 为什么叫 Zero，为什么它还能学

`initialize_weights` 先初始化普通线性层，再把**每个 block 调制末层**的权重、偏置设为零。因此初始时两组 shift、scale、gate 均为零。此时调制函数给出的仍是归一化特征，而分支乘上零门，于是对任意 $x,c$ 有 $\operatorname{DiTBlock}(x,c)=x$。注意力与 MLP 自身的权重保留正常初始化。最终读出层另外把调制末层和输出投影清零，所以初始化时**每个 block 的输出等于输入，整个预测器的输出却全为零**。[initialize_weights](https://github.com/facebookresearch/DiT/blob/main/models.py#L182-L216)

看梯度时，把门控写成 $x+gF(x)$。只要上游已有梯度，$g=0$ 会挡住此分支对 $F$ 的参数梯度，但关于 $g$ 的导数里仍有 $F(x)$。原模型还多了一层零输出投影，第一次反传时，上游特征梯度先被这层零权重挡住，输出投影本身可以先更新；随后门有机会打开，再让分支参数接到梯度。这是从计算图推得的初始行为，实际各参数收到的具体梯度还取决于当前样本和损失。把整个 $F$ 也清零会改变这条学习路径。迁移时可先固定随机输入，检查初始 block 是否逐元素等于输入，再检查外部预测头是否具有任务需要的初始输出。通用写法见 [[Conditional_Normalization_and_Residual_Gating]]。

## 5. 从 token 回到潜图：先预测块内值，再把轴摆对

`FinalLayer` 单独从 $c$ 生成两份 $[B,D]$ 参数，调制最终 LayerNorm 后做线性投影。每个 token 输出 $p^2C_{out}$ 个数。默认学习方差时 $C_{out}=2C$，上例每个 token 恰好输出 $2\times2\times8=32$ 个数。这些数依次编码**块内行、块内列、输出通道**。随后才还原空间。[FinalLayer](https://github.com/facebookresearch/DiT/blob/main/models.py#L125-L142)

```python
# models.py，DiT.unpatchify
x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
x = torch.einsum('nhwpqc->nchpwq', x)
imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
```

源码中的 `n,h,w,p,q,c` 分别是 batch、块行、块列、块内行、块内列、输出通道。`einsum` 中每个字母都出现于输入和输出各一次，因此它仅重排轴。将块行放到块内行旁边、块列放到块内列旁边后，最后一次 reshape 才能把它们拼成图像行列。源码注释 `imgs: (N, H, W, C)` 与实现有出入；实际返回 $[B,C_{out},H,W]$，扩散代码也按第 1 维拆通道。[unpatchify](https://github.com/facebookresearch/DiT/blob/main/models.py#L218-L231)

手算一次最容易记住排列。设只有一个输出通道，左、右两个相邻 token 各预测一个 $2\times2$ 块：左块的展平值为 `[0,1,2,3]`，右块为 `[4,5,6,7]`。拼好后两行是 `[0,1,4,5]`、`[2,3,6,7]`。若直接把八个数 reshape 为两行，自然得到 `[0,1,2,3]`、`[4,5,6,7]`，尺寸完全相同，位置却错了。官方函数用 $h=w=\lfloor\sqrt{T}\rfloor$ 并断言 $hw=T$。它会把 token 一律解释为方形网格；即使一个长方形网格碰巧也有完全平方数个 token，断言也无法发现位置被错排。

**可迁移写法。** 自己的密集预测器如果支持长方形，编码时就保存实际网格 $(h,w)$。设输出序列只含 patch，且投影按块内行、块内列、通道展平，则可以按以下方式实现；重叠 patch 还需要单独定义重合区域的合并规则。

```python
# 可复用改写，支持长方形网格和长方形 patch
def unpack_patch_predictions(tokens, grid_hw, patch_hw, channels):
    batch, count, width = tokens.shape
    rows, cols = grid_hw
    ph, pw = patch_hw
    assert count == rows * cols and width == ph * pw * channels
    tiles = tokens.reshape(batch, rows, cols, ph, pw, channels)
    image = tiles.permute(0, 5, 1, 3, 2, 4)
    return image.reshape(batch, channels, rows * ph, cols * pw)
```

若每个 token 只需一个空间特征，就可以直接恢复块网格；若块内各位置需要独立输出，则要有上面这个读出投影。两种操作及其空间分辨率见 [[Feature_Extraction#13.3 序列恢复]]。

## 6. 一张八通道输出怎样受到监督

扩散配置的默认选择是 `EPSILON`、`LEARNED_RANGE` 和 `MSE`。最后这个枚举名容易让人漏读代码里的方差项。沿 `training_losses` 可以看到完整的两条梯度路径。[扩散配置](https://github.com/facebookresearch/DiT/blob/main/diffusion/__init__.py#L10-L46) · [training_losses](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L715-L783)

1. **构造噪声目标。** `randn_like(z0)` 得到与潜图同形的 $\epsilon$。依照 $z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\,\epsilon$ 合成带噪输入。代码用从 0 开始的时间索引，`t=0` 已执行第一步加噪，干净潜图单独存于 `x_start`。调度表按每个样本的 $t$ 取系数，然后在该样本的所有通道和空间位置上使用同一系数。前 $C$ 个通道预测此次实际抽到的 $\epsilon$，对其逐元素算平方误差，先平均非 batch 维，最后训练脚本再对 batch 求平均。[q_sample](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L215-L230)
2. **把后 $C$ 个通道解释为方差。** 记该头输出为 $v$，`frac=(v+1)/2`。采样器计算 $\log\sigma^2=(1-\mathrm{frac})\log\tilde\beta_{t,\mathrm{clipped}}+\mathrm{frac}\log\beta_t$，两个端点分别来自按时间步截取的后验对数方差表与前向噪声对数方差表。$v=-1,1$ 分别选中两个端点，$v=0$ 选两者对数的中点。源码此处没有对 $v$ 做截断，因此“插值范围”描述的是参数化的两个参考端点。每个潜位置、每个通道独立给一个数，足以表达论文中的对角协方差。[p_mean_variance](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L277-L293)
3. **分开监督两种预测。** 沿通道 `split(model_output, C, dim=1)`；算变分项时，把噪声头的 `detach()` 与仍在计算图中的方差头重新拼起来。噪声预测提供计算反向均值所需的数值，变分项只沿方差输出这条路回传；共享主干仍会收到该路梯度。对代码中的 $t>0$，变分项比较已知后验和预测分布的 KL，对 $t=0$ 用离散化高斯负对数似然。这里的 `decoder_nll` 评价反向链最后一步给干净潜图赋予的似然，计算时没有调用 VAE 的 RGB 解码器。缺省返回的总损失是 `mse + vb`。[两头的拆分与 detach](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L747-L783) · [变分项的时间分支](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L682-L713)

采样时没有真实噪声作为目标。程序由预测噪声和当前潜图反推出干净潜图估计，再通过后验公式得到反向均值；预测方差控制该反向步骤的随机扰动，最后一步不再加新噪声。因此网络的两份同形输出分别回答“往哪里走”和“这一步还允许多少随机性”。[反向均值](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L310-L339) · [单步采样](https://github.com/facebookresearch/DiT/blob/main/diffusion/gaussian_diffusion.py#L376-L417)

## 7. CFG：沿 batch 做配对，沿通道决定引导范围

想测的是“同一张带噪潜图，给类别和给空类别时有什么差异”。`sample.py` 按顺序拼好真实标签、空标签。每次调用 `forward_with_cfg` 时，又取输入 batch 的前半并复制一次，让两组前向看到完全相同的当前潜图。若有 $B$ 张待生成图像，这一次 DiT 同时算 $2B$ 个预测，前后两组时间步也须逐样本对应。[构造双 batch](https://github.com/facebookresearch/DiT/blob/main/sample.py#L49-L65) · [forward_with_cfg](https://github.com/facebookresearch/DiT/blob/main/models.py#L250-L266)

```python
# models.py，forward_with_cfg 中实际启用的切片
eps, rest = model_out[:, :3], model_out[:, 3:]
cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
eps = torch.cat([half_eps, half_eps], dim=0)
return torch.cat([eps, rest], dim=1)
```

沿 batch 轴分出有条件、无条件结果后作线性外推。如果某位置某通道的无条件预测为 $0.2$，有条件预测为 $0.5$，$s=2$ 给出 $0.2+2(0.5-0.2)=0.8$。$s=1$ 刚好得到原有条件预测。把引导结果沿 batch 轴复制，才能与双 batch 的其余通道在通道轴拼回；最终采样脚本只保留 batch 的前一半。

**复现作者采样时特别要留意通道。** 论文以整个噪声向量写 CFG。作者实现注释说明，为精确复现，默认仅引导前三个通道。默认四通道潜图搭配学习方差时，`rest` 包含**第 4 个噪声通道和全部 4 个方差通道**，保持各条件分支各自的原始预测。这里的前三个通道是 VAE 潜通道，与 RGB 没有一一对应。源码注释给出了对全部噪声通道作引导的另一种切法 `model_out[:, :self.in_channels]`。迁移时应先写明输出头的通道语义与次序，再选择引导切片。

## 回看源码时记住哪几个接口

| 下次自己遇到的问题 | 可借用的写法 | 入口 |
|---|---|---|
| 整张图有一个连续条件和一个离散条件，怎样注入每一层？ | 两个编码器先投到 $D$ 维，每层单独回归归一化参数和残差门，沿 token 维广播 | `TimestepEmbedder`、`LabelEmbedder`、`DiTBlock`，见 [[Conditional_Normalization_and_Residual_Gating]] |
| 如何从 Transformer 得到与输入一样大的稠密预测？ | 每个 token 预测块内每个位置的值，显式交换块网格轴和块内轴 | `FinalLayer`、`unpatchify`，见 [[Feature_Extraction#13.3 序列恢复]] |
| 共享主干有两个相关预测目标，怎样让辅助项只直接训练一个头？ | 保留另一个头的数值供计算，在构造该损失的局部位置切断其梯度 | `GaussianDiffusion.training_losses` 的 `frozen_out` |
| 如何一次调用比较有条件与无条件结果？ | 对齐潜图和时间步，把两组条件沿 batch 堆叠，再按输出头的语义外推 | `DiT.forward_with_cfg` |
