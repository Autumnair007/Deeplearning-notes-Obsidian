---
type: concept-note
tags: [nlp, language-model, transformer, tokenizer, self-attention, cache]
status: in-progress
aliases:
  - 大语言模型基础与推理机制
  - LLM Foundations and Inference
---

# 大语言模型基础与推理机制

[自然语言处理](../../_NLP_Hub.md) · [Transformer](../../../../10_Knowledge_Base%20(知识库)/4_DL_Models_And_Mechanisms%20(模型与机制)/Transformer/transformer_notes.md) · [下一篇 · LLM 训练与对齐](2_LLM_Training_and_Alignment.md)

输入「7 + 5 等于多少？只写数字。」后，屏幕上出现了 `12`。模型处理文字的基本单位叫**词元**（token）。有的分词器会把 `12` 当成一个词元，有的会把它拆成 `1` 和 `2`。因此，只看屏幕上的两个字符，还不知道模型生成它们用了几步。

下面以常见的自回归大语言模型（large language model，LLM）为例，沿着这条短回答追踪一次生成。

## 1. 自回归语言建模与输入编码

### 1.1 下一词元预测与序列概率

假设 `1` 和 `2` 是两个词元。模型读完题目，先选出 `1`。接下来它读到的是“题目加上刚写出的 `1`”，这时再预测 `2`。看到完整的 `12` 后，它还要决定是否结束。这种把刚生成的内容接回输入、继续预测下一个词元的方式，叫作**自回归生成**（autoregressive generation）。

用 `[U, Q, A]` 简写提示，三个位置依次代表用户标记、整道问题和助手起始标记。假设模型给出以下概率。

| 模型已经读到的内容 | 下一个要预测的词元 | 模型给它的概率 |
|---|---|---:|
| `U, Q, A` | `1` | 0.50 |
| `U, Q, A, 1` | `2` | 0.80 |
| `U, Q, A, 1, 2` | `END`（结束标记） | 0.90 |

依次写出 `1`、`2` 并在这里结束，模型给这整段序列的概率就是 $0.50\times0.80\times0.90=0.36$。第二行的 0.80 以第一步已经写出 `1` 为条件。若第一步写成 `9`，第二步的概率就得重新算。

把提示记为 $x$，回答记为 $y=(y_1,\ldots,y_M)$，其中包含结束标记。$y_{<k}$ 表示写第 $k$ 个词元前已经写出的内容。每一行都由同一个模型计算，$\theta$ 代表它的参数。按概率的链式法则，整条回答的概率为

$$
p_\theta(y\mid x)=\prod_{k=1}^{M}p_\theta(y_k\mid x,y_{<k}).
$$

乘积符号 $\prod$ 对应上表中的逐行相乘。这里不要求相邻词元独立。第 4 节会讨论解码规则怎样改变实际抽样概率。

### 1.2 对话模板、特殊词元与分词

对话接口接收带角色的消息列表，模型接收的却是一串词元 ID。**对话模板**（chat template）按训练时的约定排列角色、正文、换行和消息边界，再由分词器（tokenizer）把结果编码成整数。模板中的特殊词元可用来标记序列开始（BOS）、序列结束（EOS）或一轮发言结束等边界。相同的文字接在用户发言中间和助手起始标记之后，对应着不同的续写任务。

本节与第 5 节的 Transformers 代码分别演示输入编码和生成，使用 v4.57.1 的接口。假定已加载同一检查点的 `tokenizer` 与 `model`，模型采用纯解码器架构，支持该对话模板并部署在单一设备上。先打印模板生成的文本，再逐项对照 ID 和词元。

```python
messages = [{"role": "user", "content": "7 + 5 等于多少？只写数字。"}]
opts = dict(add_generation_prompt=True)
rendered = tokenizer.apply_chat_template(messages, tokenize=False, **opts)
print(repr(rendered))  # 显示换行和角色边界
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, return_dict=True, return_tensors="pt",
    tokenizer_kwargs={"return_token_type_ids": False}, **opts
)
ids = inputs["input_ids"][0].tolist()
print(list(zip(ids, tokenizer.convert_ids_to_tokens(ids))))
assert ids == tokenizer(rendered, add_special_tokens=False)["input_ids"]
```

这里按 Llama 的输入接口关闭了 `token_type_ids`。有些通用分词器会额外返回这组分段标记，若把整份字典传给不接收该字段的 `model.generate`，生成可能在校验参数时就失败。比较 `inputs.keys()` 与模型接受的输入字段，能把这类错误和对话模板本身的问题区分开。

`add_generation_prompt=True` 提醒模板在需要时补上助手起始标记，有些模板不需要这个标记。模板已经安排好特殊词元，若先取文本再分词，通常要像断言中那样关闭额外的特殊词元插入，避免重复添加 BOS 等标记。参见[对话模板文档](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)和 [`apply_chat_template` 的调用路径](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/tokenization_utils_base.py#L1665-L1690)。

词元的边界由分词算法和词表共同决定。以[字节对编码（byte pair encoding，BPE）](https://arxiv.org/abs/1508.07909)为例，训练分词器时从较小的符号开始，反复统计相邻符号对，合并其中出现最频繁的一对。编码新文本时，按已经学到的优先级合并。假设教学语料里有三条独立的数字串 `12`、`12`、`13`，起初每个数字都是一个符号，且允许在串内合并。相邻对 `(1, 2)` 出现两次，`(1, 3)` 只出现一次。若只学一条合并规则，编码 `1213` 就会得到 `[12, 1, 3]` 三个词元。这里写的是词元文本，它们在词表中的 ID 可以是完全不同的整数。

实际结果还取决于预切分规则、空格和词表。[初代 LLaMA 的论文第 2.1 节](https://arxiv.org/abs/2302.13971)明确说明它把数字逐位拆开，遇到无法识别的 UTF-8 字符则回退到字节。换一个模型，同一句问题占用的上下文长度就可能变化。

[文本预处理](../Text_Preprocessing(文本预处理)/text_preprocessing(文本预处理).md)里介绍了多种处理文本的方法。使用预训练模型时应沿用配套分词器和模板。自行删除标点、统一大小写，甚至去掉一个换行，都可能改变模型所见的 ID。调用工具时还可以按[模型约定](https://huggingface.co/docs/transformers/v4.57.1/en/chat_extras)传入 `tools`、助手请求和工具结果，具体消息怎样组织见 [Agent 基础原理](../../2_Agents%20(智能体)/Foundations%20(基础专题)/2_LLM_Agent_Foundations.md)。

## 2. 纯解码器 Transformer 的前向计算

### 2.1 从 ID 到上下文表示

原始 Transformer 的每个解码器块都通过交叉注意力读取编码器输出。Llama 一类**纯解码器 Transformer**（decoder-only Transformer）把提示与回答放在同一条序列中，通过因果自注意力读取前缀。以长度 $L=3$ 的提示 `[U, Q, A]` 为例，假设批大小 $B=1$、隐藏维度 $d=8$、词表大小 $V=32$。

| 计算 | 一般形状 | 例子 |
|---|---|---|
| 批量输入 `input_ids` | $[B,L]$ | $[1,3]$ |
| 从可学习的嵌入表 $E\in\mathbb R^{V\times d}$ 按 ID 取行 | $[B,L,d]$ | $[1,3,8]$ |
| 经过多层注意力、前馈网络、残差连接与归一化 | $[B,L,d]$ | $[1,3,8]$ |
| 将每个位置的隐藏状态投影到词表 | $[B,L,V]$ | $[1,3,32]$ |
| 取最后一个有效位置的分数 | $[B,V]$ | $[1,32]$ |

展开表中的一个解码器块。以 [`LlamaDecoderLayer`](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py#L268-L311) 为例，输入隐藏状态 $H$ 先经过归一化与自注意力，结果加回原输入。得到的 $H'$ 再经过另一组归一化与前馈网络，结果同样通过残差相加，

$$
\begin{aligned}
H' &= H+\operatorname{CausalAttention}(\operatorname{RMSNorm}_1(H)),\\
H_{\rm next} &= H'+\operatorname{MLP}(\operatorname{RMSNorm}_2(H')).
\end{aligned}
$$

这里的 RMSNorm 沿每个位置的隐藏维度做均方根归一化，MLP 是逐位置的前馈网络。三个隐藏状态的形状都为 $[B,L,d]$。注意力负责跨位置汇集信息，前馈网络则对每个位置独立应用相同的非线性变换。`A` 的初始嵌入在不同问题中可以一样，经过注意力层后，它的表示会随问题而改变。

堆叠多个块并做最终归一化后，位置 $i$ 的隐藏向量为 $h_i\in\mathbb R^d$。不带偏置的语言模型头用矩阵 $W_{\rm out}\in\mathbb R^{V\times d}$ 把它投影为 $V$ 个未归一化分数（logits）。沿词表维做 softmax，就得到下一词元的条件分布。用 $u_{1:i}$ 表示截至当前位置的输入，$v\in\{0,\ldots,V-1\}$ 表示候选词元 ID，则

$$
z_i=W_{\rm out}h_i,\qquad
p_\theta(u_{i+1}=v\mid u_{1:i})
=\frac{\exp(z_{i,v})}{\sum_{j=0}^{V-1}\exp(z_{i,j})}.
$$

对 `[U, Q, A]` 而言，只有 `A` 这一行已经读完全部提示。模型在训练时用这一行预测紧接着的 `1`，推理时也从这里选出首个回答词元。有些模型让输出矩阵与嵌入表共享权重。若只需要最后一行的分数，部分实现会[先切片再做词表投影](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py#L471-L473)，省去其余位置的 logits。

### 2.2 因果掩码、填充掩码与位置编码

归一化后的隐藏状态分别经过三组线性投影，得到查询、键和值。只看一个注意力头，省略批维，设 $Q,K,V_h$ 均为 $L\times d_h$ 的矩阵。$d_h$ 是每头的维度。暂不考虑填充，有

$$
O=\operatorname{softmax}_{\rm row}\left(\frac{QK^\top}{\sqrt{d_h}}+C\right)V_h,
\qquad
C=\begin{bmatrix}
0&-\infty&-\infty\\
0&0&-\infty\\
0&0&0
\end{bmatrix}.
$$

行对应发起查询的位置，列对应被读取的位置。掩码把严格上三角的分数置为负无穷，逐行 softmax 后这些位置的权重为 0。第一行只能读 `U`，最后一行能读 `U, Q, A`。对角线允许读取自身，因为 `A` 位置的目标是它后面的 `1`。即使训练时把答案也拼在后面，这一行仍然读不到目标。

批量输入常把较短的提示补齐到相同宽度。以 Transformers 中常见的二维 `attention_mask` 为例，1 表示有效词元，0 表示填充（PAD）。对于每个有效查询，模型还要屏蔽填充对应的**键所在列**。这和因果掩码共同决定可见范围，并不保证填充位置输出的整行 logits 为零。第 5 节批量生成时，取哪一行就很重要。

掩码决定能读哪些位置。位置编码进一步让注意力分数随距离变化。原始 Transformer 把位置向量加到嵌入上，[旋转位置编码 RoPE](https://arxiv.org/abs/2104.09864) 则在计算点积前，按位置旋转查询和键的各个二维分量对。设第 $i$ 个位置对应的分块旋转矩阵为 $R_i$，每对分量的转角随位置线性增加。于是

$$
(R_i q_i)^\top (R_j k_j)=q_i^\top R_i^\top R_j k_j
=q_i^\top R_{j-i}k_j.
$$

相同的一对内容向量，间距不同，点积就可能不同。在 [Llama 注意力代码](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py#L224-L246)中可以看到，旋转发生在写入缓存之前，值向量没有做这次旋转。后面复用缓存时，位置也必须匹配。

## 3. 预填充、增量解码与 KV Cache

### 3.1 首词元生成与缓存复用

第一次前向称为**预填充**（prefill）。整段输入已经确定，同一层的多个位置可以并行计算。此时最后一行 logits 就足以选出首个新词元。之后进入逐步**解码**（decode）。以下按标准的单词元增量解码跟踪缓存。

| 前向 | 送进模型的新内容 | 本层注意力打分矩阵大小（每头） | 前向后已缓存 | 本次选出 |
|---|---|---|---|---|
| Prefill | `U, Q, A` | $3\times3$ | `U, Q, A` | `1` |
| Decode 1 | `1` | $1\times4$ | `U, Q, A, 1` | `2` |
| Decode 2 | `2` | $1\times5$ | `U, Q, A, 1, 2` | `END` |

生成的序列里已经有 `END`，但缓存还没有它。只要此时停止，就无需再把它送入模型。若提示长度为 $L$、生成长度为 $M\ge1$，这条路径需要一次 prefill 和 $M-1$ 次增量前向。实际服务的首词元延迟（time to first token，TTFT）还包括排队、分词与通信等开销。

在输入末尾追加 `1` 后，因果掩码保证前三个位置读不到 `1`。在权重、位置、可见范围不变且关闭随机失活的条件下，它们在每一层的表示都不受追加影响。于是可以在各层保存已计算的键和值（KV Cache）。新查询要与全部可见的键做点积，按权重汇总值，旧查询不再参与运算。

下面用 NumPy 对照一层单头注意力的两种算法。假定已经完成投影和位置编码，只验证注意力计算。增量解码时要按**完整序列中的位置**做掩码，若对 $1\times4$ 矩阵直接套用左上对齐的下三角掩码，新位置就只能读第一列。

```python
import numpy as np

q, k, v = np.random.default_rng(7).normal(size=(3, 4, 8))

def attend(q, k, v, offset):
    scores = q @ k.T / np.sqrt(k.shape[-1])
    rows = offset + np.arange(len(q))[:, None]
    scores = np.where(np.arange(len(k)) <= rows, scores, -np.inf)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (w / w.sum(axis=-1, keepdims=True)) @ v

before = attend(q[:3], k[:3], v[:3], offset=0)
full = attend(q, k, v, offset=0)
# k、v 的前三行来自缓存，第四行来自当前输入
new = attend(q[3:], k, v, offset=3)
np.testing.assert_allclose(np.vstack([before, new]), full, atol=1e-12)
```

### 3.2 KV Cache 的显存占用与计算量

以下用 $L$ 表示当前缓存长度。设每层有 $H_{\rm kv}$ 个键值头，每头维度为 $d_h$。[动态缓存](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py#L85-L120)中的键、值各占 $[B,H_{\rm kv},L,d_h]$。若 $N$ 层采用同样的全注意力配置，每个元素用 $b$ 字节，稠密缓存的有效数据量约为

$$
\mathrm{bytes}_{\rm KV}=2NBLH_{\rm kv}d_h b.
$$

例如 $N=32,B=1,L=4096,H_{\rm kv}=8,d_h=128,b=2$，共占 $536{,}870{,}912$ 字节，即 $512$ MiB。式首的 2 表示键、值各一份。这里仅计算缓存张量中的有效数据，不含模型权重、工作区、分块碎片或预分配的空位。

假设查询头数为 32。标准多头注意力（MHA）中，每个查询头有各自的键和值，$H_{\rm kv}=32$，同样长度的缓存要占 $2$ GiB。[分组查询注意力（GQA）](https://arxiv.org/abs/2305.13245)可让每 4 个查询头共用一组键和值。此时 $H_{\rm kv}=8$，正好得到上例的 $512$ MiB。查询头仍然各自计算注意力权重。

复用缓存省去了旧位置的投影、前馈网络和旧查询的注意力计算。对全注意力而言，新查询仍需读取长度随序列增长的键和值，每头这部分计算量为 $O(Ld_h)$。长回答后半段的生成成本仍可能上升。

### 3.3 用小模型验证缓存

下面的代码可以在 CPU 上独立运行，无需下载权重。用前三个 ID 建立缓存，追加第四个 ID 后，比较增量前向与完整前向的最后一行 logits。模型有 4 个查询头、2 个键值头，每头 8 维，因此每层应缓存形状为 `[1, 2, 4, 8]` 的键和值。随机初始化只用于检验计算是否一致。

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.manual_seed(7)
cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
tiny = LlamaForCausalLM(cfg).eval()
seq = torch.tensor([[3, 4, 5, 6]])
with torch.inference_mode():
    cache = tiny(seq[:, :3], use_cache=True).past_key_values
    step = tiny(seq[:, 3:], past_key_values=cache, use_cache=True)
    full = tiny(seq, use_cache=False)
    for layer in step.past_key_values.layers:
        assert layer.keys.shape == layer.values.shape == (1, 2, 4, 8)
    torch.testing.assert_close(step.logits[:, -1], full.logits[:, -1],
                               atol=1e-6, rtol=1e-5)
```

以上接口适用于 Transformers 4.57.1 与 PyTorch 2.6.0。较旧的 PyTorch 2.1.2 缺少该版 Transformers [导入时调用](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/utils/generic.py#L452-L470)的 `torch.utils._pytree.register_pytree_node` 接口。

### 3.4 上下文窗口与跨请求复用

**上下文窗口**限制一次能使用的序列长度。假定部署允许的总长度为 4096，模板、问题和历史共占 3900 个词元，要保留全部输入就只剩 196 个新位置，还要给结束标记留空间。KV Cache 可以减少重复计算，无法扩大这个窗口。

同一请求内的增量解码与**跨请求复用前缀**也有区别。后者要求[推理服务支持相应机制](https://arxiv.org/abs/2312.07104)，缓存仍可用，且模型权重、位置与前缀 ID 等条件一致。若在开头改写规则，即使后面的用户问题逐字相同，它在新上下文中的键和值也可能改变。如何组合静态指令与动态历史，见[记忆、反思与评估](../../2_Agents%20(智能体)/Foundations%20(基础专题)/4_LLM_Agent_Memory_Reflection_and_Evaluation.md)。手工复用缓存时可对照 [Transformers 的预填充示例](https://huggingface.co/docs/transformers/v4.57.1/en/kv_cache)。

## 4. 解码策略与词元熵

### 4.1 贪心解码与温度采样

取出最后一个有效位置的分数，下面用 $z_j$ 表示候选词元 $j$ 的分数。**贪心解码**每次选择当前得分最大的候选。它只做局部选择。假设第一步只有两个候选，各自接上概率最高的第二个词元，得到两条路径，条件概率分别为 $(0.6,0.5)$ 和 $(0.4,0.9)$，贪心先选前者，联合概率 $0.30$ 却低于后者的 $0.36$。

若要在同一问题上探索多种回答，可以按温度 $T>0$ 缩放后抽样，

$$
p_j(T)=\frac{\exp(z_j/T)}{\sum_\ell\exp(z_\ell/T)},\qquad
\frac{p_i(T)}{p_j(T)}=\exp\left(\frac{z_i-z_j}{T}\right).
$$

$T=1$ 恢复模型原始分布。若两个候选原本的概率比为 $2:1$，取 $T=0.5$ 后变成 $4:1$。低温放大分数差，仍有机会抽到次高分候选。某些服务把 `temperature=0` 约定为贪心，不能据此把 $T=0$ 代入公式。在 Transformers v4.57.1 中使用 `num_beams=1, do_sample=False` 表示贪心，[随机采样的温度必须为正](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/logits_process.py#L279-L294)。

### 4.2 Top-k、Top-p、Min-p 与处理顺序

假定某一位置温度缩放后的五个候选 A 至 E 的概率依次为 $[0.50,0.25,0.15,0.07,0.03]$。希望限制低概率候选时，可以先选出集合 $S$，再用 $p'_j=p_j/\sum_{\ell\in S}p_\ell$ 在集合内抽样。集合外概率为 0。

- **Top-k** 控制候选数量。取 $k=3$ 时保留 A、B、C。若分布很尖，第三名也可能几乎没有概率。以[这个实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/logits_process.py#L576-L581)为例，只删除低于第 $k$ 名分数的候选，边界并列时可能多留。
- **[Top-p（核采样）](https://arxiv.org/abs/1904.09751)** 控制累计概率。按概率降序保留最短前缀，使总和达到或超过 $p$。取 $p=0.85$，前两项只有 $0.75$，加上 C 达到 $0.90$。
- **[Min-p](https://arxiv.org/abs/2407.01082)** 控制单项概率相对最高概率的下限。取 $p_{\min}=0.40$，门槛为 $0.40\times0.50=0.20$，只有 A、B 满足 $p_j\ge p_{\min}\max_\ell p_\ell$。

![对同一分布分别应用 top-p 与 min-p，归一化后 A 的概率分别为 55.6% 与 66.7%](../../../../99_Assets%20(资源文件)/images/LLM_Decoding_Randomness_Scope.svg)

图中的两列**分别**从原始分布出发。实际程序若串联多条规则，前一步会影响后一步。比如先用 top-k 保留前三项，再取 `top_p=0.80`，此时 A、B 已占 $0.75/0.90\approx83.3\%$，C 会被删掉。直接在原分布上取 `top_p=0.80` 却会保留 C。

Transformers v4.57.1 在[构建采样处理器](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L1251-L1283)时依次考虑温度、top-k、top-p 和 min-p。[通用配置](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/configuration_utils.py#L344-L362)的 `top_k` 默认是 50，检查点还可自带不同配置。单独比较核采样时，可显式设 `top_k=0, min_p=None`，并检查其他处理器。

### 4.3 词元熵与语义不确定性

对固定前缀，记下一词元分布为 $p$。它的熵为

$$
H(p)=-\sum_{j:p_j>0}p_j\log p_j.
$$

取自然对数，图中原始分布的熵约为 $1.269$ nat，低于五项均匀分布的 $\log 5\approx1.609$。若只留下 A、B，重新归一化后熵约为 $0.637$。记录熵时要写清所用的是模型原始概率、温度缩放后的概率还是截断后的抽样概率。尤其是贪心执行时，实际选择可以完全确定，模型本身仍可能给几个候选相近的分数。

词元层面有很多分支，完整回答却可能只有一种含义，例如 `12`、`十二` 和 `答案是12`。反过来，一处数字或否定词的变化就可能改变结论。[Kuhn 等](https://arxiv.org/abs/2302.09664)按语义聚合回答估计不确定性，[Bigelow 等](https://arxiv.org/abs/2412.07961)研究从不同位置重新采样对后续生成的影响。要分析工具调用，可固定工具返回，比较多次运行中第一处实际改变动作名或参数的分歧。

词元熵还可以用来筛选训练位置。[Wang 等在式 (6)](https://arxiv.org/pdf/2506.01939v2#page=7)中按批内的熵排序，仅让高熵位置直接贡献策略梯度。[第 8 页表 2](https://arxiv.org/pdf/2506.01939v2#page=8)比较了用全部词元和只用熵最高的 20% 词元训练 Qwen3 基座模型的结果。以 32B 模型的 AIME 2024 为例，16 次评测的平均准确率由 55.83% 提高到 63.54%，平均回答长度也从约 9,644 增至 12,198 个词元。其余位置仍参与生成和上下文计算。这个比例描述的是训练时如何选择损失项，不能据此推断一段回答中有多少位置会改变最终决策。

## 5. 生成结果与停止条件

### 5.1 从生成序列中提取回答

沿用第 1.2 节得到的 `inputs`，下面用贪心解码生成至多 16 个新词元。检查停止原因时，可以先保留特殊标记，再对照最终展示的文本。

```python
import torch

model.eval()
inputs = inputs.to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs, num_beams=1, do_sample=False, max_new_tokens=16,
        use_cache=True, return_dict_in_generate=False,
    )
new_ids = output[0, inputs["input_ids"].shape[1]:]
print(new_ids.tolist(), tokenizer.decode(new_ids, skip_special_tokens=False))
print(tokenizer.decode(new_ids, skip_special_tokens=True))
```

对于这里的 decoder-only 模型，返回序列包含提示，要先切掉输入宽度。批量生成长度不同的提示时，[常用做法是左填充并提供 `attention_mask`](https://huggingface.co/docs/transformers/v4.57.1/en/llm_tutorial)。该版本的[生成循环](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L2800-L2842)读取 `outputs.logits[:, -1, :]`，右填充可能使短样本取到填充位置的预测。切回复时也按填充后的统一输入宽度切。

### 5.2 结束标记、停止字符串与长度上限

| 条件 | 谁决定 | 排查时看什么 |
|---|---|---|
| 生成了配置指定的结束 ID，如 EOS 或轮次结束标记 | 模型选出词元，解码器检测 ID | 模板使用的结束标记是否在停止 ID 中，展示时是否被隐藏 |
| 命中停止字符串（stop sequence） | 程序匹配文本边界 | 大小写、空格、换行是否一致，返回结果是否保留匹配文本 |
| 达到长度上限 | 程序限制输出预算 | `max_new_tokens` 只计新增词元，答案或结构化参数可能还没写完 |

停止字符串可能横跨词元，甚至结束于一个词元内部。[`StopStringCriteria`](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/stopping_criteria.py#L111-L177)举了 `["las", "topper"]` 的例子，拼成 `lastopper` 后其中出现 `stop`。检测发生在新词元追加之后，匹配串要与最后追加的词元重叠。直接取生成 ID 仍会看到触发匹配的词元。部分服务会在返回文本前裁掉停止串，两者的输出边界需要分别检查。

得到 `12` 只说明这一次生成符合预期。如何通过示范和偏好数据让模型更稳定地遵守「只写数字」，见 [LLM 训练与对齐](2_LLM_Training_and_Alignment.md)。若输出是一条工具请求，停止生成后还要由控制程序解析、执行并接收观察，见 [ReAct 源码笔记](../../2_Agents%20(智能体)/ReAct/ReAct_code_notes.md)。
