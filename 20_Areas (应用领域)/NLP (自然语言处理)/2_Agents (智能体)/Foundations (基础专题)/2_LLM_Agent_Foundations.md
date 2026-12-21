---
type: overview-note
tags: [nlp, agent, language-model, retrieval, fine-tuning, reinforcement-learning]
status: todo
aliases: [LLM Agent 基础, 语言模型智能体入门]
---
# 从语言模型到 Agent，谁决定下一步？

阅读顺序（第 2/4 篇） · [① Agent 概览](1_LLM_Agent_Overview.md) → ② Agent 基础原理 → [③ 工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!question] 一道需要查两条线索的题
> 苹果公司的遥控器 Apple Remote 最初是为控制某个程序而设计的。除了 Apple Remote，还有什么设备能控制那个程序？

这道题来自多跳问答数据集 HotpotQA。要先查出**遥控器最初控制的程序** ，才能接着查**这个程序还支持什么控制方式** 。[ReAct](https://arxiv.org/abs/2210.03629) 把推理（Reason）和行动（Act）交替起来，让大语言模型（LLM）读完一次查询结果，再决定下一步查什么。

## 1. 模型写出一行字后，谁把它变成动作？

作者编写的[控制程序](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L74-L90)把工具用法、解题示例和问题一起交给模型。其中的**动作接口** 约定了模型可以提出哪些操作，以及怎样填写参数。

| 模型可以写的动作 | 程序收到后做什么 |
|---|---|
| `Search[条目名]` | 调用搜索工具查维基百科，返回条目开头的文字或若干相似标题 |
| `Lookup[关键词]` | 在已载入的条目里，找出下一句包含该词的话 |
| `Finish[答案]` | 提交方括号里的答案，结束本题 |

以 `Search[Apple Remote]` 为例，从文字到动作分三步。

1. **生成动作。** 分词器把输入切成 token（词、词的一部分或标点等）。自回归模型根据已有内容预测下一个 token 的概率分布，解码程序选出一个接到末尾。反复几次，便能拼出搜索指令。
2. **执行查询。** 控制程序解析动作名 `Search` 和参数 `Apple Remote`，调用工具查询英文维基百科。
3. **读结果，选下一步。** 搜索结果提到媒体中心程序 Front Row。控制程序把动作和结果追加到下一次输入中，模型据此写出 `Search[Front Row]`。

模型和控制程序共同构成这里的**智能体（Agent）** 。它通过工具和**环境** 交互。环境保存当前条目、响应查询、接收答案并判分，每步展示给智能体的信息叫**观察** 。观察能影响下一步选择，就形成了**闭环** 。

下图简化了作者的问答程序。沿 `Search` 分支走一圈，就能看到 Front Row 这个名字怎样从工具返回值进入下一轮输入。

```mermaid
flowchart TD
    Q["题目、工具用法和示例"] --> C["控制程序组织模型输入"]
    C --> L["模型生成思考和动作"]
    L --> P{"程序解析动作"}
    P -->|Search| S["查询维基百科"]
    P -->|Lookup| K["查找当前条目中的句子"]
    S --> O["环境返回观察"]
    K --> O
    P -->|无效动作| O
    O --> H["把思考、动作和观察追加到输入"]
    H --> D{"还有可用步数吗？"}
    D -->|有| C
    D -->|没有| A["程序提交空答案"]
    P -->|Finish| F["环境核对答案并结束本题"]
    A --> F
```

如果把“遇到相似标题就打开第一项”写进程序，也能形成闭环。区分下面几种做法，可以看**谁决定下一步查哪个标题** 。

| 处理同一问题的方式 | 遇到多个候选标题时能做什么？ |
|---|---|
| 直接问答或纯文本思维链（Chain of Thought，CoT） | 这两种设定都没有外部搜索，模型看不到候选标题，只能依据已有信息作答或逐步推理 |
| 只检索一次的检索增强生成（Retrieval-Augmented Generation，RAG） | 程序检索一次，模型根据返回内容作答。若结果只有标题，流程中没有再打开条目的步骤 |
| 固定工作流 | 程序按预先写好的规则选标题，例如打开第一项 |
| 本例的 ReAct | 模型根据原题和历次观察选择下一步，可以换一个更具体的标题再搜 |

这些机制可以组合。例如，智能体可以按需多次调用检索工具。有关生成和检索的背景，见 [[transformer_notes|Transformer]] 与 [[RAG综述|检索增强生成]]。

## 2. 同样查了三次，为什么最后交的答案不同？

对照 [Yao 等人的 ReAct 图 1](https://arxiv.org/abs/2210.03629) 上半部的 1c 和 1d，关注两条轨迹在哪里开始分歧。

![ReAct 图 1，上半部比较 Apple Remote 问题的四种解法](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png)

图 1d 从右上角往下读。**Thought（思考）** 是模型写下的中间推理，**Act（动作）** 中蓝字是操作名，**Obs（观察）** 是环境返回的结果。绿色高亮串起了关键线索，红色标出了其他解法中的错误。下半部是另一项家务任务。

| 步 | 模型提出的动作 | 图中展示的观察或判分 | 解题进展 |
|---|---|---|---|
| 1 | `Search[Apple Remote]` | 遥控器最初用于控制 Front Row 媒体中心程序 | 找到程序名，仍需查明另一种控制方式 |
| 2 | `Search[Front Row]` | 未直接命中，返回多个相似标题 | 结合“媒体中心程序”，排除车队，选中软件条目 |
| 3 | `Search[Front Row (software)]` | 条目开头确认它是已停止开发的媒体中心软件，后文省略 | 确认查到了目标软件，仍要找出控制方式 |
| 4 | `Finish[keyboard function keys]` | 图中标为正确 | 已提交键盘功能键，本题结束 |

**“键盘功能键”最早出现在哪里？** 图中能看到的第一次明确表述在第 4 步的 Thought 中。第 3 步的 Obs 只展示了软件简介和省略号。要确认网页当时如何表述这一点，还需完整的工具返回文本或对应的页面快照。

图 1c 的 **Act-only** 省去显式思考，执行相同的三次搜索，却提交了 `Finish[yes]`，答非所问。图 1b 的 **CoT** 写出了推理，却把最初配套的程序猜成了 Apple TV。前者需要核对问题要求的答案类型，后者需要核对程序名的来源。

[ReAct 第 2 节](https://arxiv.org/abs/2210.03629) 把两种动作放进同一个扩展动作空间 $\hat{\mathcal{A}}=\mathcal{A}\cup\mathcal{L}$。$\mathcal{A}$ 是环境能执行的操作，$\mathcal{L}$ 是语言空间。写下“要找的是软件”只更新上下文，执行 `Search` 才能拿到新证据。按语言智能体认知架构 [CoALA](https://arxiv.org/abs/2309.02427) 的分类，前者是更新工作记忆的内部推理，后者是与外部网站交互的动作。内部动作还包括读写长期记忆。

> [!note] 这道题上 ReAct 答对了，换一批题呢？
> [ReAct 表 1](https://arxiv.org/pdf/2210.03629v3#page=5) 中，PaLM-540B 在 HotpotQA 提示实验的精确匹配率（EM，规范化后与参考答案完全一致的占比）为 Act 25.7%、ReAct 27.4%、CoT 29.4%。这组实验里，ReAct 高于 Act，仍低于 CoT。

## 3. 看到了条目标题，页内查找就会查那一页吗？

回到第 2 步。候选列表里已经出现了 `Front Row (software)`。如果模型跳过第 3 次搜索，直接写 `Lookup[keyboard]`，它会在哪篇条目里查找“键盘”？

按作者公开的代码推演，答案是 **Apple Remote** 。这里假设第 1 次搜索载入了条目，第 2 次只返回了相似标题。图 1d 展示了思考、动作和部分观察，程序内部如何保存页面要看源码。

- 第 1 次搜索载入条目时，[搜索工具](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L98-L122)把提取的正文存到 `self.page`，把开头的几句话放到 `self.obs` 作为这一步的观察，同时重置页内查找进度。
- 第 2 次搜索只找到相似标题。程序把候选列表存到 `self.result_titles`，用未命中提示和前几个标题更新 `self.obs`，保留原来的 `self.page`。
- [页内查找](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L137-L147)在 `self.page` 中找包含关键词的句子。连续查同一个词，每次返回下一句。即使这时查 `keyboard` 得到“没有更多结果”，也无法据此判断 Front Row 软件页有没有提到键盘。

如果从空白环境直接搜 `Front Row`，也可能得到同一份标题列表，此时却没有载入任何条目。**相同的观察可以对应不同的环境状态** ，这叫部分可观测。

| 概念 | 含义 | 第 2 步刚结束、准备第 3 步时 |
|---|---|---|
| 环境状态 $s_2$ | 环境保存的、会影响后续交互的信息 | 缓存的 Apple Remote 正文、查找进度等 |
| 观察 $o_2$ | 环境在这一步展示给智能体的内容 | 未命中提示和相似标题 |
| 交互历史 $h_2$ | 从开始到这一步的交互记录 | 原题、两次查询及各自的结果等 |
| 模型上下文 $c_3$ | 控制程序为下一次调用实际提供的输入 | 指令、示例、原题、前两轮的思考、动作和观察、提示模型继续生成的 `Thought 3:` |

可以用**部分可观测马尔可夫决策过程（Partially Observable Markov Decision Process，POMDP）** 描述这种交互。假设给定完整状态和动作，下一步结果的分布就确定了。智能体看不到完整状态，只能根据观察和历史做决定。这里每执行一次外部动作就记为一步，思考和它引出的动作合在同一轮。第 2 次搜索返回的 $o_2$ 进入 $h_2$，供第 3 次决策使用。

$$
c_t = C(g,h_{t-1}),\qquad a_t \sim \pi_\theta(\cdot\mid c_t),\qquad
(s_t,o_t,r_t,d_t)\sim E(\cdot\mid s_{t-1},a_t).
$$

1. **整理输入。** $C$ 按任务目标 $g$ 和历史 $h_{t-1}$ 构造上下文 $c_t$。本例的初始观察 $o_0$ 已含题目，拼接时只放一次。
2. **选择动作。** 策略 $\pi_\theta$ 概括参数为 $\theta$ 的模型生成文字、程序解析出动作的过程。$\sim$ 表示按给定的分布抽取结果。给定 $c_3$，模型选出的动作 $a_3$ 是 `Search[Front Row (software)]`。
3. **执行并反馈。** $E$ 描述环境根据旧状态 $s_{t-1}$ 和动作 $a_t$ 产生的新状态 $s_t$、观察 $o_t$、奖励 $r_t$ 和结束标志 $d_t$。第 3 步换到了软件页，观察变成软件简介，奖励为 0，任务继续。

从收到问题直到本题结束，叫一个**回合** （episode）。把这段交互依次记下来，就得到一条**轨迹** （trajectory），例如 $(o_0,a_1,r_1,o_1,\ldots,a_T,r_T,o_T)$，其中 $T$ 是最后一步的编号。历史是截至某一步的记录，还可以包含模型写的思考。记录里通常没有完整的环境状态。交互太长、模型一次读不完时，怎样挑选历史放进上下文，见[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)。

> [!question] 怎样避免把旧页的句子引为新页的证据？
> 一种做法是给 `Lookup` 结果标上来源页，另一种是搜索未命中就清空 `self.page`。哪种方式更方便回查旧证据？

## 4. 生成停止了，任务就结束了吗？

在第 2 步，模型写完搜索动作就要停下来等工具返回。第 4 步提交答案后，整道题才结束。从作者公开的 [HotpotQA 主循环](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115) 可以看清这两个时刻分别由谁控制。下面摘出关键语句，略去格式修复、观察清理、打印和计数。公开代码[调用的是 `text-davinci-002`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L21-L32)，论文表 1 用的是 PaLM-540B。

```python
for i in range(1, 8):
    thought_action = llm(prompt + f"Thought {i}:", stop=[f"\nObservation {i}:"])
    thought, action = thought_action.strip().split(f"\nAction {i}: ")
    obs, r, done, info = step(env, action[0].lower() + action[1:])
    step_str = f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n"
    prompt += step_str
    if done:
        break
if not done:
    obs, r, done, info = step(env, "finish[]")
```

1. **停止本次生成。** 第 2 轮的停止字符串是换行后的 `Observation 2:`。一旦生成到这一标记，接口就停止生成。程序拆出 `Search[Front Row]`，把首字母改为小写，再通过 `step` 执行。返回值依次为观察 `obs`、奖励 `r`、结束标志 `done` 和附加信息 `info`。
2. **开始下一轮或结束本题。** `prompt += step_str` 把模型写的思考、动作和环境给出的观察接到原输入后面。第 2 轮的 `done` 为假，第 3 轮模型就能读到候选标题。若模型提交 `Finish[yes]`，[底层环境](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L148-L160) 会保存 `yes` 并置 `done=True`，循环随即退出。这道题答错了也会结束。
3. **步数用完。** 主循环最多运行 7 轮。如果第 7 轮结束时仍未提交，程序会额外执行一次 `finish[]`，交一份空答案。这样就有了 7 次模型决策和 8 个环境动作。遇到解析失败，原程序还可能在同一轮再调用一次模型补写动作。比较成本时要分别统计循环轮数、环境动作数和模型调用次数。

**答案由谁判分？** 作者在百科环境外加了一层[HotpotQA 任务包装器](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L109-L134)。它负责提供题目，并在收到答案后，按统一规则处理提交内容和参考答案，例如转成小写、去掉标点。两者完全相同得 1，否则得 0。提交前各步都得 0，所以第 2 步虽然提供了关键的候选标题，单看奖励却看不出这条线索的价值。

这段循环写回输入的是观察文本，没有单独写入 `r`。最后一条观察里虽然包含分数，程序随后就退出了。更多实现细节见 [[ReAct_code_notes|ReAct 源码笔记]]。

## 5. 做完一道题，模型学会了吗？

候选标题改变了下一轮输入，模型随之换了查询词。这个过程中**模型参数没有更新** 。怎样才能让这次经验影响下一次答题？

| 机制 | 交互记录起什么作用 | 哪一项会变？ |
|---|---|---|
| 上下文学习 | 在提示中展示几条解题示范，供模型解新题时参考 | 输入 $c_t$ 改变，模型参数固定 |
| 带记忆的重试 | 把上次失败的经过和对原因的分析保存在外部，重试时取回 | 外部记录和输入改变，可以保持参数固定 |
| 监督微调（Supervised Fine-Tuning，SFT） | 训练时把示范中的输出作为预测目标，这是模仿学习（Imitation Learning，IL）的一种做法 | 训练程序更新参数，提高模型生成示范输出的概率 |
| 强化学习（Reinforcement Learning，RL） | 根据行动后得到的奖励，估计哪些选择值得鼓励 | 训练程序更新负责选择动作的策略 |

### 5.1 同一段文字，放进输入还是当成预测目标？

[ReAct 第 3.2 节](https://arxiv.org/pdf/2210.03629v3#page=4) 的 HotpotQA 提示实验把 6 条人工示范放进输入。[微调实验](https://arxiv.org/pdf/2210.03629v3#page=5)则筛出 3,000 条模型生成且答案正确的轨迹，训练较小的 PaLM 根据问题预测整条轨迹，包括思考、动作和观察。**原论文未公开逐 token 的损失掩码** ，无法据此确定观察部分在训练中占多大权重。

一种常用的监督微调做法是**屏蔽观察位置的损失（Observation Token Masking）** 。保留完整的输入，只在助手应输出的位置计算[交叉熵损失](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)。例如，模型读得到第 2 步的候选列表，训练时考查它能否接着写出第 3 步的查询，无须预测列表本身。按角色设置标签的例子见[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)。

### 5.2 Search-R1 如何从答题得分中学会搜索？

[Search-R1（COLM 2025）](https://arxiv.org/abs/2503.09516) 用在线强化学习训练搜索策略，并在 HotpotQA 等多跳问答任务上评估。训练时，当前模型尝试解题，与检索器实时交互，训练程序根据最终答案的精确匹配得分更新模型，再用更新后的策略采集新轨迹。论文默认采用近端策略优化（PPO），也比较了组相对策略优化（GRPO）。

下面把前面的问答改写成 Search-R1 的[交互格式](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L365-L404)。这是教学示意，省略了中间推理和部分检索内容。

| 片段 | 谁提供 | 训练时的作用 |
|---|---|---|
| `<search>Apple Remote</search>` | 模型 | 选择发起查询并写出查询词 |
| `<information>…Front Row…</information>` | 检索器与控制程序 | 作为观察 $o_t$ 进入下一轮上下文 $c_{t+1}$ |
| `<search>Front Row software controls</search>` | 模型 | 结合新线索改写查询 |
| `<information>…keyboard function keys…</information>` | 检索器与控制程序 | 提供回答所需的证据 |
| `<answer>keyboard function keys</answer>` | 模型 | 提交答案，供评分程序核对 |

搜索词和答案都是模型的选择。检索片段来自环境，所以训练程序[标记这些位置](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L120-L167)，计算[策略损失](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/workers/actor/dp_actor.py#L235-L270)时跳过它们。直观地说，训练让模型更倾向于重复那些回报高于预期的选择。即使没有人逐步标注“现在该搜”，模型也能从多次尝试中学习何时搜索、搜什么、何时作答。但单次答对，不能证明每一步搜索都有用。

**早期对照。** [WebShop（2022）](https://arxiv.org/pdf/2207.01206v4#page=6) 的购物基线先模仿[人类示范](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_choice_il.py#L145-L185)，再冻结 BART，由这个生成模型[给出 10 条候选查询](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/generate_search.py#L11-L33)。[环境代码](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/env.py#L66-L92)还会加入原指令。[强化学习阶段](https://arxiv.org/pdf/2207.01206v4#page=7)用 A2C（Advantage Actor-Critic）训练 [BERT 选择器](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/models/bert.py#L58-L84)。选择器估计预期回报，再根据实际回报与估计值的差异，调整选择各条查询或点击按钮的概率。按本文编号，选择器在执行 $a_t$ 前[默认](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_rl.py#L209-L210)读取最新页面观察 $o_{t-1}$ 和可选动作，不拼接更早的历史。这是策略输入的简化，环境仍可保存隐藏状态。

[WebShop 图 4](https://arxiv.org/pdf/2207.01206v4#page=8) 汇总了 500 条测试指令上的 3 次试验。加上强化学习后，平均任务分数从 59.9 升至 62.4，拿满分的比例却从 29.1% 变为 28.7%。部分得分提高，也能拉高平均分。

## 6. 按问题查论文与源码

| 要弄清的问题 | 原论文 | 源码入口 | 讲解 |
|---|---|---|---|
| 下一次生成怎样读到刚才的搜索结果？ | [ReAct · ICLR 2023](https://arxiv.org/abs/2210.03629) | [`webthink`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115) | 本页第 2–4 节、[精读](../ReAct/ReAct_paper_notes.md) |
| 搜索结果怎样参与训练？ | [Search-R1 · COLM 2025](https://arxiv.org/abs/2503.09516) | [构造损失掩码](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/trainer/ppo/ray_trainer.py#L854-L866) · [答案判分](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/utils/reward_score/qa_em.py#L73-L111) | 本页第 5.2 节 |
| 购物得分怎样影响选择器？ | [WebShop · NeurIPS 2022](https://arxiv.org/abs/2207.01206) | [交互](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_rl.py#L85-L139) · [回报](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L18-L28) · [更新](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L120-L150) | 本页第 5.2 节末 |
| 怎样学会调用工具，失败后怎样回退？ | [ToolLLM · ICLR 2024](https://arxiv.org/abs/2307.16789) | [`DFS.py`](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 多个备选思路如何竞争有限的搜索预算？ | [Tree of Thoughts · NeurIPS 2023](https://arxiv.org/abs/2305.10601) | [`bfs.py`](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 截图怎样成为决策输入？ | [VisualWebArena · ACL 2024](https://arxiv.org/abs/2401.13649) | [多模态提示](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 上次失败如何影响下一次尝试？ | [Reflexion · NeurIPS 2023](https://arxiv.org/abs/2303.11366) | [`ReactReflectAgent.run`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L292-L330) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 哪些旧记录会重新进入上下文？ | [Generative Agents · UIST 2023](https://arxiv.org/abs/2304.03442) | [`new_retrieve`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L218-L269) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 怎样检查网页任务的结果？ | [WebArena · ICLR 2024](https://arxiv.org/abs/2307.13854) | [`evaluators.py`](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L336-L371) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |
