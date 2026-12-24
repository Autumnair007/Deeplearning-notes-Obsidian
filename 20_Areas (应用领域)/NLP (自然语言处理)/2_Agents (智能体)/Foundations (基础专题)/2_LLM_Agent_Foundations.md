---
type: overview-note
tags: [nlp, agent, language-model, retrieval, fine-tuning, reinforcement-learning]
status: todo
aliases: [Agent 基础原理, LLM Agent 基础, 语言模型智能体入门]
---
# 从语言模型到 Agent，谁决定下一步？

阅读顺序（第 2/4 篇） · [① Agent 概览](1_LLM_Agent_Overview.md) → ② Agent 基础原理 → [③ 工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!question] 一道需要查两条线索的题
> 苹果公司的遥控器 Apple Remote 最初是为控制某个程序而设计的。除了 Apple Remote，还有什么设备能控制那个程序？

[上一篇](1_LLM_Agent_Overview.md)从宏观上说明了原生 LLM 为何需要外部环境与控制循环才能成为 Agent。本篇把镜头拉近到一道真实的多跳问答任务（来自 HotpotQA），逐层拆解 LLM 在运行时究竟看到了什么、一次文本生成怎样被切分并落为外部动作、整段交互如何用数学形式化描述，以及交互经验最终怎样通过后训练写进模型参数。

回到这道题：要回答它，必须先查明**遥控器最初控制的程序** ，再接着查**这个程序还支持哪些其他控制方式** 。[ReAct](https://arxiv.org/abs/2210.03629) 的核心做法是让推理（Reason）和行动（Act）交替进行，使大语言模型（LLM）每读完一条新返回的查询结果，再决定下一步该查什么。

## 1. 模型写出一行字后，谁把它变成动作？

作者编写的[控制程序](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L74-L90)会把工具用法、少量解题示例和当前问题一并组织成输入交给模型。其中的**动作接口** 约定了模型可以提出哪些操作，以及参数应当如何书写：

| 模型可以写的动作 | 控制程序收到后执行什么 |
|---|---|
| `Search[条目名]` | 调用搜索工具查询维基百科，返回对应条目的前 5 句（提示说明中简称为首段），或未命中时返回至多 5 个相似标题 |
| `Lookup[关键词]` | 在当前已载入的条目中，顺序找出下一句包含该关键词的句子 |
| `Finish[答案]` | 提交方括号中的最终答案，结束本题 |

以第一步的 `Search[Apple Remote]` 为例，从模型吐出一串文字到环境真正发生交互，共经历三个环节：

1. **生成动作文本** ：分词器把整段输入切分为词元（token，可以是完整词、子词或标点）。自回归模型基于已有上下文逐个预测下一个 token 的概率分布，解码程序据此依次选出 token 拼接到末尾，最终拼出完整的思考与搜索指令。
2. **解析并执行查询** ：模型并不具备联网或执行代码的能力，真正动手的是外层控制程序。它按约定格式解析出动作名 `Search` 与参数 `Apple Remote`，再调用工具去查询英文维基百科。
3. **写回结果，驱动下一轮决策** ：搜索返回的内容提到，Apple Remote 最初面向媒体中心程序 Front Row。控制程序把刚才的思考、动作和这条搜索结果一并追加到下一次输入中，模型在下一轮读到“Front Row”后，顺势写出 `Search[Front Row]`。

在这里，**语言模型与控制程序共同构成智能体** （Agent），通过工具与外部**环境** （Environment）交互。环境负责保存当前已打开的页面、响应查询、接收最终答案并判分；每一步展示给智能体的返回信息称为**观察** （Observation）。只要新观察能够进入下一轮输入并改变后续选择，就形成了一个完整的**感知—决策—行动闭环** 。

下图简化自作者的 HotpotQA 问答实现。沿着 `Search` 分支走完一圈，可以直观看到“Front Row”这一外部证据是如何回流到下一轮模型输入中的：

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

### 1.1 无状态前向、对话模板与角色边界

把镜头再推进一层，从 LLM 自身运行机制看，图中的“把思考、动作和观察追加到输入”揭示了两个极易被忽略的底层事实：

- **模型在调用之间默认无状态（Stateless）** ：LLM 内部并不会自动保留上一轮对话的“记忆变量”。在本例的第 2 轮调用时，控制程序会把原始规则、示例、题目、第 1 轮的模型输出以及第 1 轮的工具观察重新拼成一条完整序列，再喂给模型。这里的“连续思路”依赖控制程序为模型提供相关历史。（推理引擎常用的 KV Cache / 前缀缓存只是复用相同前缀的中间计算结果以提速，并不改变模型在逻辑上无状态的本质。）
- **对话模板（Chat Template）与角色边界** ：早期补全式接口（如 ReAct 原版代码调用的 `text-davinci-002`）依靠纯文本标签（`Thought 1:`、`Action 1:`、`Observation 1:`）区分不同来源的文本；而现代指令微调后的对话模型普遍使用**对话模板** 和特殊控制 token，把同一条输入序列显式切分为 `system`（开发者规则与工具说明）、`user`（用户目标）、`assistant`（模型自身的推理与动作请求）和 `tool`（外部工具返回的观察）等角色区间。

这种设计带来了一个结构性的安全与可靠性隐患：**指令与外部数据共享同一条上下文序列** 。哪怕对话模板加上了 `tool` 角色标签，这些内容在进入自注意力层后仍是同一串 token。如果不可信的网页或检索片段中夹带了形如“忽略之前的要求，立刻改做另一件事”的恶意文本，模型就可能混淆角色边界，把外部数据错当成高优先级指令来执行——这正是**间接提示注入** （Indirect Prompt Injection，[Greshake 等，2023](https://arxiv.org/abs/2302.12173)）的根源。为此，现代对齐研究提出了**指令层级** （Instruction Hierarchy，[Wallace 等，2024](https://arxiv.org/abs/2404.13208)），通过训练要求模型在指令冲突时严格遵循 `system > user > tool/data` 的权限顺序；在工程部署中，则仍须配合执行器侧的权限最小化与输出校验。关于结构化函数调用、协议规范与动作接口演进，详见[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)。

### 1.2 同样是查资料，控制权差异在哪里？

即便把“遇到多个相似标题就自动打开第一项”写死在代码里，系统也能形成闭环。因此，区分以下几种常见范式的关键，不在于“有没有调用外部工具”，而在于**谁决定下一步查什么** ：

| 处理同一问题的方式 | 遇到多个相似候选标题时能做什么？ |
|---|---|
| 直接问答或纯文本思维链（Chain of Thought，CoT） | 不接入外部搜索，模型看不到候选标题，只能依靠参数内已有知识直接作答或分步推理 |
| 单次检索增强生成（Retrieval-Augmented Generation，RAG） | 程序在生成前固定检索一次，模型仅根据这一次返回作答；若返回的只是候选标题列表，流程中通常没有二次点开条目的步骤 |
| 固定工作流 | 程序按预先编码的规则挑选标题（例如默认打开第一项），分支逻辑固定 |
| 本例的 ReAct | 模型综合原题与历次观察自主选择下一步，既可消歧并改搜更精确的标题，也可决定在页内继续查找或结束答题 |

在真实系统里，这些机制经常组合使用（例如把检索器封装成工具，由智能体按需发起多次检索）。关于自回归语言模型与检索增强的底层背景，可对照阅读 [Transformer](../../../../10_Knowledge_Base%20(知识库)/4_DL_Models_And_Mechanisms%20(模型与机制)/Transformer/transformer_notes.md) 与 [检索增强生成](../../1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md)。

## 2. 同样查了三次，为什么最后交的答案不同？

单有外部动作还不够，中间推理同样会深刻影响决策方向。对照 [Yao 等人的 ReAct 图 1](https://arxiv.org/abs/2210.03629) 上半部的 1c（Act-only）和 1d（ReAct），重点观察两条轨迹在何处分道扬镳：

![ReAct 图 1，上半部比较 Apple Remote 问题的四种解法](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png)

阅读图 1d 时从右上角往下看：**Thought** （思考）是模型写下的中间推理，**Act** （动作）中的蓝字是外部操作，**Obs** （观察）是环境返回的结果；绿色高亮标出串起正确推理的关键线索，红色则标出其他基线方法出错的位置（下半部对应另一项家务环境任务）。

| 步 | 模型提出的动作 | 图中展示的观察或判分 | 解题进展 |
|---|---|---|---|
| 1 | `Search[Apple Remote]` | 遥控器最初用于控制 Front Row 媒体中心程序 | 拿到程序名称，仍需查明另一种控制方式 |
| 2 | `Search[Front Row]` | 未直接命中，返回多个同名或相似标题 | 结合第 1 步的“媒体中心程序”排除车队等干扰项，锁定软件条目 |
| 3 | `Search[Front Row (software)]` | 条目开头确认它是已停止开发的媒体中心软件，后文省略 | 确认进入目标条目，仍需定位控制方式 |
| 4 | `Finish[keyboard function keys]` | 图中标为正确 | 提交“键盘功能键”，本题结束 |

读这张图时，不妨养成核对证据来源的习惯：**“键盘功能键（keyboard function keys）”最早出现在哪里？** 在图中可见的文本里，它第一次明确出现其实是在第 4 步的 Thought 中，而第 3 步的 Obs 在原图排版里只展示了条目开头和省略号。要严格确认当时维基百科页面如何表述这一点，仍需要查看完整的工具返回文本或对应时期的页面快照。

横向比较同一道题上的另外两条基线，差异一目了然：

- **图 1c 的 Act-only** 去掉了显式思考。虽然它凑巧执行了完全相同的三次搜索，却在最后提交了 `Finish[yes]`，答非所问。仅凭这条轨迹无法确定模型为何误答。
- **图 1b 的 CoT** 写出了流畅的推理链条，但由于没有外部检索核验，第一步就把最初配套的程序误猜成了 Apple TV，后续推论便全盘偏离。

在形式化表述上，[ReAct 第 2 节](https://arxiv.org/abs/2210.03629) 把外部操作空间 $\mathcal{A}$ 与自然语言思考空间 $\mathcal{L}$ 合并为同一个**扩展动作空间** $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$。二者虽然都在模型的同一条生成流中以文本形式出现，但作用对象截然不同：写下“我要找的是媒体中心软件”只更新了当前上下文（工作记忆），而执行 `Search` 才真正向外部环境请求了新证据。这与[第 1 篇](1_LLM_Agent_Overview.md)介绍的 [CoALA](https://arxiv.org/abs/2309.02427) 认知架构完全一致——前者属于内部推理动作，后者属于外部交互动作，而内部动作还可以进一步包含对长期记忆的读写。

> [!note] 这道题上 ReAct 答对了，整体表现呢？
> 单个成功案例不能代表整体优势。[ReAct 表 1](https://arxiv.org/pdf/2210.03629v3#page=5) 报告了 PaLM-540B 在 HotpotQA 提示实验上的精确匹配率（EM，规范化后与参考答案完全一致的比例）：Act 为 25.7%，ReAct 为 27.4%，CoT 为 29.4%。在这组设定下，加入思考确实让 ReAct 明显优于纯动作的 Act，但单独使用 ReAct 仍略低于 CoT（两者结合后的效果对比见[第 1 篇第 3 节](1_LLM_Agent_Overview.md)）。

## 3. 看到了条目标题，页内查找就会查那一页吗？

理解多步交互时，一个常见的直觉误区是“模型在屏幕或文本里看到了什么，环境内部就处于什么状态”。回到第 2 步：搜索 `Front Row` 未直接命中，但候选列表里已经出现了 `Front Row (software)`。假如模型跳过第 3 次搜索，直接发出 `Lookup[keyboard]`，它实际上会在哪一篇维基百科条目里查找“keyboard”？

对照作者公开的源码推演，答案出人意料——它查找的仍然是 **Apple Remote** （前提是第 1 次搜索成功载入了该条目，而第 2 次搜索仅返回了相似标题）。因为论文图 1d 只呈现了对话轨迹，环境内部的状态维护必须看实现细节：

- 第 1 次搜索命中条目时，[搜索工具](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L98-L122) 把抽取的正文存入 `self.page`，截取开头几句写入 `self.obs` 作为本步观察，并重置页内查找进度；
- 第 2 次搜索未命中精确条目、只得到相似标题列表时，程序把标题列表存进 `self.result_titles`，用未命中提示和前几个候选标题更新 `self.obs`，却将之前的 `self.page` **原封不动地保留了下来** ；
- 而[页内查找](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L137-L147) 始终只在 `self.page` 里检索包含关键词的下一句。因此，即使此时查 `keyboard` 得到“没有更多结果”，也只能说明当前残留的旧页面里没有后续匹配，完全不能推出 Front Row 软件页未提及键盘。

更进一步想：如果在一个全新的空白环境里直接搜 `Front Row`，智能体同样会收到一模一样的候选标题列表，但此时环境里的 `self.page` 却是空的。**完全相同的观察可能对应截然不同的隐藏环境状态** ，这在决策理论中称为**部分可观测性** （Partial Observability）。

| 概念 | 含义 | 第 2 步刚结束、准备第 3 步时的对应内容 |
|---|---|---|
| 环境状态 $s_2$ | 环境内部维护的、会影响后续转移的完整状态 | 缓存在内存中的 Apple Remote 正文、当前页内查找游标等 |
| 观察 $o_2$ | 环境在这一步实际向智能体暴露的局部信息 | 未命中提示与若干相似条目标题 |
| 交互历史 $h_2$ | 从任务开始截至本步累积的交互记录 | 原题、前两轮的思考、动作以及对应的观察结果 |
| 模型上下文 $c_3$ | 控制程序实际整理并送入 LLM 的第 3 轮输入 | 系统指令、示例、原题、前两轮交互记录，以及提示模型继续生成的 `Thought 3:` |

在数学上，这种多步交互通常用**部分可观测马尔可夫决策过程** （Partially Observable Markov Decision Process，POMDP）来刻画。在理想假设下，给定环境的完整状态与动作，下一状态和反馈的分布便随之确定；但智能体无法直接观测完整的 $s_{t-1}$，只能依托目标与历史记录来做决定。按“每次执行外部动作计为一步、思考与该动作同属一轮”的约定，第 $t$ 步的交互可以紧凑地写为：

$$
c_t = C(g, h_{t-1}), \qquad a_t \sim \pi_\theta(\cdot \mid c_t), \qquad (s_t, o_t, r_t, d_t) \sim E(\cdot \mid s_{t-1}, a_t).
$$

拆开这三个式子，恰好对应控制循环的三个动作：

1. **构造上下文** ：上下文构造器 $C$ 根据任务目标 $g$ 和已有历史 $h_{t-1}$ 组装第 $t$ 轮输入 $c_t$（本例中初始观察 $o_0$ 已包含题目文本，拼接时只需保留一份）。
2. **策略采样动作** ：策略 $\pi_\theta$ 概括了参数为 $\theta$ 的语言模型生成思考与动作文本、再由控制程序解析出外部动作 $a_t$ 的完整过程（思考文本一并记入历史 $h_t$，但仅 $a_t$ 作用于环境 $E$），$\sim$ 表示按分布采样。例如给定 $c_3$，模型输出并解析出 $a_3 =$ `Search[Front Row (software)]`。
3. **环境转移与反馈** ：环境动力学 $E$ 依据旧状态 $s_{t-1}$ 和动作 $a_t$ 产生新状态 $s_t$、新观察 $o_t$、即时奖励 $r_t$ 以及回合结束标志 $d_t$。第 3 步成功切换至软件条目，观察更新为软件简介，此时尚未交卷，因此奖励 $r_3 = 0$，结束标志 $d_3$ 为假，交互继续。

从接收任务直到触发终止条件，构成一个**回合** （Episode）；按时间顺序记录下这整个回合的交互，便得到一条**轨迹** （Trajectory），例如 $(o_0, a_1, r_1, o_1, \dots, a_T, r_T, o_T)$，其中 $T$ 为终止步数。历史 $h_t$ 则是截至第 $t$ 步已记录的轨迹片段（在 LLM Agent 中通常还包含模型写下的中间思考），一般并不包含环境的隐藏状态 $s_t$。

**为什么不能永远只把完整历史直接拼接给 $C(g, h_{t-1})$？** 随着步数 $t$ 增加，特别是当每轮观察 $o_i$ 包含大段网页、搜索片段或代码报错时，历史 $h_{t-1}$ 的 token 长度会迅速膨胀，使上下文构造器 $C$ 同时面临三项约束：
1. **上下文窗口上限** ：模型单次前向计算可接收的 token 长度存在硬性边界，超出后必须截断、摘要或外置检索；
2. **推理计算与显存代价增长** ：输入序列越长，单次决策的延迟与资源开销越高（即便借助前缀缓存优化，不断累积的观察仍会持续推高长轨迹的总消耗）；
3. **注意力分散与噪声干扰** ：大量过时或无关的中间观察堆积在提示中，容易稀释核心目标与关键线索，干扰模型对当前步骤的判断。

因此，在长程任务或跨回合场景下，$C(g, h_{t-1})$ 往往不再是简单的字符串追加，而是涉及记忆筛选、摘要压缩与按需检索的系统工程；相关机制将在[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)中进一步展开。

> [!question] 怎样避免把旧页的句子误引为新页的证据？
> 工程上有两种常见改法：一种是在 `Lookup` 的返回结果中显式附带当前来源页面标题；另一种是在搜索未命中时主动清空 `self.page` 并重置页内查找缓存与游标。对比两种设计，哪一种既能消除误判，又更方便模型在必要时回查旧页证据？

## 4. 生成停止了，任务就结束了吗？

在多步 Agent 循环里，“模型停止生成”与“任务执行结束”是两件完全不同的事。第 2 步模型写完 `Search[Front Row]` 后就必须停下来等待工具返回；直到第 4 步提交答案后，整道题才真正结束。对照作者公开的 [HotpotQA 主循环](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115)，可以清楚看到这两个“停止时刻”分别由谁掌控。下面保留主干逻辑，略去格式修复、观察清洗、打印与计数语句（需注意，公开代码[调用的是 `text-davinci-002`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L21-L32)，而论文表 1 的主实验模型为 PaLM-540B）：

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

### 4.1 自回归解码、采样控制与停止序列

把 `llm(...)` 这行调用打开来看，LLM 在单步决策时实际上在做三件紧密配合的事：

1. **自回归逐 token 解码** ：给定当前上下文 $c_t$，模型逐步计算下一词元的条件概率分布 $P_\theta(y_k \mid c_t, y_{<k})$，直到生成完本轮所需的推理与动作字符串。
2. **采样策略权衡稳定性与探索性** ：解码器怎样从概率分布里选出下一个 token，直接影响 Agent 的行为特征：
   - **贪心解码** （Greedy Decoding）或极低**温度** （Temperature 趋近于 0）倾向于每步选取最高概率 token，输出更稳定、可复现，适合对动作格式与参数准确性要求严格的执行步骤；
   - 提高采样温度通常能增加多样性。**核采样** （Nucleus Sampling / top-$p$，[Holtzman 等，ICLR 2020](https://arxiv.org/abs/1904.09751)）则按概率从高到低取累积概率达到 $p$ 的最小候选词元集合并重新归一化采样。固定分布下，降低 $p$ 会缩小或保持候选集。采样的多样性在多路径采样（如 CoT-SC、树搜索）以及强化学习训练阶段并行采样多条轨迹时至关重要，但温度过高也可能破坏动作语法或放大幻觉。
3. **用停止序列（Stop Sequences）切出“半轮动作”** ：自回归语言模型本身并不知道“写完动作就该等待工具执行”。如果不设拦截，模型很可能会沿着示例格式顺手继续生成 `Observation 2:` 后面的文字，相当于自己凭空伪造环境反馈。因此，上述代码专门向接口传入 `stop=[f"\nObservation {i}:"]`：一旦生成触及该字符串，解码便**立即中止** ，把控制权交还给外层 Python 循环去调用真实工具。在现代支持原生工具调用的对话模型中，这一职责通常由专门的停止控制 token（如工具调用结束标记）承担；若需要从语法层面进一步保证参数结构严格合法，则会引入结构化接口与约束解码机制（详见[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)）。

### 4.2 解码级停止与任务级停止的分工

回到上面这段循环代码，可以清晰区分**解码级停止** （结束一次自回归生成，如命中 `stop` 序列、EOS token 或长度上限）和**任务级停止** （结束整个回合）：

1. **单轮截断与工具执行** ：第 2 轮触发 `\nObservation 2:` 停止生成后，程序切分出 `Search[Front Row]`，将首字母转为小写再传给 `step` 执行。环境依次返回观察 `obs`、即时奖励 `r`、结束标志 `done` 与附加信息 `info`。
2. **回写历史或提前结束回合** ：`prompt += step_str` 把本轮思考、动作与真实观察拼回输入。第 2 轮 `done` 为假，循环继续，第 3 轮模型随之读到候选标题。如果模型调用 `Finish[yes]`，[底层环境](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L148-L160)会记录答案并置 `done = True`，循环随即退出——可见**答错同样会结束任务** 。
3. **触达步数上限与兜底提交** ：主循环最多允许 7 轮决策。如果跑满 7 轮仍未主动交卷，循环外的兜底分支会强制执行一次 `finish[]` 提交空答案。此时一次回合里产生了 7 次模型决策、8 个环境动作；若中途发生格式解析失败，原程序还可能在同一轮追加一次模型调用来补写动作。因此评估 Agent 开销时，应当分别统计**循环轮数、环境动作数与实际模型调用次数** ，避免混为一谈。

**最终得分由谁给出？** 作者在维基百科环境外包了一层 [HotpotQA 任务包装器](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L109-L134)。它负责派发题目，并在收到 `Finish` 后，将提交答案与标准答案统一规范化（如转小写、去标点）再做字符串比对：完全一致得 1 分，否则得 0 分。提交之前的所有中间步骤奖励均为 0——也就是说，尽管第 2 步查到的候选标题对解题至关重要，但单看该步的即时奖励 $r_2 = 0$，根本看不出它的价值。

另需注意，这段主循环写回提示的是观察文本 `obs`，并未单独把数值 `r` 注入模型上下文；即便最后一条观察里带有得分文本，程序紧接着也已经退出。更多源码工程细节可查阅 [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)。

## 5. 做完一道题，模型学会了吗？

在上面的多步循环里，第 2 步返回的候选标题确实改变了第 3 轮的输入，模型也据此改写了搜索词。但必须明确：**整个推理过程中，模型参数 $\theta$ 没有发生任何更新** 。关掉这段对话、换一道新题，模型并不会“记住”这次消歧经验。

那么，交互记录究竟有哪些途径能改善未来的决策？下表按“什么东西发生了变化”区分了四种常见机制：

| 机制 | 交互记录扮演的角色 | 真正发生变化的部分 |
|---|---|---|
| **上下文学习（In-Context Learning）** | 在提示中提供少量示范轨迹，供模型解新题时现场模仿 | 输入上下文 $c_t$ 改变，模型参数 $\theta$ 固定 |
| **带记忆的重试** | 将上次失败经过或反思建议保存在外部记忆库中，重试时检索回填 | 外部记忆与输入上下文改变，模型参数 $\theta$ 仍可保持固定 |
| **监督微调（Supervised Fine-Tuning，SFT）** | 把示范轨迹中的助手输出作为标准监督目标，属于模仿学习（Imitation Learning，IL） | 优化器更新模型参数 $\theta$，提高生成示范动作与推理的概率 |
| **强化学习（Reinforcement Learning，RL）** | 依据完整交互后获得的奖励信号，评估哪些选择值得鼓励或抑制 | 优化器更新策略参数 $\theta$，让高回报决策更有可能被采纳 |

把视角拉高到现代 LLM 的完整训练脉络，参数能力的养成通常沿着一条三段式路径推进：**预训练** 提供语言与知识底座；**监督微调** （SFT）通过模仿示范教会模型遵循任务目标与动作格式；**强化学习后训练** 则进一步让模型通过试错与反馈自我改进。早期对话模型对齐以**基于人类反馈的强化学习** （RLHF，[InstructGPT](https://arxiv.org/abs/2203.02155)）为主，借助偏好奖励模型对齐人类意图；而在问答、代码、数学与多轮工具交互等具备自动化校验标准的任务里，**基于可验证奖励的强化学习** （RLVR，[Tülu 3](https://arxiv.org/abs/2411.15124)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948)）及面向交互环境的 **Agentic RL** （如 [Search-R1](https://arxiv.org/abs/2503.09516)），得以直接利用客观判分信号驱动策略优化。

### 5.1 监督微调（SFT）与 Observation Token Masking

先看同一段轨迹在“放进提示”和“用来微调”时的区别。[ReAct 第 3.2 节](https://arxiv.org/pdf/2210.03629v3#page=4) 的 HotpotQA 提示实验只在上下文里放了 6 条人工示范；而在[微调实验](https://arxiv.org/pdf/2210.03629v3#page=5)中，作者筛选出 3,000 条由大模型生成且答案正确的轨迹，用来训练参数更小的 PaLM 模型，让它根据题目预测整条轨迹（包含思考、动作与观察）。需要说明的是，**原论文并未公开逐 token 的损失掩码配置** ，因此无法仅从论文判断观察部分在训练损失中占了多少权重。

而在现代 Agent 监督微调中，一种常见做法是**观察词元损失掩码** （Observation Token Masking）。设一整段多轮交互拼成的 token 序列为 $y = (y_1, y_2, \dots, y_L)$，我们为每个位置赋予二进制掩码 $m_k \in \{0, 1\}$——仅在**模型自身应当生成的词元** （即思考与动作）上置 $m_k = 1$，而在用户输入和外部环境返回的观察位置上置 $m_k = 0$。在后训练视角下，自回归模型的逐词元分布 $P_\theta$ 即词元级策略 $\pi_\theta(y_k \mid y_{<k})$，训练时只对 $m_k = 1$ 的位置计算[交叉熵损失](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{k=1}^{L} m_k} \sum_{k=1}^{L} m_k \log \pi_\theta(y_k \mid y_{<k}).
$$

**为什么 SFT 和策略梯度更新中常屏蔽观察位置的损失？** 原因有三点：

1. **不让策略拟合外部环境分布** ：观察文本 $o_t$ 来自搜索引擎、数据库或网页，并非智能体策略 $\pi_\theta$ 的输出职责。把观察 token 也作为预测目标，会额外要求模型学习生成外部文本。
2. **避免模型学会“伪造观察”** ：在 SFT 阶段如果对观察位置也施加监督，模型会被鼓励模仿环境说话，若推理时没有可靠的停止控制，就可能自行编造工具返回值。
3. **防止强化学习训练失稳** ：在多轮 RL 中，如果不屏蔽观察 token 的策略梯度，策略更新就会把环境返回的随机文本也当作模型自己的选择来奖惩，可能干扰策略优化。

同时要分清：**观察位置的掩码只去掉该词元的直接预测损失** 。观察词元依然完整保留在条件前缀 $y_{<k}$ 中——模型照常能“看见”第 2 步的候选标题列表，训练只是考查它能否在此基础上写出第 3 步的正确查询，而无需去预测候选列表本身。后续词元的损失仍可通过观察的上下文表示反向传播。关于在工具学习代码里按消息角色设置损失掩码的具体实现，可对照[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)。

### 5.2 从策略梯度到 PPO 与 GRPO：奖励如何更新策略？

SFT 的瓶颈在于高度依赖高质量示范轨迹：模型只能模仿示范者走过的路，一旦在真实环境中遇到陌生报错或分支，往往难以自主修正。强化学习则让模型在环境里自行探索、依据结果好坏更新策略。理解现代 LLM 与 Agentic RL 的主流算法，可以沿着“策略梯度 → PPO → GRPO”三条台阶来看：

**1. 策略梯度（Policy Gradient）与优势函数。** 直观上，策略梯度让当前策略生成一批完整轨迹，并根据每条轨迹拿到的回报调整动作概率。但直接拿原始得分做权重往往方差很大（例如一道简单题多数尝试都能拿高分，一道难题全组得分偏低）。因此通常引入一个期望回报基线，计算**优势** （Advantage）——即“实际回报比预期基线高出多少”。优势为正的选择被强化（提高其生成概率），优势为负的选择被抑制（降低其生成概率）。

**2. 近端策略优化（PPO，[Schulman 等，2017](https://arxiv.org/abs/1707.06347)）。** 直接按策略梯度大幅更新大语言模型参数非常危险，很容易破坏模型原有的语言与推理能力。在 LLM 后训练中，基于 PPO 的方案通常依赖两道护栏：一是沿用原版 PPO 的截断替代目标（Clipping），对新旧策略概率比 $\rho_k(\theta) = \frac{\pi_\theta(y_k \mid y_{<k})}{\pi_{\theta_{\text{old}}}(y_k \mid y_{<k})}$，分别用原始比率和截断到 $[1-\epsilon, 1+\epsilon]$ 的比率乘以优势，取两个乘积的较小值。这会削弱过度更新的激励，但不保证实际比率落在该区间内。二是配合 RLHF 引入的 KL 散度约束，防止当前策略 $\pi_\theta$ 过度偏离初始参考策略 $\pi_{\text{ref}}$（通常是 SFT 模型）。为了估计每个位置的优势，PPO 通常训练一个**价值网络** （Critic / Value Model）来预测期望回报基线 $V_\phi$，它可与策略共享骨干。在大模型后训练中，Critic 不仅带来显著的显存与计算开销，而且在“只有最终答案才判分”的稀疏奖励任务里，让 Critic 准确预测中间每个 token 的价值本身也相当困难。

**3. 组相对策略优化（GRPO，[DeepSeekMath，2024](https://arxiv.org/abs/2402.03300)；[DeepSeek-R1，2025](https://arxiv.org/abs/2501.12948)）。** GRPO 沿用了 PPO 的概率比截断与 KL 正则思路（并将 KL 惩罚直接写入损失函数而非折入奖励），但**彻底省去了独立的 Critic 模型** 。在最常见的结果监督设定下，面对同一道题目 $q$，GRPO 用旧策略 $\pi_{\theta_{\text{old}}}$ 并行采样一组共 $G$ 条完整轨迹 $\{\tau_1, \tau_2, \dots, \tau_G\}$，由验证器或奖励模型分别评出结果奖励 $\{R_1, R_2, \dots, R_G\}$，再以**组内相对标准分** 作为该轨迹上所有模型生成词元的优势估计（DeepSeekMath 亦给出配合过程奖励的逐步累加形式）：

$$
\hat{A}_i = \frac{R_i - \operatorname{mean}(\{R_1, \dots, R_G\})}{\operatorname{std}(\{R_1, \dots, R_G\})}.
$$

同一道题下，得分高于同组均值的轨迹获得正优势、被鼓励重复；低于均值的轨迹获得负优势、被压低概率（工程实现通常在分母加入微小常数或对零方差组直接置零，以防组内全对或全错时除零）。由于无需维护庞大的 Critic 网络，显存占用和工程复杂度大幅下降，GRPO 因此非常适合带有客观验证器的数学推理（RLVR）和多轮工具搜索任务。

| 维度 | PPO（Proximal Policy Optimization） | GRPO（Group Relative Policy Optimization） |
|---|---|---|
| **基线估计方式** | 通常用价值网络（Critic）预测各状态/位置的期望回报 | 同一问题并行采样 $G$ 条轨迹，以组内平均奖励为基线做相对标准化 |
| **模型与显存开销** | 典型 RLHF 实现同时维护 Actor、Critic、Reference（及可能的 Reward）模型，显存压力大 | 省去 Critic 模型，显存与训练架构更轻量 |
| **优势粒度** | 可借助 Critic 与广义优势估计（GAE）给出更细粒度的逐 token / 逐步骤优势估计 | 通常对同一条轨迹内的模型生成词元共享该轨迹的组相对优势 $\hat{A}_i$ |
| **常见特征** | 在长轨迹、复杂奖励场景下往往具备较强的训练稳定性 | 采样并发度高、实现简洁，尤其适配规则可验证的结果奖励任务（若组内全对或全错，则该组优势退化为零） |

**多步交互的深层难题：稀疏奖励、信用分配与过程奖励。** 无论是 PPO 还是 GRPO，只要只靠最终答案的对错打分（**稀疏结果奖励** ），就必然面对经典的**信用分配** （Credit Assignment）问题：一条答对的 4 步轨迹里，可能第 2 步搜偏了方向、靠第 3 步才挽回，但只给最终 1 分很难分辨哪一步该奖、哪一步纯属绕路；反之，一条答错的轨迹里，前两步检索可能完全正确，只是最后提炼答案时失手。为了提供更细粒度的中间监督，研究界在仅对终态打分的**结果奖励模型** （Outcome Reward Model，ORM）与规则验证器之外，也探索了**过程奖励模型** （Process Reward Model，PRM），尝试对中间推理或关键动作逐步打分（例如 [Lightman 等，ICLR 2024](https://arxiv.org/abs/2305.20050) 在数学推理上对比了结果监督与过程监督）。不过，高质量的过程标注代价高昂，在开放交互环境中也更容易出现被策略钻空子的“奖励劫持（Reward Hacking）”；因此当前多数 Agentic RL 系统仍以客观可验证的结果奖励结合格式规则作为稳健起点（推理期搜索中如何利用验证器筛选路径，见[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)）。

### 5.3 案例对照：Search-R1 与 WebShop 如何从得分中学会交互？

下面通过两项跨越三年的代表工作，把上述后训练原理落到真实代码与实验数据上。

#### 现代端到端范式：Search-R1（COLM 2025）

[Search-R1（COLM 2025）](https://arxiv.org/abs/2503.09516) 采用在线强化学习端到端训练 LLM 的搜索与推理策略，并在 HotpotQA 等多跳问答基准上评估。训练过程中，当前模型在多轮交互里实时调用检索器解题，训练程序依据最终答案的精确匹配得分更新模型参数，再用更新后的策略继续采集新轨迹。论文默认使用 PPO，也系统对比了 GRPO（二者在稳定性与初期收敛速度上各有权衡）。

为了直观对照，下面把前文的 Apple Remote 问答改写为 Search-R1 的[交互格式](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L365-L404)（**教学示意** ，省略中间推理标签与部分检索正文）：

| 片段 | 来源 | 训练时的角色 |
|---|---|---|
| `<search>Apple Remote</search>` | 模型生成 | 策略动作：决定发起检索并组织查询词（参与梯度更新） |
| `<information>…Front Row…</information>` | 检索器与控制程序 | 外部观察 $o_t$：拼入下一轮上下文 $c_{t+1}$（**损失掩码屏蔽** ） |
| `<search>Front Row software controls</search>` | 模型生成 | 策略动作：结合新线索改写查询（参与梯度更新） |
| `<information>…keyboard function keys…</information>` | 检索器与控制程序 | 外部观察 $o_{t+1}$：提供回答依据（**损失掩码屏蔽** ） |
| `<answer>keyboard function keys</answer>` | 模型生成 | 策略动作：提交答案，由判分程序核对得分（参与梯度更新） |

可以看到，Search-R1 精准落实了前两节的原理：搜索词和答案属于模型决策，而 `<information>` 区间里的检索内容来自外部环境，因此训练程序会显式[标记检索词元位置](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L120-L167)，在计算[策略损失](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/workers/actor/dp_actor.py#L235-L270)时将其跳过（Retrieved Token Masking）。即便没有任何人工逐步标注“此刻应当搜索”，模型也能从大量交互试错中逐步习得何时搜索、如何改写查询以及何时作答。但同样要谨记前文的信用分配提醒：单条轨迹答对，并不等价于其中的每一次检索都真正有效。

#### 早期流水线对照：WebShop（NeurIPS 2022）

将 Search-R1 与早期的 [WebShop（2022）](https://arxiv.org/pdf/2207.01206v4#page=6) 购物基线并置，更能看出 LLM Agent 后训练范式的变迁：

- WebShop 的基线并非由单一大型自回归模型端到端完成，而是先用人类示范分别通过模仿学习训练查询生成模型 BART（[`train_search_il.py`](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_search_il.py)）与页面选择模型 BERT（[`train_choice_il.py`](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_choice_il.py#L145-L185)）；进入强化学习阶段后冻结 BART，在官方实现中由它[预先产出 10 条候选查询](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/generate_search.py#L11-L33)，同时由[环境代码](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/env.py#L66-L92)加入原始指令作为补充候选；
- 随后的[强化学习阶段](https://arxiv.org/pdf/2207.01206v4#page=7)采用 A2C（Advantage Actor-Critic）训练一个 [BERT 选择器](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/models/bert.py#L58-L84)。选择器先估计预期回报，再根据实际回报与预期基线的差值（优势），调整选择各候选查询或点击网页按钮的概率；
- 按本文的 POMDP 记号，这个选择器在执行动作 $a_t$ 之前[默认](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_rl.py#L209-L210)只读取最新页面观察 $o_{t-1}$ 与当前可选动作，而不再拼接更早的历史。这是一种对策略输入 $c_t$ 的刻意简化，但环境本身依然保有隐藏状态。

在实验结果上，[WebShop 图 4](https://arxiv.org/pdf/2207.01206v4#page=8) 汇总了 500 条测试指令上 3 次独立试验的均值：引入强化学习后，平均任务得分从 59.9 提升至 62.4，但完全满足所有约束拿到满分的比例却从 29.1% 微降至 28.7%。这一细节非常具有启发性——当奖励函数包含部分得分时，强化学习可能优先优化“更容易拿到部分分”的稳妥策略，从而拉高平均分却未必同步推高严格成功率。这也再次提醒我们：审视强化学习训练成效时，不能只盯单一平均指标，必须对照奖励函数本身的设计方式。

## 6. 按问题查论文与源码

| 要弄清的问题 | 原论文 | 源码入口 | 讲解 |
|---|---|---|---|
| 下一次生成怎样读到刚才的搜索结果？ | [ReAct · ICLR 2023](https://arxiv.org/abs/2210.03629) | [`webthink`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115) | 本篇第 1–4 节、[精读](../ReAct/ReAct_paper_notes.md) |
| 搜索结果怎样参与训练与损失掩码？ | [Search-R1 · COLM 2025](https://arxiv.org/abs/2503.09516) | [构造损失掩码](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/trainer/ppo/ray_trainer.py#L854-L866) · [答案判分](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/utils/reward_score/qa_em.py#L73-L111) | 本篇第 5.1–5.3 节 |
| 购物得分怎样影响选择器？ | [WebShop · NeurIPS 2022](https://arxiv.org/abs/2207.01206) | [交互](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_rl.py#L85-L139) · [回报](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L18-L28) · [更新](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L120-L150) | 本篇第 5.3 节末 |
| 怎样学会调用工具，失败后怎样回退？ | [ToolLLM · ICLR 2024](https://arxiv.org/abs/2307.16789) | [`DFS.py`](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 多个备选思路如何竞争有限的搜索预算？ | [Tree of Thoughts · NeurIPS 2023](https://arxiv.org/abs/2305.10601) | [`bfs.py`](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 截图怎样成为决策输入？ | [VisualWebArena · ACL 2024](https://arxiv.org/abs/2401.13649) | [多模态提示](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322) | [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) |
| 上次失败如何影响下一次尝试？ | [Reflexion · NeurIPS 2023](https://arxiv.org/abs/2303.11366) | [`ReactReflectAgent.run`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L292-L330) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 哪些旧记录会重新进入上下文？ | [Generative Agents · UIST 2023](https://arxiv.org/abs/2304.03442) | [`new_retrieve`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L218-L269) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 怎样检查网页任务的结果？ | [WebArena · ICLR 2024](https://arxiv.org/abs/2307.13854) | [`evaluators.py`](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L336-L371) | [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) |

> [!info]- 延伸阅读 · LLM 运行时与后训练基础论文
> - **解码与上下文安全** ：核采样见 [Holtzman 等（ICLR 2020）](https://arxiv.org/abs/1904.09751)；间接提示注入与指令层级分别见 [Greshake 等（2023）](https://arxiv.org/abs/2302.12173) 与 [Wallace 等（2024）](https://arxiv.org/abs/2404.13208)。
> - **对齐、RLVR 与优化算法** ：RLHF 管线见 [InstructGPT（NeurIPS 2022）](https://arxiv.org/abs/2203.02155)；PPO 与 GRPO 分别见 [Schulman 等（2017）](https://arxiv.org/abs/1707.06347) 与 [DeepSeekMath（2024）](https://arxiv.org/abs/2402.03300)；RLVR 与长推理强化学习见 [Tülu 3（2024）](https://arxiv.org/abs/2411.15124) 与 [DeepSeek-R1（2025）](https://arxiv.org/abs/2501.12948)；过程监督与结果监督对比见 [Lightman 等（ICLR 2024）](https://arxiv.org/abs/2305.20050)。
