---
type: overview-note
tags:
  - nlp
  - agent
  - language-model
  - survey
status: done
aliases:
  - LLM Agent 概览
  - Agent 基础地图
---
# LLM Agent 概览

阅读顺序（第 1/4 篇） · ① Agent 概览 → [② Agent 基础原理](2_LLM_Agent_Foundations.md) → [③ 工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!abstract] 快速回顾
> 现代大语言模型（Large Language Model，LLM）擅长理解目标、组织推理并提出下一步行动方案，但它本身仍然是一个依赖当前上下文、不会自动跨轮保留状态的自回归预测器。把它接入能够执行动作并返回真实反馈的外部环境，配以工作记忆与控制循环，让它围绕目标反复决策与修正，就构成了一类常见的**语言智能体** （LLM Agent）系统。拆解任何一个具体系统时，最有效的切入点是连续追问三个问题：**模型这一步看到了什么、由谁决定接下来做什么、最终又由谁来核对任务是否完成** 。

## 1. 从大语言模型到 Agent：能力边界与控制流

### 1.1 为什么用 LLM 做决策核心，却不能只靠 LLM？

现代 LLM 之所以能够充当 Agent 的决策核心，源于预训练与后训练两个阶段共同塑造的通用能力：

- **大规模预训练（Pretraining）** ：以自回归“下一词元（next-token）预测”为目标，在海量文本与代码语料上训练后，模型把广泛的世界知识、语言理解、常识关联与多步模式推理能力压缩进了参数之中。
- **指令微调与对齐（Instruction Tuning & Alignment）** ：经过监督微调（Supervised Fine-Tuning，SFT）以及基于人类反馈的强化学习（RLHF，如 [InstructGPT](https://arxiv.org/abs/2203.02155)）等后训练阶段，模型不再只是被动续写文本，而是能够理解自然语言任务目标、遵守约束条件，并按照约定格式输出结构化计划或调用指令。

然而，即便单次回答质量很高，**原生 LLM 依然不是 Agent** 。从运行机制来看，它存在三项结构性边界：

1. **跨轮无状态、逐词元生成** ：一次模型调用本质上是“输入一段文本序列，逐词元生成一段回复”，通常包含多次前向计算。模型自身不维护跨轮持久化的内部状态；一旦生成结束，若没有外部程序把先前记录重新组织进下一次输入，模型并不记得自己刚才做过什么。
2. **封闭在固定上下文窗口与静态参数中** ：模型参数中的知识停留在训练数据截止时点，无法感知实时变化或私有环境状态；同时，单次调用可直接读取的信息受限于固定长度的上下文窗口。
3. **只能输出符号，无法直接作用于外部世界** ：LLM 的输出始终是词元序列，既不能直接点击网页、查询数据库或运行代码，也无法自动获知这些操作在真实环境里会产生什么后果。

因此，要让 LLM 承担需要多步试探和实时核验的任务，就必须在其外围组装出一套完整的交互系统：由**外部环境与执行器** 把文本指令落为真实操作并收回反馈，由**工作记忆与状态管理** 把目标与关键历史按需整理进上下文，再由**控制循环** 衔接多轮调用并把控终止条件。

### 1.2 接上工具后，谁决定下一步？

仅给模型接上工具，还不足以定义系统的形态；真正决定架构差异的，是**下一步动作的控制权在代码手里，还是在模型手里** 。

设想一个根据 [WebShop 图 1](https://arxiv.org/abs/2207.01206) 的交互方式设计的**教学例子** ：在模拟商城里找一只蓝色、容量至少 500 毫升、价格不超过 30 元的杯子。搜索结果里有一只标价 24 元的杯子，但点进详情页后才发现，24 元对应的只是 350 毫升的小号款式。面对这条新信息，系统应该先切换到 500 毫升查看价格，还是直接退回列表换一件商品、甚至改写搜索词？

[Anthropic 的工程指南](https://www.anthropic.com/engineering/building-effective-agents) 从基础的增强型模型出发，正是按“控制流由谁主导”来区分工作流与自主智能体。

| 系统形态 | 在商城任务中的典型做法 | 核心区别 |
|---|---|---|
| **增强型 LLM（Augmented LLM）** | 模型具备检索商品、调用工具和读写记忆的接口 | 为单次或局部调用扩展能力的基础组件，既可嵌入工作流，也可作为智能体内核 |
| **工作流（Workflow）** | 代码规定先取前十件商品、逐件提取规格、按规则过滤，若无匹配则直接报告 | 模型可负责分类、抽取或路由等局部节点，但分支结构与先后顺序由程序预先写死 |
| **自主智能体（Autonomous Agent）** | 模型读到“24 元是 350 毫升”后，自主决定先切到大号查价；若超预算再退回或换关键词 | 模型根据每一步的新观察动态选择工具、调整策略并决定何时结束，直到达成目标或触达约束上限 |

在工程实践中，自主性并不是越高越好。是否需要把控制权交给模型，通常可以围绕四个维度权衡：

| 选型维度 | 更适合工作流（Workflow） | 更适合自主智能体（Autonomous Agent） |
|---|---|---|
| **路径可预测性** | 商品字段齐全、筛选规则固定，执行步骤可事先穷举 | 规格藏在多级页面或动态选项中，分支组合难以预先写全 |
| **反馈可验证性** | 过程需严格复核，规则判断清晰且可审计 | 环境能返回明确观察（如更新后的价格、报错日志），允许模型边试边修正 |
| **延迟与成本预算** | 对响应时间和单次调用费用要求严格，需稳定可控 | 能接受不确定的调用轮次、更高的 token 消耗与端到端延迟 |
| **容错边界** | 错误代价高、缺乏安全回退手段，需要确定性兜底 | 操作处于可逆或受限沙箱内，即便中途走偏也能纠偏或中止 |

现实系统往往将两者混用，遵循“先用简单可控的方案，只在确有开放探索需求处引入自主决策”的原则。例如，允许智能体在受限步数内自主检索与浏览候选商品，再由确定性代码核对价格与规格约束，并在真正下单前要求人工确认。由此可见，仅凭“有工具调用”或“存在循环”并不能判断一个系统是不是自主智能体，关键在于**控制权如何分配** 。

## 2. 一次决策里，哪些部件在配合？

当控制权交给智能体后，一次看似简单的“换商品”决定，背后需要多个部件协同运转。沿着下图中“商城环境 → 工作记忆 → 决策 → 执行器”的回路，可以清楚看到本轮新证据如何改写下一步选择。这里的**观察** （Observation）指系统实际读到的环境信息，**动作** （Action）指智能体选择执行的操作。

```mermaid
flowchart TD
    G["目标 · 蓝色、至少 500 毫升、至多 30 元"] --> W["工作记忆 · 目标、当前规格、已查结果"]
    E["商城环境 · 详情页、规格和价格"] -->|观察| W
    W --> D["决策 · 比较规格，选择下一步"]
    D -->|外部动作| A["执行器 · 切换规格或打开其他商品"]
    A --> E
    D -->|内部动作 · 写入经验| M["长期记忆 · 经历、知识、技能"]
    M -->|按需取回| W
    D -->|找到合格商品或达到步数上限| F["停止 · 报告结果或说明缺失信息"]
```

*教学示意，参考 [CoALA 图 4](https://arxiv.org/abs/2309.02427)。箭头表示信息传递或动作执行；图中仅示意部分内部操作，写入长期记忆为可选步骤。*

继续上面的购物例子：切换到 500 毫升后，页面把价格更新为 36 元。此时模型光读到“36 元”还不够，工作记忆里必须同时保有“预算上限 30 元”这一目标约束，才能做出“放弃当前商品、另寻候选”的判断。反之，如果执行器点击失败、页面实际上仍停留在 350 毫升，系统就必须依据新观察重新核对当前选中的规格，而不能误把旧价格套在新款式上。这正好呼应了第 1.1 节指出的原生 LLM 边界：状态靠工作记忆显式承接，效果靠外部观察反馈核验。

不同综述与理论框架从各自关切出发，对上述协作过程给出了不同的模块划分。它们侧重点各异，模块之间并非严格的一一对应：

| 框架                                                 | 核心划分                                                                  | 如何解释“换商品”这一决定                                 |
| -------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------- |
| [Xi 等，复旦](https://arxiv.org/abs/2309.07864)        | 大脑（Brain）、感知（Perception）、行动（Action）                                   | 感知读取网页内容，大脑结合目标与记忆完成比较推理，行动模块操作浏览器跳转          |
| [Wang 等，人大](https://arxiv.org/abs/2308.11432)      | 角色设定（Profiling）、记忆（Memory）、规划（Planning）、行动（Action）                    | “只提供建议的导购”限定行为边界；记忆保持预算与浏览记录，规划决定更换商品，行动发起新搜索 |
| [Sumers 等，CoALA](https://arxiv.org/abs/2309.02427) | 语言智能体认知架构（Cognitive Architectures for Language Agents），围绕记忆、动作与决策循环组织 | 比较价格属于内部推理，记录教训改变后续可检索的记忆，点击按钮才会真正改变外部网页状态    |

其中，CoALA 的划分对理解后续专题尤为实用。它把当前轮直接参与决策的信息归为**工作记忆** （Working Memory），把跨步骤、跨任务留存的**长期记忆** （Long-Term Memory）进一步分为三类：记录“上次切到大号后价格涨到 36 元”的具体经历属于**情景记忆** （Episodic Memory），提炼出“同一商品不同规格往往独立定价”的一般认知属于**语义记忆** （Semantic Memory），而“切换规格后先核对当前选中项再读取价格”这类可复用的操作流程与代码技能（以及内化在模型权重中的行为能力），则属于**程序记忆** （Procedural Memory）。

同样，CoALA 也明确区分了**内部动作** 与**外部动作** 。检索记忆、中间推理、整理笔记都属于内部动作，它们只改变智能体自身的状态或上下文；点击网页、调用接口、向用户提问才属于外部动作，会真实作用于外部环境。判断二者的标准非常直接：在草稿上写下“换成大号”并没有改变商品页面，只有执行器真正触发了切换按钮，系统才能从环境读到对应规格的新价格。关于长期记忆的组织、检索与跨回合复用机制，将在[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)中详细展开。

## 3. 从提示模型行动，到让模型学会行动

回顾近几年 LLM Agent 的发展，可以发现研究重心正从“如何通过提示词把静态模型接入环境”，逐步推进到“如何在真实复杂环境里验证能力，并把交互决策能力训练进模型参数”。

| 核心研究问题         | 代表工作与演进脉络                                                                                                                                                                                                                                                                          |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 怎样让语言模型接上环境？   | 2022 年的 [WebShop](https://arxiv.org/abs/2207.01206) 提供了可操作、可自动判分的模拟购物环境；[ReAct](https://arxiv.org/abs/2210.03629)（Reasoning and Acting）将推理、行动与观察交错排布，使模型能够依据实时返回的新证据修正计划                                                                                                           |
| 怎样利用额外的尝试与算力？  | 2023 年的 [Tree of Thoughts](https://arxiv.org/abs/2305.10601)（思维树）在多条候选思路间显式搜索与筛选；[Reflexion](https://arxiv.org/abs/2303.11366) 则把失败轨迹提炼成文字反思，注入下一次重试的上下文                                                                                                                           |
| 真实交互有多难，该如何衡量？ | [WebArena](https://arxiv.org/abs/2307.13854) 检查自托管拟真网站的状态变化，[SWE-bench](https://arxiv.org/abs/2310.06770) 用真实仓库的单元测试验证代码补丁；2024 年的 [OSWorld](https://arxiv.org/abs/2404.07972) 扩展至完整桌面操作系统，[τ-bench](https://arxiv.org/abs/2406.12045) 进一步以 $\mathrm{pass}^k$ 指标追问同一任务反复执行能否次次稳定成功 |
| 能否把交互决策学进参数？   | 2025 年的 [Search-R1](https://arxiv.org/abs/2503.09516) 将多轮检索穿插进生成过程，直接按最终答案的客观得分实施在线强化学习，训练模型自主决定搜索时机与查询词。这类面向多步交互的强化学习通常称为 **Agentic Reinforcement Learning（Agentic RL）**                                                                                                          |

近期的综述也从宏观上印证了这一演进脉络：[Luo 等（2025）](https://arxiv.org/abs/2503.21460) 按构建、协作与演化三条线索梳理智能体研究；[Wei 等（2026）](https://arxiv.org/abs/2601.12538) 则从基础能力、自我演化与群体协作出发，明确区分了**在推理期组织上下文与计算** 和**通过后训练更新参数** 两条提升能力的主线。

1. **推理期计算与上下文组织（Test-Time Compute / In-Context Reasoning）**
   在不改动模型权重的前提下，通过在解题阶段投入更多计算和更精细的上下文编排来提升效果。常见手段包括分步推理、调用外部工具核查事实、多路径并行采样投票、显式树搜索，以及利用外部记忆指导重试（关于如何在推理期动态分配计算资源，可参考 [Snell 等，ICLR 2025](https://arxiv.org/abs/2408.03314)）。需要特别留意的是：仅靠更新外部记忆或反思笔记实现“越用越顺手”，本质上改变的仍是推理期的输入上下文，而非模型参数本身；因此看到“自我改进”的表述时，必须先分辨系统究竟是改了记忆，还是重新训练了权重。

2. **参数后训练（Post-Training）**
   通过优化模型参数，把原本依赖冗长提示词才能勉强做到的能力内化为模型的稳定习惯。现代 LLM 的后训练大体沿着一条清晰的递进链条展开：
   - **监督微调（SFT）** ：用高质量指令与交互示范轨迹进行模仿学习，让模型熟悉角色分工、工具语法与基本任务流程；
   - **偏好对齐（Preference Alignment）** ：借助人类或模型偏好反馈（如 [InstructGPT / RLHF](https://arxiv.org/abs/2203.02155)、[DPO](https://arxiv.org/abs/2305.18290)）校正输出倾向，提升指令遵循度与安全性；
   - **可验证奖励的强化学习（Reinforcement Learning with Verifiable Rewards，RLVR）与 Agentic RL** ：在数学解题、代码测试、多跳检索与环境操作等具备自动化客观检验标准的领域，用规则或程序验证器直接给出结果奖励，替代容易产生偏差的主观偏好打分。代表工作包括正式提出 RLVR 概念的 [Tülu 3](https://arxiv.org/abs/2411.15124)、通过规则奖励激发长思维链推理的 [DeepSeek-R1](https://arxiv.org/abs/2501.12948)，以及把强化学习拓展到多轮环境交互中的 [Search-R1](https://arxiv.org/abs/2503.09516)。

这两条主线并非此消彼长，而是相互放大：更强的后训练决定了模型单步决策与内部推理的能力上限，而合理的推理期计算与外部交互编排则让模型能够在面对未知环境时持续查证与纠错。[第 2 篇](2_LLM_Agent_Foundations.md)将沿着一次具体交互，进一步拆解上下文构造、解码控制以及 SFT、PPO、GRPO 等后训练机制的底层原理。

在投入更多推理期计算时，一个非常现实的问题是：**额外的算力究竟花在“多想几遍”上，还是花在“外部查证”上？** [ReAct 论文图 2](https://arxiv.org/abs/2210.03629) 给出了一个直观对照。这里的思维链（Chain of Thought，CoT）让模型仅凭内部知识分步推理；自一致性采样（Self-Consistency，SC）则独立采样多条思维链，再按最终答案多数投票。

![ReAct 图 2，增加思维链采样次数对问答和事实核验的影响](../../../../99_Assets%20(资源文件)/images/ReAct_Figure2.png)

*Yao 等原图，模型为 PaLM-540B。横轴是 CoT-SC 采样条数，纵轴分别为多跳问答 HotpotQA 的精确匹配率和事实核验 FEVER 的准确率（%）。绿线为单独投票，橙线先尝试 ReAct，蓝线先投票，最高票不足一半时转用 ReAct。红色和紫色虚线分别为单用 ReAct 和 CoT 的基线。*

观察左图（HotpotQA）可以看到：橙线先用 ReAct 检索作答、仅在触达步数上限仍未交卷时才回退到 CoT-SC 投票，仅约 5 条采样就已达到绿线纯投票 21 条的水平。不过解读这张图时要保持审慎：横轴只统计了 CoT-SC 的采样条数，并未把 ReAct 检索工具和读回长观察文本所消耗的延迟与 token 计入其中，因此不能据此简单推论总成本降到了四分之一。此外，右图紫色 CoT 虚线位置（约 59.3%）与原文表 1 数值（56.3%）存在出入，具体核对见 [ReAct 精读](../ReAct/ReAct_paper_notes.md)。

## 4. 四篇笔记怎样衔接？

本专题的四篇笔记沿着“概念地图 → 单次交互与后训练原理 → 动作接口与搜索规划 → 记忆、反思与评估”的顺序层层展开：

1. **本篇** （Agent 概览）确立了原生 LLM 的能力与边界，借助购物任务区分工作流与自主智能体，并用认知架构和两条能力演进主线搭起全局地图。
2. [Agent 基础原理](2_LLM_Agent_Foundations.md) 切入一次完整的百科多跳问答，深入 LLM 运行时（无状态前向、对话模板、解码与停止控制）、POMDP 交互形式化，以及从 SFT、观察损失掩码到 PPO/GRPO 的后训练原理。
3. [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) 把“一次行动”进一步放大，比较文本命令、函数调用与代码执行等接口设计，剖析视觉接地与多路径搜索筛选机制。
4. [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) 跳出单回合边界，讨论长上下文约束下的记忆取舍与反思重试，最后回到如何用客观指标衡量任务成功率、稳定性与成本。

若只想针对 ReAct 一篇论文核对图表、实验设定与源码细节，可直接对照[中文译文](../ReAct/ReAct_Translation.md)、[论文精读](../ReAct/ReAct_paper_notes.md)与[源码笔记](../ReAct/ReAct_code_notes.md)。

## 5. 按问题查论文与实现

| 主题 | 论文或指南 | 作者资料与开源实现 |
|---|---|---|
| 综述 · 基本模块 | [Xi 等](https://arxiv.org/abs/2309.07864) · [Wang 等](https://arxiv.org/abs/2308.11432) · [CoALA](https://arxiv.org/abs/2309.02427) | [复旦论文集](https://github.com/WooooDyy/LLM-Agent-Paper-List) · [人大论文集](https://github.com/Paitesanshi/LLM-Agent-Survey) |
| 综述 · 能力演化 | [Luo 等](https://arxiv.org/abs/2503.21460) · [Wei 等](https://arxiv.org/abs/2601.12538) | [Agent 论文集](https://github.com/luo-junyu/Awesome-Agent-Papers) · [智能体推理论文集](https://github.com/weitianxin/Awesome-Agentic-Reasoning) |
| LLM 能力主线 · 对齐、后训练与推理期计算 | [InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [Tülu 3 (RLVR)](https://arxiv.org/abs/2411.15124) · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Snell 等（推理期计算）](https://arxiv.org/abs/2408.03314) | [Anthropic 工程指南](https://www.anthropic.com/engineering/building-effective-agents) |
| 基础循环 · 控制流程 | [WebShop](https://arxiv.org/abs/2207.01206) · [ReAct](https://arxiv.org/abs/2210.03629) | [WebShop 环境](https://github.com/princeton-nlp/WebShop) · [ReAct 示例](https://github.com/ysymyth/ReAct) · [Lilian Weng 图解](https://lilianweng.github.io/posts/2023-06-23-agent/) |
| 动作与工具 · 调用和评测 | [Toolformer](https://arxiv.org/abs/2302.04761) · [Gorilla](https://arxiv.org/abs/2305.15334) · [ToolLLM](https://arxiv.org/abs/2307.16789) · [StableToolBench](https://arxiv.org/abs/2403.07714) | [Gorilla](https://github.com/ShishirPatil/gorilla) · [Berkeley 函数调用榜 BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) · [ToolBench](https://github.com/OpenBMB/ToolBench) · [StableToolBench](https://github.com/THUNLP-MT/StableToolBench) |
| 动作与工具 · 代码和接口 | [CodeAct](https://arxiv.org/abs/2402.01030) · [OpenHands](https://arxiv.org/abs/2407.16741) · [SWE-agent](https://arxiv.org/abs/2405.15793) | [代码动作](https://github.com/xingyaoww/code-act) · [开发平台](https://github.com/OpenHands/OpenHands) · [编程接口](https://github.com/SWE-agent/SWE-agent) |
| 规划与反思 · 比较与纠错 | [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Graph of Thoughts](https://arxiv.org/abs/2308.09687) · [Reflexion](https://arxiv.org/abs/2303.11366) · [Huang 等的自纠错对照](https://arxiv.org/abs/2310.01798) | [树搜索](https://github.com/princeton-nlp/tree-of-thought-llm) · [反思与重试](https://github.com/noahshinn/reflexion) |
| 记忆 · 经历、上下文与技能 | [Generative Agents](https://arxiv.org/abs/2304.03442) · [MemGPT](https://arxiv.org/abs/2310.08560) · [Voyager](https://arxiv.org/abs/2305.16291) | [小镇模拟](https://github.com/joonspk-research/generative_agents) · [Letta](https://github.com/letta-ai/letta) · [技能库](https://github.com/MineDojo/Voyager) |
| 训练与评测 · 学习搜索、操作网页 | [Search-R1](https://arxiv.org/abs/2503.09516) · [WebArena](https://arxiv.org/abs/2307.13854) · [VisualWebArena](https://arxiv.org/abs/2401.13649) | [搜索训练](https://github.com/PeterGriffinJin/Search-R1) · [网页环境](https://github.com/web-arena-x/webarena) · [视觉网页环境](https://github.com/web-arena-x/visualwebarena) |
| 训练与评测 · 任务验证、稳定性与成本 | [SWE-bench](https://arxiv.org/abs/2310.06770) · [OSWorld](https://arxiv.org/abs/2404.07972) · [τ-bench](https://arxiv.org/abs/2406.12045) · [AI Agents That Matter](https://arxiv.org/abs/2407.01502) | [代码测试](https://github.com/SWE-bench/SWE-bench) · [桌面环境](https://github.com/xlang-ai/OSWorld) · [τ-bench](https://github.com/sierra-research/tau-bench) |

> [!info]- 补充索引 · 工具接入与多智能体
> [模型上下文协议（Model Context Protocol，MCP）](https://modelcontextprotocol.io/) 统一应用连接工具与数据源的方式。多智能体协作可对照 [MetaGPT](https://arxiv.org/abs/2308.00352) 的角色分工（[仓库](https://github.com/FoundationAgents/MetaGPT)）和 [AutoGen](https://arxiv.org/abs/2308.08155) 的对话协作（[仓库](https://github.com/microsoft/autogen)）。
