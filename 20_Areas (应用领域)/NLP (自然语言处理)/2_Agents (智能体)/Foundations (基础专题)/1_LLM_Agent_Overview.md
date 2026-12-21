---
type: overview-note
tags: [nlp, agent, language-model, survey]
status: todo
aliases: [LLM Agent 概览, Agent 基础地图]
---
# LLM Agent 概览

阅读顺序（第 1/4 篇） · ① Agent 概览 → [② Agent 基础原理](2_LLM_Agent_Foundations.md) → [③ 工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) → [④ 记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)

[智能体研究](../_Agents_Hub.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

> [!abstract] 快速回顾
> 大语言模型（Large Language Model，LLM）可以提出下一步行动。把它接到能执行动作、返回结果的环境里，让它围绕目标反复决定下一步，就构成了一类常见的**语言智能体（LLM Agent）** 系统。读一个具体系统时，先问它看到了什么、谁决定接下来做什么，再问谁能核对任务结果。

## 1. 接上工具后，谁决定下一步？

设想在模拟商城里找一只蓝色、容量至少 500 毫升、不超过 30 元的杯子。搜索结果里有一只 24 元的杯子，点进详情页才发现只有 350 毫升的款式卖 24 元。此时系统要不要换商品、改搜索词，还是先确认其他规格的价格？这是根据 [WebShop 图 1](https://arxiv.org/abs/2207.01206) 的交互方式设计的教学例子。

[Anthropic 的工程指南](https://www.anthropic.com/engineering/building-effective-agents) 从增强型模型出发，按控制流程区分工作流和自主智能体。

| 设计 | 在商城里做什么 | 关键区别 |
|---|---|---|
| 增强型 LLM（Augmented LLM） | 模型能查商品、读记录、提取规格 | 给模型配上检索、工具和记忆等能力，可用于下列两种系统 |
| 工作流（Workflow） | 代码规定取前十件、逐件提取规格、按规则过滤，无匹配就报告 | 模型可参与分类或路由，分支和衔接方式由程序预先规定 |
| 自主智能体（Autonomous Agent） | 模型看到规格不符，决定先切到大号查价，若超预算再换关键词 | 根据新观察动态选择工具和行动顺序，直到完成或触发停止条件 |

商品字段齐全、筛选条件固定时，直接按规则过滤便于复核。若规格藏在不同页面、有时要展开选项才能看到价格，事先难以列全路径，允许模型根据反馈调整步骤就有价值。代价是调用次数难预测，前面一步选错也可能把后续搜索带偏。

两种方式可以混用。例如让智能体探索候选商品，由固定程序核对规格、限制总步数，并在购买前要求确认。仅凭“有工具调用”或“有循环”无法判断控制权在谁手里。

## 2. 一次决策里，哪些部件在配合？

沿着图中“详情页 → 工作记忆”看，本轮新证据怎样改变下一步。**观察** 是系统实际读到的环境信息，**动作** 是智能体选择执行的操作。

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

*教学示意，参考 [CoALA 图 4](https://arxiv.org/abs/2309.02427)。箭头表示信息传递或动作执行。图中只画出部分内部操作，写入长期记忆是可选步骤。*

选中 500 毫升后，页面把价格更新为 36 元。模型只读到“36 元”还不够，工作记忆里得同时有“上限 30 元”，才能判断应该换商品。若执行器没能切换规格，先要核对当前选中了哪一款，不能拿旧价格判断新款式。

三种常见框架从不同角度解释这段过程。它们关注的问题不同，模块之间没有严格的一一对应。

| 框架 | 怎样划分 | 如何解释换商品的决定 |
|---|---|---|
| [Xi 等，复旦](https://arxiv.org/abs/2309.07864) | 大脑（Brain）、感知（Perception）、行动（Action） | 感知读出页面，大脑结合目标和记忆推理，行动模块操作浏览器 |
| [Wang 等，人大](https://arxiv.org/abs/2308.11432) | 角色设定（Profiling）、记忆（Memory）、规划（Planning）、行动（Action） | “只给建议的导购”限定角色。记忆保留预算，规划选择另找商品，行动落实搜索 |
| [Sumers 等，CoALA](https://arxiv.org/abs/2309.02427) | 语言智能体认知架构（Cognitive Architectures for Language Agents），按记忆、动作与决策循环组织 | 比较价格会更新当前判断，记录经验会改变以后能检索的内容，点击才会切换外部页面 |

CoALA 把眼前参与决策的信息放在**工作记忆** 中。长期记忆可保存“上次切到大号后价格变了”这段经历（情景记忆）、“同一商品各规格可能不同价”这条知识（语义记忆），或“切换后重新读取选中规格和价格”的可执行方法（程序记忆）。

**内部动作** 包括取回经历、推理和写入记忆。**外部动作** 包括操作浏览器、向用户提问等。区分两者时看操作的对象，例如在草稿上写下“换成大号”只改变了内部记录，浏览器实际选中大号后才能读到对应价格。

## 3. 从提示模型行动，到让模型学会行动

| 研究问题 | 代表工作与进展 |
|---|---|
| 怎样让语言接上环境？ | 2022 年的 WebShop 提供可操作、可判分的购物环境。ReAct（Reasoning and Acting）把推理、行动与观察交错排列，让模型有机会根据新证据改主意 |
| 怎样利用额外的尝试？ | 2023 年的 Tree of Thoughts（思维树）探索多条思路，Reflexion 把上次失败后的建议交给下一次尝试。前者比较候选路径，后者改变重试输入 |
| 交互有多难，怎样衡量？ | WebArena 检查网站结果，SWE-bench 运行代码测试。2024 年的 OSWorld 扩展到桌面应用，τ-bench 追问同一任务重复运行能否次次成功 |
| 能否把决策经验学进参数？ | 2025 年的 Search-R1 把检索穿插在回答中，按最终答案给奖励，训练模型选择搜索时机和查询内容。这种面向智能体多步交互的强化学习称为 Agentic Reinforcement Learning（Agentic RL） |

[Luo 等（2025）](https://arxiv.org/abs/2503.21460) 按构建、协作和演化组织研究。[Wei 等（2026）](https://arxiv.org/abs/2601.12538) 从基础能力、自我演化和群体协作出发，也区分了在上下文中组织推理和通过后训练改进能力这两种方式。

- **在上下文中组织推理** 可以调整模型读到哪些信息、按怎样的顺序比较候选。推理期扩展是其中一种做法，例如多试几条路径、查证后再选，解题时投入更多计算，无须更新模型参数。
- **后训练** 用示范或奖励改变参数，让以后的决策也受益。跨任务积累经验还可以靠更新外部记忆，因此“会自我改进”本身没有说明模型是否重新训练。

多花计算究竟多在哪里？[ReAct 论文图 2](https://arxiv.org/abs/2210.03629) 比较了单独推理与结合检索的方案。思维链（Chain of Thought，CoT）让模型分步推理，自一致性采样（Self-Consistency，SC）让模型独立生成多条推理，再按最终答案投票。

![ReAct 图 2，增加思维链采样次数对问答和事实核验的影响](../../../../99_Assets%20(资源文件)/images/ReAct_Figure2.png)

*Yao 等原图，模型为 PaLM-540B。横轴是 CoT-SC 采样条数，纵轴分别为多跳问答 HotpotQA 的精确匹配率和事实核验 FEVER 的准确率（%）。绿线为单独投票，橙线先尝试 ReAct，蓝线先投票，最高票不足一半时转用 ReAct。红色和紫色虚线分别为单用 ReAct 和 CoT 的基线。*

看左图，橙线在约 5 条样本处已经接近绿线 21 条时的水平。橙线只在 ReAct 达到步数限制仍未给出答案时才转向投票。横轴没有算上检索和读回材料的费用，不能据此推算总成本降到了四分之一。右图紫色虚线与原文表 1 数值不一致，详见 [ReAct 精读](../ReAct/ReAct_paper_notes.md)。

## 4. 四篇笔记怎样衔接？

1. 本篇用购物任务区分控制流程与系统部件。
2. [Agent 基础原理](2_LLM_Agent_Foundations.md) 追踪一次百科问答，解释模型实际看见的上下文、动作执行与训练信号。
3. [工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md) 展开一次行动，比较文本、函数和代码怎样被执行，截图上的目标怎样变成点击，以及多条思路怎样筛选。
4. [记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md) 跨过一次尝试的边界，追踪经验怎样保留，再看怎样验证任务完成、重复成功和成本。

若只想核对 ReAct 一篇论文的图表、实验设置和实现细节，可对照[中文译文](../ReAct/ReAct_Translation.md)、[论文精读](../ReAct/ReAct_paper_notes.md)与[源码笔记](../ReAct/ReAct_code_notes.md)。

## 5. 按问题查论文与实现

| 主题 | 论文或指南 | 作者资料与开源实现 |
|---|---|---|
| 综述 · 基本模块 | [Xi 等](https://arxiv.org/abs/2309.07864) · [Wang 等](https://arxiv.org/abs/2308.11432) · [CoALA](https://arxiv.org/abs/2309.02427) | [复旦论文集](https://github.com/WooooDyy/LLM-Agent-Paper-List) · [人大论文集](https://github.com/Paitesanshi/LLM-Agent-Survey) |
| 综述 · 能力演化 | [Luo 等](https://arxiv.org/abs/2503.21460) · [Wei 等](https://arxiv.org/abs/2601.12538) | [Agent 论文集](https://github.com/luo-junyu/Awesome-Agent-Papers) · [智能体推理论文集](https://github.com/weitianxin/Awesome-Agentic-Reasoning) |
| 基础循环 · 控制流程 | [WebShop](https://arxiv.org/abs/2207.01206) · [ReAct](https://arxiv.org/abs/2210.03629) | [WebShop 环境](https://github.com/princeton-nlp/WebShop) · [ReAct 示例](https://github.com/ysymyth/ReAct) · [Lilian Weng 图解](https://lilianweng.github.io/posts/2023-06-23-agent/) |
| 动作与工具 · 调用和评测 | [Toolformer](https://arxiv.org/abs/2302.04761) · [Gorilla](https://arxiv.org/abs/2305.15334) · [ToolLLM](https://arxiv.org/abs/2307.16789) · [StableToolBench](https://arxiv.org/abs/2403.07714) | [Gorilla](https://github.com/ShishirPatil/gorilla) · [Berkeley 函数调用榜 BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) · [ToolBench](https://github.com/OpenBMB/ToolBench) · [StableToolBench](https://github.com/THUNLP-MT/StableToolBench) |
| 动作与工具 · 代码和接口 | [CodeAct](https://arxiv.org/abs/2402.01030) · [OpenHands](https://arxiv.org/abs/2407.16741) · [SWE-agent](https://arxiv.org/abs/2405.15793) | [代码动作](https://github.com/xingyaoww/code-act) · [开发平台](https://github.com/OpenHands/OpenHands) · [编程接口](https://github.com/SWE-agent/SWE-agent) |
| 规划与反思 · 比较与纠错 | [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Graph of Thoughts](https://arxiv.org/abs/2308.09687) · [Reflexion](https://arxiv.org/abs/2303.11366) · [Huang 等的自纠错对照](https://arxiv.org/abs/2310.01798) | [树搜索](https://github.com/princeton-nlp/tree-of-thought-llm) · [反思与重试](https://github.com/noahshinn/reflexion) |
| 记忆 · 经历、上下文与技能 | [Generative Agents](https://arxiv.org/abs/2304.03442) · [MemGPT](https://arxiv.org/abs/2310.08560) · [Voyager](https://arxiv.org/abs/2305.16291) | [小镇模拟](https://github.com/joonspk-research/generative_agents) · [Letta](https://github.com/letta-ai/letta) · [技能库](https://github.com/MineDojo/Voyager) |
| 训练与评测 · 学习搜索、操作网页 | [Search-R1](https://arxiv.org/abs/2503.09516) · [WebArena](https://arxiv.org/abs/2307.13854) · [VisualWebArena](https://arxiv.org/abs/2401.13649) | [搜索训练](https://github.com/PeterGriffinJin/Search-R1) · [网页环境](https://github.com/web-arena-x/webarena) · [视觉网页环境](https://github.com/web-arena-x/visualwebarena) |
| 训练与评测 · 任务验证、稳定性与成本 | [SWE-bench](https://arxiv.org/abs/2310.06770) · [OSWorld](https://arxiv.org/abs/2404.07972) · [τ-bench](https://arxiv.org/abs/2406.12045) · [AI Agents That Matter](https://arxiv.org/abs/2407.01502) | [代码测试](https://github.com/SWE-bench/SWE-bench) · [桌面环境](https://github.com/xlang-ai/OSWorld) |

> [!info]- 补充索引 · 工具接入与多智能体
> [模型上下文协议（Model Context Protocol，MCP）](https://modelcontextprotocol.io/) 统一应用连接工具与数据源的方式。多智能体协作可对照 [MetaGPT](https://arxiv.org/abs/2308.00352) 的角色分工（[仓库](https://github.com/FoundationAgents/MetaGPT)）和 [AutoGen](https://arxiv.org/abs/2308.08155) 的对话协作（[仓库](https://github.com/microsoft/autogen)）。
