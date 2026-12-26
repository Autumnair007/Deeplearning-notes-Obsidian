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

> [!abstract] 一只标着“24 元起”的杯子
> 购物助手在搜索列表里看到了价格，却还不知道这个价格对应哪种容量。跟着它查一次价，就能看出语言模型、程序和商城各自做了什么。

## 1. 大语言模型在智能体中的职责

### 1.1 从自然语言指令到可执行的请求

用户想找一个蓝色杯子，至少能装半升水，价格不超过 30 元。

半升就是 500 毫升。助手搜到一只标着“24 元起”的蓝色杯子，打开详情页，发现 24 元对应的是 350 毫升的小号。500 毫升的杯子卖多少钱，还得再查一步。

1. **模型提出操作。** 切换到 500 毫升。
2. **程序执行操作。** 程序点击对应选项，商城页面更新为“500 毫升，36 元”。
3. **模型根据结果继续选择。** 程序把新报价和用户的要求一起交给模型。36 元超出了预算，模型决定回到列表，查看下一件商品。

如果页面显示的是 28 元，容量和颜色也都符合要求，助手就可以把这只杯子推荐给用户。**同一个请求，查到的价格不同，下一步也就不同。**

这种围绕目标采取行动、根据返回结果决定下一步的系统称为智能体（Agent）。这里由大语言模型（Large Language Model，LLM）参与决策。模型提出操作，程序执行，再把结果送回模型，这样就形成了一个**控制循环**。

> [!note]- 程序怎样把“至少半升”变成查询参数
> 在程序里，“至少半升”和“不超过 30 元”可以写成查询参数 `min_capacity_ml=500` 和 `price_max=30`。模型根据接口说明填写参数，执行器检查权限、参数和预算，随后访问商城。库存和价格可能变化，下一次调用还要带上已选规格与最新结果。
>
> 语言模型怎样写出请求，见 [LLM 基础与推理](../../1_NLP_Theory%20(理论)/LLM(大语言模型)/1_LLM_Foundations_and_Inference.md)。预训练帮助模型理解“半升”等表达，指令微调和偏好学习能提高它遵循要求的能力。训练实例见 [InstructGPT](https://arxiv.org/abs/2203.02155) 和 [LLM 训练与对齐](../../1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md)。

### 1.2 工作流与自主智能体的控制权分配

上面的购物场景参考了 [WebShop 图 1](https://arxiv.org/abs/2207.01206)。如果由程序规定“逐件查价，超预算就换下一件”，也能得到同样的结果。区别在于，遇到规格缺失、页面打不开或一件都不合适时，谁来决定接下来怎么办。

[Anthropic 的工程指南](https://www.anthropic.com/engineering/building-effective-agents) 按照谁控制执行路径来区分工作流和自主智能体。两者都能使用具备检索、工具调用与记忆接口的**增强型语言模型**（Augmented LLM）。下表沿用这一定义，其他文献中的 Agent 一词也可能泛指两类系统。

| 控制方式 | 在商城任务中的做法 | 决策范围 |
|---|---|---|
| 工作流（Workflow） | 程序取前十件商品、逐件提取规格、按规则过滤，没有匹配项就报告结果 | 模型可负责分类、抽取或路由等局部决策。程序预先限定了路径和分支条件 |
| 自主智能体（Autonomous Agent） | 模型看到低价仅适用于小号后，决定先切换规格查价，超预算再退回或改写查询 | 模型根据新观察决定下一步操作，也可以主动提交结果。程序仍可限制可用工具和步数 |

若商品字段齐全、筛选规则固定，用代码逐项核对就能完成任务。若规格藏在不同层级的页面中，操作路径又随商品变化，就值得考虑让模型根据返回结果选择下一步。选型还取决于反馈质量、出错代价和资源预算。

| 选型因素 | 更适合预设工作流 | 适合让模型动态选择动作的条件 |
|---|---|---|
| 路径可预测性 | 操作顺序与分支条件明确 | 待查的页面和字段要根据上一步结果确定 |
| 反馈可验证性 | 各步骤有固定的验收规则，要求逐项复核 | 环境能返回足以指导下一步的价格、状态或错误信息 |
| 成本与延迟 | 每次任务的响应时间和费用要控制在较小范围内 | 在预算上限内允许调用次数、词元消耗和耗时随任务变化 |
| 容错条件 | 操作代价高，需要按固定程序审批 | 可以在只读接口或沙箱中尝试，出错后能够恢复或中止 |

同一个系统也可以混用两种方式。例如允许模型在受限步数内选择要查看的商品，再由程序核对价格和规格，并在真正下单前要求人工确认。

### 1.3 检索增强生成与控制流程

[检索增强生成（Retrieval-Augmented Generation，RAG）](../../1_NLP_Theory%20(理论)/Retrieval_Augmented_Generation(检索增强生成)/RAG综述.md)关注生成时如何利用检索到的外部材料。工作流与自主智能体的划分关注谁来决定何时检索、检索什么以及结果是否足够。因此，工作流和自主智能体都可以使用 RAG。

例如，程序固定检索一次商品说明，模型据此回答“有哪些容量可选”，这就是一条简单的 RAG 工作流。如果允许模型看到“大号单独定价”后自行查询相应规格，再决定继续搜索还是报告结果，检索就成为智能体可以选择的动作。反过来，一个只操纵模拟器、根据回传读数调节设置的智能体，也可以完全不检索外部文档。

## 2. 观察、记忆与决策循环

切换规格时，智能体发出一次点击操作，商城随后返回显示新价格的页面。前者是智能体选择的**动作**（Action），后者是它从环境中获得的**观察**（Observation）。下图沿着“观察 → 工作记忆 → 决策 → 执行器”展示一次报价如何影响后续选择。

```mermaid
flowchart TD
    G["目标<br/>蓝色，至少 500 毫升<br/>不超过 30 元"] --> W["工作记忆<br/>目标、所选规格、报价"]
    E["商城环境<br/>详情页和价格"] -->|观察| W
    W --> D["决策<br/>比较规格和价格"]
    D -->|外部动作| A["执行器<br/>切换规格或商品"]
    A --> E
    D -->|写入经验| M["长期记忆<br/>以往的购买经验"]
    M -->|按需取回| W
    D -->|满足要求或次数用尽| F["停止<br/>报告结果或未满足的条件"]
```

*教学示意，参考 [CoALA 图 4](https://arxiv.org/abs/2309.02427)。箭头表示信息传递或动作执行。图中仅示意部分内部操作，写入长期记忆为可选步骤。*

假如点击后页面仍显示“350 毫升，24 元”，就不能把 24 元当作大号的报价。图中从商城环境返回工作记忆的箭头代表这次检查。只有读到选中的规格和对应报价，才能与用户的要求逐项比较。

> [!note]- 延伸阅读 · 三篇文献怎样解释“换商品”这个决定
> 同一个“换商品”的决定，可以从三个角度分析。下表列出三篇文献的模块划分，最后一列是对购物任务的解释。
>
> | 框架 | 核心划分 | 如何解释“换商品”这一决定 |
> |---|---|---|
> | [Xi 等，复旦](https://arxiv.org/abs/2309.07864) | 大脑（Brain）、感知（Perception）、行动（Action） | 感知读取网页内容，大脑结合目标与记忆完成比较推理，行动模块操作浏览器跳转 |
> | [Wang 等，人大](https://arxiv.org/abs/2308.11432) | 角色设定（Profiling）、记忆（Memory）、规划（Planning）、行动（Action） | “只提供建议的导购”限定行为边界。记忆保持预算与浏览记录，规划决定更换商品，行动发起新搜索 |
> | [Sumers 等，CoALA](https://arxiv.org/abs/2309.02427) | 语言智能体认知架构（Cognitive Architectures for Language Agents），围绕记忆、动作与决策循环组织 | 比较价格属于内部推理，记录教训改变后续可检索的记忆，点击按钮才会真正改变外部网页状态 |

[CoALA](https://arxiv.org/abs/2309.02427) 把当前决策直接使用的信息称为**工作记忆**（Working Memory）。例如，页面刚返回的 36 元报价要与 30 元的预算上限同时出现在决策依据中。任务结束后，系统还可以把有用的信息留作**长期记忆**（Long-Term Memory）。

同一段交互能留下不同形式的记忆。“这只杯子切到大号后涨到了 36 元”记录了一次具体经历，属于情景记忆（Episodic Memory）。“同一商品的不同规格可能分别定价”是从经历中归纳的一般知识，属于语义记忆（Semantic Memory）。如果把“切换规格后先核对选中项，再读取价格”写成可执行流程，这段程序就成了程序记忆（Procedural Memory）的一部分。模型通过训练掌握的操作技能也可归入这一类。

CoALA 还区分**内部动作**与**外部动作**。检索自己的记忆、推理和整理笔记可以只改变智能体内部的记录。点击网页或向用户提问则会与外部环境交互。两者都可以通过函数调用实现，所以判断时要看调用作用于哪一侧。写下“切换到大号”只记录了意图，页面是否已切换还需要从新的观察中确认。跨回合的记忆检索见[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)。

## 3. 推理期计算与策略学习

如果购物助手把小号报价误报成大号价格，可以修改本次决策依据，也可以用这类错误训练模型。两种做法可以组合使用。下表按研究问题列出代表工作，年份按预印本首次公开时间标注。

| 研究问题 | 代表工作 |
|---|---|
| 环境交互 | 2022 年的 [WebShop](https://arxiv.org/abs/2207.01206) 提供了可操作、可自动判分的模拟购物环境。[ReAct](https://arxiv.org/abs/2210.03629)（Reasoning and Acting）将推理、行动与观察交错排布，使模型能够依据实时返回的新证据修正计划 |
| 推理时的搜索与重试 | 2023 年的 [Tree of Thoughts](https://arxiv.org/abs/2305.10601)（思维树）在多条候选思路间显式搜索与筛选。[Reflexion](https://arxiv.org/abs/2303.11366) 则把失败轨迹提炼成文字反思，注入下一次重试的上下文 |
| 任务评估 | [WebArena](https://arxiv.org/abs/2307.13854) 检查自托管拟真网站的状态变化，[SWE-bench](https://arxiv.org/abs/2310.06770) 用真实仓库的单元测试验证代码补丁。2024 年的 [OSWorld](https://arxiv.org/abs/2404.07972) 扩展至完整桌面操作系统，[τ-bench](https://arxiv.org/abs/2406.12045) 用 $\mathrm{pass}^k$ 衡量同一任务独立执行 $k$ 次全部成功的概率 |
| 策略学习 | 2025 年的 [Search-R1](https://arxiv.org/abs/2503.09516) 将多轮检索穿插进生成过程，按最终答案的匹配结果提供奖励，训练模型自主决定搜索时机与查询词。这类面向多步交互的强化学习通常称为 **Agentic Reinforcement Learning（Agentic RL）** |

[Luo 等（2025）](https://arxiv.org/abs/2503.21460) 从构建、协作与演化梳理智能体研究，[Wei 等（2026）](https://arxiv.org/abs/2601.12538) 则从基础能力、自我演化与群体协作讨论推理。以误用小号价格为例，下一次决策的变化可能来自两处。

- **推理时改变输入或计算过程。** 把“先核对所选规格再读价格”写入记忆，下一次取回这条提醒。也可以多查几件候选商品，比较之后再推荐。两种做法都会改变模型可用的证据，模型权重保持不变。按题目难度分配推理预算的研究见 [Snell 等](https://arxiv.org/abs/2408.03314)。
- **训练时改变模型参数。** 给出正确操作示范做监督微调（SFT），或者让模型探索不同策略，按实际选中商品的规格与价格给分。若目标是比较两份推荐解释的质量，还可以收集偏好对。示范、偏好和环境奖励可以按任务组合，训练顺序取决于数据与目标。

基于可验证奖励的强化学习（Reinforcement Learning with Verifiable Rewards，RLVR）描述的是**如何获得训练信号**，多轮智能体强化学习描述的是**策略如何与环境交互**。检查一道算术题的最终结果可以用可验证奖励，即使没有调用任何工具。训练购物助手时也可以结合规则判分和人类偏好。相关算法与例子见 [LLM 训练与对齐](../../1_NLP_Theory%20(理论)/LLM(大语言模型)/2_LLM_Training_and_Alignment.md)。

### 3.1 ReAct 与自一致性采样的实验对照

增加推理期计算既可以多生成几份候选答案，也可以调用工具查证。[ReAct 论文图 2](https://arxiv.org/abs/2210.03629) 比较了这两种做法及其组合。思维链（Chain of Thought，CoT）提示让模型仅凭已有知识分步推理。自一致性采样（Self-Consistency，SC）独立生成多条思维链，选取得票最多的答案。

![ReAct 图 2，增加思维链采样次数对问答和事实核验的影响](../../../../99_Assets%20(资源文件)/images/ReAct_Figure2.png)

*Yao 等原图，模型为 PaLM-540B。横轴是 CoT-SC 采样条数，纵轴分别为多跳问答 HotpotQA 的精确匹配率和事实核验 FEVER 的准确率（%）。绿线为单独投票，橙线先尝试 ReAct，蓝线先投票，最高票不足一半时转用 ReAct。红色和紫色虚线分别为单用 ReAct 和 CoT 的基线。*

左图中，橙线对应的方法先用 ReAct 检索作答，达到步数上限仍未提交答案时才改用 CoT-SC。橙线在约 5 次采样处就达到了绿线纯投票 21 次的水平。这里的横轴只计 CoT 采样次数，没有计入检索、读取观察和生成动作的开销。比较总成本还需要记录工具调用和词元消耗。

右图的紫色 CoT 虚线约为 59.3%，与论文表 1 的 56.3% 不符。引用具体成绩时应注明取值来源，详见 [ReAct 精读](../ReAct/ReAct_paper_notes.md)。

## 4. 专题阅读路径

从[基础原理](2_LLM_Agent_Foundations.md)中的百科问答开始，可以追踪同一条观察怎样改变下一次搜索，以及一条轨迹怎样变成训练样本。若关心动作如何落地、失败后怎样换路，可接着读[工具学习与规划搜索](3_LLM_Agent_Tool_Learning_and_Search.md)。要比较重试前后的效果，则在[记忆、反思与评估](4_LLM_Agent_Memory_Reflection_and_Evaluation.md)中对照反馈来源、成功率和调用成本。

若只想针对 ReAct 一篇论文核对图表、实验设定与源码细节，可直接对照[中文译文](../ReAct/ReAct_Translation.md)、[论文精读](../ReAct/ReAct_paper_notes.md)与[源码笔记](../ReAct/ReAct_code_notes.md)。

## 5. 参考论文与实现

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
> [模型上下文协议（Model Context Protocol，MCP）](https://modelcontextprotocol.io/) 统一应用连接工具与数据源的方式。多智能体协作可对照 [MetaGPT](https://arxiv.org/abs/2308.00352) 的角色分工（[仓库](https://github.com/FoundationAgents/MetaGPT)）和 [AutoGen](https://arxiv.org/abs/2308.08155) 的对话协作（[已归档的仓库](https://github.com/microsoft/autogen)）。
