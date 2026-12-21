---
type: overview-note
tags: [nlp, agent, language-model, retrieval, fine-tuning, reinforcement-learning]
status: done
aliases: [LLM Agent 基础, 语言模型智能体入门]
---
# 从语言模型到 Agent，谁决定下一步？

[智能体研究](../_Agents_Hub.md) · [工具学习与搜索](LLM_Agent_Tool_Learning_and_Search.md) · [记忆、反思与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md)

> [!abstract] 一次搜索失败之后
> 查找 `Front Row`，系统只返回几个相似的标题。看到其中的 `Front Row (software)`，模型改用这个更具体的名字继续查。**谁发出了搜索请求？谁知道当前打开哪一页？谁判断最后答对了？** 把这三个问题分开，就能读懂一个语言模型智能体的大部分交互过程。

本页先跟完一次问答，再沿着程序找出观察和奖励的来源，最后看模型如何从交互中学习。另两篇沿用同一道题，分别讨论**还有哪些动作可选**和**走过的步骤留下了什么**。每篇末尾的研究问题均为待验证的假设。

## 1. 模型写出一行字后，谁把它变成动作？

大语言模型（LLM）把输入编码成一串 token。一个 token 可以是一个词、词的一部分或标点。以自回归模型为例，给定已读到的内容，它为下一个 token 分配概率，选出一个，再接着生成。这样可以写出答案，也可以写出 `Search[Front Row]`。到此为止，维基百科还没收到请求。

要让这行字产生效果，程序要和模型约定**动作接口**。例如，`Search` 表示查条目，方括号内是查询词。程序解析出动作名和参数，检查能否执行，调用搜索工具，把返回结果交给模型。此时模型才能依据这次查询决定要不要再查。用 JSON 传参也能表达同一件事，格式正确只能说明请求可解析。

这里把**智能体（Agent）**理解为围绕目标、依据观察选择动作的系统。模型在其中承担决策工作，外围程序管理上下文、执行和停止条件。**环境**是它能观察和作用的对象，例如一个带有当前页面和查找游标的百科浏览器。**工具**给出与环境交互的具体能力。打开条目改变了浏览器状态，原词条的内容可以保持不变。

```mermaid
flowchart TD
    Q["目标与初始观察"] --> C["程序整理这次给模型的上下文"]
    C --> L["语言模型生成候选动作"]
    L --> P{"程序检查并分派"}
    P -->|请求无效| X["返回错误说明"]
    P -->|工具调用| E["环境执行并改变状态"]
    E --> O["返回观察、奖励与结束标志"]
    X --> D{"任务结束或达到上限？"}
    O --> D
    D -->|否，记录动作和反馈| C
    D -->|是| Z["记录结果与停止原因"]
    P -->|提交答案| F["环境接收答案并判分"]
    F --> Z
```

图中画的是有参考答案的问答环境。现实任务可能只返回一张新网页，没有现成的奖励。图中的回路称为**闭环**，即执行结果能影响后续决策。并非每道题都要绕很多圈，证据足够时第一步就可以提交答案。

| 处理同一问题的方式 | 如果第一次只返回同名候选，谁决定下一步？ |
|---|---|
| 直接问答或纯文本思维链（CoT） | 这两种设定里没有外部搜索，模型只能沿已有文本继续生成 |
| 固定的一次检索增强生成（RAG） | 程序规定检索一次，模型读结果作答。再检索需要额外机制 |
| 固定工作流 | 程序可以写好“未命中就取第一项”，反馈参与控制，分支规则由人指定 |
| ReAct 式问答 | 模型读到候选标题和原题，在允许的动作里重新选择查询、页内查找或提交 |

这些机制可以组合。例如，智能体可把检索增强生成当作获取证据的一环。判断设计时，先问**哪些选择交给了模型，哪些选择写在了程序里**。背景可查 [[transformer_notes|Transformer]] 与 [[RAG综述|检索增强生成]]。

## 2. 同样查了三次，为什么一个答对、一个答错？

> Apple Remote 最初是为控制某个程序而设计的。除了 Apple Remote，还有什么设备能控制那个程序？

这是 [ReAct 图 1 上半部分](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 的问题。它缺了一个中间实体。要先把遥控器连到**程序**，再把程序连到**另一种控制设备**。下表按图 1d 保留四个动作，中文归纳每一步的作用。图中观察有省略，表中不补写网页原文。

| 步 | 模型提出的动作 | 图中能看到的反馈或结果 | 这一步解开了哪个疑问？ |
|---|---|---|---|
| 1 | `Search[Apple Remote]` | 观察提到最初用于控制 Front Row 媒体中心程序 | 得到程序名，尚缺另一种控制方式 |
| 2 | `Search[Front Row]` | 未直接命中。相似标题包括 Front Row Motorsports、Front Row (software) 等 | 结合上一步的“程序”可以排除赛车队 |
| 3 | `Search[Front Row (software)]` | 观察开头说明它是已停止开发的媒体中心软件，后文省略 | 确认查到的软件身份。图中到第 4 条思考才完整写出两种控制方式 |
| 4 | `Finish[keyboard function keys]` | 图中标为正确 | 排除题目已给的 Apple Remote，提交键盘功能键 |

图 1c 的 **Act-only** 也做了前三个搜索，最后却提交 `Finish[yes]`。两个系统都能执行动作，Act-only 省去了显式的中间推理文本。图 1b 的 **CoT** 写出了推理过程，却从一开始就把程序猜成 Apple TV。单看图里的答错表现，前者需要核对题目要求的答案类型，后者需要核对中间实体。给两者都多加一次搜索，未必能解决各自的问题。

在这个问答例子里，**Thought** 是模型写给后续生成使用的中间文字，**Action** 是交给程序的动作，**Observation** 是执行后由环境返回的观察。中间文字可以归纳证据，也可能猜错。仅凭图中被压缩的第三条观察，不能断言网页逐字写了“键盘功能键”。核查证据需要完整返回文本或对应网页快照。

> [!note] 一个例子能说明机制，平均效果要看对照组
> [ReAct 表 1](https://arxiv.org/pdf/2210.03629v3#page=5) 使用 PaLM-540B 做提示实验。HotpotQA 精确匹配率为 Act 25.7%、ReAct 27.4%、CoT 29.4%。加入显式推理的 ReAct 在这组实验里超过 Act，仍低于 CoT。工具可能纠正错误前提，也可能返回无关文本、消耗步数。仅凭这张表无法分离每种原因的影响。

## 3. 为什么屏幕上看见的内容和当前页面会不同？

把第 2 步暂停。屏幕上有 `Front Row (software)` 这个标题。**此时直接在页内查找，会查到哪一页？**

先区分四份信息。以下把图 1 的动作代入作者公开的程序，假设搜索依次走“成功载入条目”和“只返回候选”两个分支。这是静态推演，论文图没有展示程序内部变量。

| 名称 | 存放什么 | 第 2 步结束时的例子 |
|---|---|---|
| 环境状态 $s$ | 决定后续行为所需的信息，可包含未展示的全文、游标等 | 缓存页仍是 Apple Remote，另有新的候选列表 |
| 观察 $o$ | 本次交互向智能体展示的部分 | 未命中的提示与相似标题 |
| 交互历史 $h$ | 截至当前收到的观察和执行过的动作等 | 原题、两次查询及各自的结果 |
| 模型上下文 $c$ | 此次实际送入模型的内容，可能加入规则、示例或压缩过的历史 | 指令、示例、原题、前两轮文字和下一轮的起始标记 |

程序里的 `page` 和 `obs` 分开存放。[搜索分支](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L98-L122) 只在成功装载条目时重建 `page`、清空查找状态。若只拿到相似标题，它更新 `obs`，保留旧页。[页内查找](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L137-L147) 则在当前缓存页上按关键词逐条返回匹配句。

**换一步试想。** 假如第 3 步改成 `Lookup[keyboard]`，它会查 Apple Remote 那一页。哪怕返回“没有更多结果”，也无法据此断定 Front Row 软件页没提键盘。如果此前根本没打开过条目，同一串候选标题后面就可能连旧页都没有。这是**部分可观测**的一个例子。两次观察看起来相同，执行同一动作的后果仍可能不同。

### 用一行符号读懂论文里的交互

把题目记为 $g$，初始观察记为 $o_0$。用第 $t$ 次决策前的历史 $h_{t-1}$ 构造上下文，再由策略选择动作。**策略**就是在给定信息下如何选动作的规则，用概率表示可以写成

$$
c_t = C(g,h_{t-1}),\qquad a_t \sim \pi_\theta(\cdot\mid c_t),\qquad
(s_t,o_t,r_t,d_t)\sim E(\cdot\mid s_{t-1},a_t).
$$

$C$ 负责整理输入，$\theta$ 是模型参数，$E$ 表示环境的响应规律。这里把生成文字、解析为动作合在 $\pi_\theta$ 里。读作“依据当前能看到的内容选动作，再由环境决定新状态、观察、奖励和结束标志”。若 $o_0$ 已经包含题目，构造输入时只需放一次。

从任务开始到结束的一次交互叫一个**回合**（episode）。把每一步连起来就有了**轨迹**（trajectory），例如 $(o_0,a_1,r_1,o_1,\ldots,a_T,r_T,o_T)$。上表的 $a_2$ 是查询 Front Row，$o_2$ 是未命中与候选标题。轨迹可以另记思考、时间和停止原因，通常拿不到完整的 $s_t$。历史是进行到某一步时已走过的部分。长回合中，怎样把有用的历史放回上下文，见 [记忆与反思](LLM_Agent_Memory_Reflection_and_Evaluation.md)。

## 4. 一轮交互有几种“停”？

顺着作者的 [HotpotQA 主循环](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115) 看一次真实的控制权交接。下列摘录保留关键语句，略去格式修复、观察清理、打印和计数。公开 notebook [调用 GPT-3 的 `text-davinci-002`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L21-L32)，与表 1 的 PaLM 实验分开看。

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

1. **停止这次生成。** `stop` 让模型在观察正文前交还控制权。比如解析出 `Search[Front Row]`，程序将首字母改为小写并执行。下一次模型调用通过 `prompt += step_str` 才能读到真实结果。
2. **结束这个回合。** [底层环境](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L148-L160) 收到 `finish[yes]` 就保存答案并置 `done=True`。[任务包装器](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L109-L134) 另行规范化提交答案和参考答案，比对后返回奖励。答错照样结束。
3. **预算用完。** 最多跑 7 轮，仍未结束就由程序额外提交空答案。若模型输出格式异常，一轮还可能再调用模型补出动作。统计成本时要区分循环轮数、模型调用次数和环境动作次数。

搜索没有命中时，奖励 $r$ 可以是 0，候选标题却很有用。反过来，终点得到 1，只说明这个判分器接受了答案，无法指出第几次搜索最有价值。这里循环把观察写进提示，奖励数值本身没有单独拼进去。最后一条观察虽包含分数，程序随即退出。更多实现细节见 [[ReAct_code_notes|ReAct 源码笔记]]。

## 5. 做完一道题，模型学会了吗？

把同一道题交给一个全新的会话。如果去掉刚才的历史和外部记忆，模型还能受刚才的经历影响吗？沿代码找两处就能回答大半。先找下次调用的输入里多了什么，再找训练程序有没有更新参数。

| 机制 | 交互记录起什么作用 | 哪一项会变？ |
|---|---|---|
| 上下文学习 | 在提示中展示示范轨迹，模型照着格式解决新题 | 输入 $c_t$ 改变，模型参数固定 |
| 带记忆的重试 | 把上次失败和反思保存下来，重试时取回 | 外部记录和输入改变，可保持模型参数固定 |
| 监督微调（SFT）或模仿学习（IL） | 把已有示范当作标签，提高示范输出的概率 | 优化器更新参数，让模型更倾向于复现示范 |
| 强化学习（RL） | 用行动后获得的回报评价动作选择 | 在下面的策略梯度例子中，优化器依评价更新决策模型 |

### 5.1 同一段文字，放进输入还是当成预测目标？

[ReAct 第 3.2 节](https://arxiv.org/pdf/2210.03629v3#page=5) 分别研究了提示与微调。提示实验把人工示范放进上下文。微调实验则从生成结果中取出 3,000 条答案正确的轨迹，让较小的 PaLM 用题目预测整条轨迹，包括思考、动作和观察。即使终点答案正确，途中仍可能有无效搜索，筛选终点无法保证每一步都值得模仿。

同一串文字可以有两种训练用途。若把观察正文也设为预测目标，模型会练习预测网页可能返回什么。若只在助手输出位置计算[交叉熵损失](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md)，网页文字仍可作为后续动作的输入。比如在第 2 步把候选标题交给模型，第 3 步只教它写出新的搜索请求。[ToolLLM 的训练实现](LLM_Agent_Tool_Learning_and_Search.md) 展示了怎样在标签里区分角色。实际执行时，决定查到了什么仍要看工具返回。

### 5.2 如果只有最后一步给分，前面的动作怎么学？

看一个能直接查到优化器的例子。[WebShop](https://www.alphaxiv.org/abs/2207.01206?utm_source=alphaxiv-mcp&utm_medium=mcp) 是模拟购物网站，任务包括搜索商品、选择规格和完成购买。ReAct 把它当成提示实验的环境。**下面看的是 WebShop 原论文自己的训练基线**，它把搜索词生成与动作选择分给两个模型，便于看清究竟更新了谁。

1. **准备候选。** 搜索模型 BART 根据购物要求生成查询。在论文的 IL+RL 设定中，BART 冻结，选择器从候选中挑动作。作者的[生成脚本](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/generate_search.py#L11-L33)每条指令生成 10 个候选。[环境代码](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/env.py#L66-L92)在载入这些候选时还会加入原指令，商品页则给出可点击项。
2. **模仿示范。** [数据读取](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_choice_il.py#L145-L185)把某步页面、可选动作和示范所选的下标配成一组。[选择器](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/models/bert.py#L58-L84)用同一个 BERT 分别编码页面和动作，让两者通过注意力交互，再给每个动作打分。假如两页各有 3、2 个动作，合批得到 5 个分数，代码按 `sizes=[3,2]` 拆开，各自归一化，取示范动作的负对数概率计算损失。不同页面的动作不会互相竞争。
3. **从结果更新。** [训练循环](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/train_rl.py#L85-L139)让策略实际行动，记录奖励和结束标志。[回报计算](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L18-L28)从后往前累加折扣奖励，遇到结束标志就切断与下一回合的联系。[参数更新](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L120-L150)重新计算所选动作的对数概率，构造损失，执行反向传播和 `optimizer.step()`。

**手算一次。** 为方便计算，设一个两步任务的奖励依次是 0、1，第二步结束，折扣系数 $\gamma=0.9$。末步回报 $G_2=1$，首步回报 $G_1=0+0.9\times1=0.9$。若模型原先估计在起点通常能得 $V(o_0)=0.6$，这次就比预期好 $0.3$。这个差值是对**优势**的估计。只看策略损失一项，

$$
\mathcal L_{\mathrm{policy},1}=-\underbrace{(G_1-V(o_0))}_{0.3}\log \pi_\theta(a_1\mid o_0).
$$

把优势当成固定权重，最小化这一项会推动所选首步的概率上升。若优势为负，方向相反。这里省略了候选集合、价值学习和熵项。例中数字为教学假设。**第一步没立即得分，仍然可以有训练信号**。难点是一次成功也可能夹杂多余动作，把最终结果分配给早期选择时会有噪声。

值得核对的是 [WebShop 图 4 与第 5.2 节](https://arxiv.org/pdf/2207.01206v4#page=8)。作者在 500 条测试指令上汇总了 3 次试验。由 IL 到 IL+RL，任务分数从 59.9 升到 62.4，成功率从 29.1% 变为 28.7%。前者是平均奖励乘 100，后者只数满分任务。选对种类却选错规格仍可能获得部分分数。这里两个指标的变化方向不同，不能仅凭 0.4 个百分点的差值断定成功率出现了稳定下降。

## 6. 按问题查论文与源码

回到 Apple Remote 一题。**生成了什么，执行了什么，留下了什么，怎么判分，谁在学习？** 按这五个问题读下面的入口，就能知道每篇改变了交互的哪一部分。源码列链接到作者仓库，具体行号和条件在各篇正文。

| 要弄清的问题 | 原论文 | 源码入口 | 讲解 |
|---|---|---|---|
| 下一次生成怎样读到刚才的搜索结果？ | [ReAct · ICLR 2023](https://www.alphaxiv.org/abs/2210.03629?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`webthink`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L85-L115) | 本页第 2–4 节、[精读](../ReAct/ReAct_paper_notes.md) |
| 奖励如何进入梯度？ | [WebShop · NeurIPS 2022](https://www.alphaxiv.org/abs/2207.01206?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`Agent.update`](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/agent.py#L120-L150) | 本页第 5 节 |
| 怎样学会调用工具，失败后怎样回退？ | [ToolLLM · ICLR 2024](https://www.alphaxiv.org/abs/2307.16789?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`DFS.py`](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py) | [工具与搜索](LLM_Agent_Tool_Learning_and_Search.md) |
| 多个备选思路如何竞争有限的搜索预算？ | [Tree of Thoughts · NeurIPS 2023](https://www.alphaxiv.org/abs/2305.10601?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`bfs.py`](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py) | [工具与搜索](LLM_Agent_Tool_Learning_and_Search.md) |
| 上次失败如何影响下一次尝试？ | [Reflexion · NeurIPS 2023](https://www.alphaxiv.org/abs/2303.11366?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`ReactReflectAgent.run`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L292-L330) | [记忆与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 哪些旧记录会重新进入上下文？ | [Generative Agents · UIST 2023](https://www.alphaxiv.org/abs/2304.03442?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`new_retrieve`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L218-L269) | [记忆与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 怎样检查网页任务的结果？ | [WebArena · ICLR 2024](https://www.alphaxiv.org/abs/2307.13854?utm_source=alphaxiv-mcp&utm_medium=mcp) | [`evaluators.py`](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L336-L371) | [记忆与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md) |
| 截图怎样成为决策输入？ | [VisualWebArena · ACL 2024](https://www.alphaxiv.org/abs/2401.13649?utm_source=alphaxiv-mcp&utm_medium=mcp) | [多模态提示](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322) | [记忆与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md) |

## 7. 告诉模型当前在哪一页，能减少引错证据吗？

**已有证据。** 第 3 节的搜索分支能产生“新候选、旧页面”并存的情况。由源码能推出下一次 `Lookup` 查哪一页。模型是否会误用结果，错误出现得有多频繁，仍需验证。

**假设与机制。** 旧页可能还有用，直接清空会让回查旧证据更费力。可以在成功载入条目时记录唯一的页面标识和标题，失败时保留它们。在 `search_step` 返回的观察中分列本次查询、是否换页和当前页，`Lookup` 返回的句子附同一页面标识。例如“查询 Front Row，返回候选，当前页仍为 Apple Remote”。检验的是模型能否利用**可见的来源信息**纠正下一步，先固定模型参数。

**最小验证。** 用固定页面快照构造 10 对任务，每对共享未命中的查询与候选，一题需要换到新页找证据，另一题需要回查旧页。让两页都有关键词且给出不同事实。比较原接口、只补等长通用提醒、明确标注当前页、未命中即清空旧页四种处理。固定模型、工具调用上限和解码设置，在每种处理下都要求提交答案和证据句。由快照核对实际来源，分别统计错页引用次数、答对题数和额外查询次数。

**预期收益与反证。** 若明确标页比通用提醒更少错引，又比清空旧页少查几次，才支持保留状态并显示来源。若两种提示表现相同，收益可能仅来自提醒模型复查。若页面标题直接泄露答案，换成不含答案的编号并保留编号与已访问页的对应关系再比较。小样本只能筛查这种错误是否值得继续研究。

另四个问题分别讨论[何时调用工具、如何保留有用的搜索分支](LLM_Agent_Tool_Learning_and_Search.md)和[反思能否超过普通重试、判分器会漏掉哪些额外改动](LLM_Agent_Memory_Reflection_and_Evaluation.md)。以上是基于论文、现有笔记和作者源码的分析及假设，未运行实验。
