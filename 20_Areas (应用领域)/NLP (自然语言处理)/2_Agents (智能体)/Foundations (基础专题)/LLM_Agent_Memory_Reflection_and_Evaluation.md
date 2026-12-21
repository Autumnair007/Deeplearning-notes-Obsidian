---
type: overview-note
tags: [nlp, agent, language-model, retrieval]
status: done
aliases: [Agent 记忆、反思与评估]
---
# Agent 的记忆、反思与评估

[智能体研究](../_Agents_Hub.md) · [Agent 基础](LLM_Agent_Foundations.md) · [工具学习与搜索](LLM_Agent_Tool_Learning_and_Search.md) · [ReAct 论文笔记](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md)

[ReAct 图 1](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 里有两条轨迹，前三次搜索完全相同。一条最后回答 `yes`，另一条回答 `keyboard function keys`。两边都搜到了软件名，为什么只有一边答对？如果把失败的那条再运行一次，给它看什么才有帮助？

> [!abstract] 读一条轨迹时，先找出三处信息
> **决策时读到了什么？** 这决定了模型有机会用哪些证据。**失败后留下了什么？** 这决定了下一次尝试从哪里开始。**由谁确认成功？** 这决定了系统有理由在什么时候停下来。

## 1. 一次尝试之内，工作记忆要保住什么？

问题是“除了 Apple Remote，还有什么设备能控制它最初为之设计的程序？”下表按图 1 的 ReAct 一列转述。右栏是为了说明状态变化写的简记，原系统直接把轨迹接到提示中。

| 已执行的动作 | 观察带来的信息 | 下一步仍然需要记住什么 |
|---|---|---|
| `Search[Apple Remote]` | 最初控制的是 Front Row 媒体中心程序 | Front Row 是通往答案的中间线索，最终要找另一种控制设备 |
| `Search[Front Row]` | 没有直接命中，候选中有 `Front Row (software)` | 上一步的“程序”限定了要选哪一个同名条目 |
| `Search[Front Row (software)]` | 图中可见的是软件简介，后文省略 | 仍需从控制方式中排除 Apple Remote，并回答设备名 |

图中完整的“键盘功能键”出现在模型的 Thought 4 和 `Finish[keyboard function keys]`。仅凭图中截短的 Obs 3，无法核对这一句的原始出处。另一条 Act-only 轨迹提交了 `Finish[yes]`。能观察到的是它答错了问题的类型，至于模型究竟为何答错，这一对轨迹无法单独证明。

**工作记忆**指当前尝试里留给后续决策使用的信息。它可以是一段不断增长的文本，也可以是程序维护的几个字段。假如只保存最近一次观察，就算第三步介绍软件的文字很完整，也可能丢掉“另一种设备”这个约束。可以试着把前三步压缩成一句话，再看它能否支持下一步。

> 已定位 Front Row 软件。原问题要找 Apple Remote 之外的控制设备，还缺能直接支持设备名的原文。

这句话保留了目标、已知事实和缺口。压缩也有损失，如果丢掉候选列表，后来发现选错实体时就得重新查。**完整日志存在哪里**和**这次模型调用实际读到哪几行**需要分开查。

## 2. 一次尝试结束后，反馈怎样进入下一次决策？

设想把图中 `Finish[yes]` 的失败交给一个允许重试的问答系统。下面是借用原题的教学改写，ReAct 原图没有这次重试。

| 环节 | 输入与输出 | 谁提供信息 |
|---|---|---|
| 判分 | 提交 `yes`，与参考答案比较，返回错误 | 外部判分器只说明没答对 |
| 反思 | 问题、旧轨迹和错误反馈 → “问句要设备名，上次用了是非回答。提交前检查候选答案的类型，并找出支持它的句子。” | 模型提出一个可检验的失败解释 |
| 重试 | 原问题、反思、新草稿 → 重新查证控制方式，再提交设备名 | 行动模型负责执行，检索工具提供新观察 |
| 复核 | 新答案 → 再次判分 | 仍由独立条件决定成败 |

### 2.1 在 Reflexion 源码里找出重置边界

[Reflexion（NeurIPS 2023）](https://www.alphaxiv.org/abs/2303.11366?utm_source=alphaxiv-mcp&utm_medium=mcp) 把执行任务、评价结果、生成反思分成三个角色。它们可以由程序和不同的模型调用承担。沿作者的 HotpotQA 实现走一次，关键在调用先后。

1. [`ReactAgent.step`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L184-L235) 在同一轮分别请求思考和动作。遇到 `Finish` 时，把答案交给 [`EM`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L373-L390) 统一小写、移除标点和英文冠词、合并多余空白后做精确匹配，将对错写回草稿 `scratchpad`，并把这次尝试标为结束。**结束可以伴随错误。**
2. 外层若再次调用同一对象的 [`ReactReflectAgent.run`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L292-L330)，它先检查上次是否已结束或触及上限，且答案不正确。满足时，默认策略用旧草稿生成反思，追加到 `reflections` 列表。反思模型看到的是[问题、示例和上次尝试](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/prompts.py#L117-L124)，参考答案没有作为单独字段传入。
3. 随后进入父类的 [重置逻辑](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L246-L259)。默认清空草稿、复位步数和结束标志，但保留反思。下一次调用把[示例、反思、问题和新草稿](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/prompts.py#L100-L111)拼到一起。即使新草稿还是空的，模型收到的输入也已改变。

| 只改哪部分 | 重试时能依赖什么 | 容易忽略的代价 |
|---|---|---|
| 只重试，题目和提示不变 | 重新采样带来的差异 | 确定性解码可能原样重演 |
| `LAST_ATTEMPT` | 上次的轨迹，可以重新解释细节 | 长轨迹会占掉当前上下文 |
| `REFLEXION` | 历次文字诊断，更容易看到建议 | 错误诊断也会被重复读到 |
| `LAST_ATTEMPT_AND_REFLEXION` | 上一次轨迹和本次生成的诊断 | 同时支付阅读与生成开销 |

这里的“上一次轨迹”也有边界。[截短函数](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L351-L371)在超出默认 1600 token 时，优先把最长的观察整行替换为占位文字。假如决定答案的恰好是那段长摘录，反思模型能看到当时的判断，却可能看不到核对判断所需的证据。

### 2.2 这算学习吗？

在这条推理路径里，模型参数 $\theta$ 固定。把问题记为 $q$，当前草稿记为 $h_t$，跨次保留的文本记为 $m$，下一个动作依赖于 $p_\theta(a_t\mid q,h_t,m)$。改变 $m$ 即可改变动作分布。论文称之为语言反馈驱动的强化学习，源码中的这一步没有反向传播或优化器更新。如果换成不带这些记录的新对象，先前诊断就不会自动出现在输入里。

还有一个现实条件。这里有参考答案，可以在每次尝试后告诉模型对错。开放问答中往往没有这项服务，模型自称“这次对了”也不能替代外部核验。比较方法时，应注明哪些反馈在推理阶段可见，哪些信息只供最终评分使用。

## 3. 记录多到放不下，长期记忆如何取舍？

Reflexion 的例子只需要跨越同一道题的几次重试。如果智能体每天都在积累观察，全部追加进提示很快就会超出窗口。**长期记忆**在这里指能跨越当前工作上下文、以后还有机会被调回的记录。它的有效范围可能只是同一任务，也可能跨越许多次交互。判断范围要看程序何时保存、读取和清空记录。

[Generative Agents（UIST 2023）](https://www.alphaxiv.org/abs/2304.03442?utm_source=alphaxiv-mcp&utm_medium=mcp) 第 4.2 节举了一个例子。假如有一小时空闲，虚拟角色 Klaus 想和谁一起度过？仅靠原始观察，他选了常常碰面的邻居 Wolfgang。把多条观察归纳起来后，他发现自己和 Maria 都花很多时间做研究，于是基于共同兴趣改选了 Maria。这里的反思从经历中抽出较稳定的关系，即使没有失败信号也能发生。这个例子展示选择如何改变，无法给出唯一正确的人选。

**写入**　可以把“今天在走廊见到 Wolfgang”存成事件，把“Klaus 和 Maria 可能有共同兴趣”存成推断。[反思模块](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/reflect.py#L99-L155)在累计重要性触发条件满足时生成关注的问题，检索相应记录，再生成推断并写回记忆。[证据映射](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/reflect.py#L38-L55)把模型选中的序号转回记录 ID。这样可以回查依据，但编号正确也不保证推断成立。

**读取**　论文第 4.1 节把三个分量分别缩放到 $[0,1]$ 后加权相加。相关性看当前问题和记录文本的向量余弦相似度，重要性来自写入时的模型评分，新近性看距离上次访问经过多久。论文取三个权重均为 1，将能放进上下文的高分记录交给模型。

> [!example] 用两条记录检查“越新分越高”是否成立
> 假设 A 恰好在 24 小时前访问，B 刚刚访问，另外两项得分相同。按论文的小时衰减，A 的原始分是 $0.995^{24}$，B 是 $0.995^0$，所以 B 更高。
>
> 查看公开版 [`new_retrieve`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L218-L269)，记录按 `last_accessed` 从早到晚排为 A、B。[新近性函数](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L132-L152)却以序号 1、2 为指数。若使用[默认衰减系数](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/memory_structures/scratch.py#L57-L60) 0.99，A 得 0.99，B 得 0.9801。只有两条记录时，经最小–最大归一化，A 得 1，B 得 0。**这一项反而偏向较早访问的 A。**
>
> 这条路径还对新近性、相关性、重要性额外乘以 0.5、3、2，并更新入选节点的访问时间。[载入存档](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/memory_structures/scratch.py#L194-L197)可以覆盖默认系数。以上是对指定版本、给定条件的静态推导，无法据此断言论文当年的运行配置，也不能推断所有查询都会选中旧记录。

## 4. 如何判断任务真的成功了？

问答可以交出一个字符串，网页操作却会改变外部世界。假设任务是“在纽约版面发帖询问，在纽约是否需要一辆车”。模型回复“发好了”，编辑框里写好了文字，以及帖子在正确版面上可见，分别代表三个不同阶段。

[WebArena（ICLR 2024）](https://www.alphaxiv.org/abs/2307.13854?utm_source=alphaxiv-mcp&utm_medium=mcp) 用可重置的网站环境检验任务结果。第 3.2 节和表 1 给出的发帖例子会定位最新帖子，检查网址含 `/f/nyc`，再检查正文含 `a car in NYC`。这两个条件能抓到发错版面和只写草稿等错误。若发了两次内容相同的帖子，单看最新一条就可能漏掉重复提交。

| 任务要交付什么 | 对应判分方式 | 仍需注意什么 |
|---|---|---|
| 一个答案 | `string_match` 可按配置检查精确匹配、必要内容或语义近似 | 等义表述可能被严格匹配拒绝 |
| 到达指定页面 | `url_match` 核对网址及相关查询参数 | 到达编辑页不能证明保存成功 |
| 网站上的内容发生变化 | `program_html` 在目标页面定位元素，或调用辅助函数检查内容 | 只能覆盖配置里写明的条件 |

在作者仓库中，[评估入口和组合器](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L336-L371)根据任务配置选择判分器，并把各项得分相乘。对二值条件，任何一项为零都会使整体失败。[内容判分器](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L244-L333)可另外打开目标页面，再按定位规则取值。因此，两条点击顺序不同的轨迹也能同样成功。反过来，若任务要求“只发一次”，就需要单独核验新增帖子的数量。

### 4.1 把重试机会和反思收益分开算

以下数字是算例。10 道题，首轮答对 6 道，余下 4 道各重试一次，其中 2 道转为正确。

| 要回答的问题 | 计算 | 结果 |
|---|---|---|
| 第一次就答对多少 | $6/10$ | 60% |
| 最多两次、判对即停，最终解决多少 | $(6+2)/10$ | 80% |
| 首轮失败后，救回多少 | $2/4$ | 50% |
| 每解决一道题平均用了几次尝试 | $(10+4)/8$ | 1.75 次 |

从 60% 到 80% 同时增加了尝试次数和反馈机会。要分辨反思的价值，应让对照组也获得相同的重试机会。若每次重试前都多调一次反思模型，算例还会增加 4 次模型请求。一次尝试本身可能含多次请求，耗时、输入输出 token、工具调用和费用都应累计，连同一直没做对的题一起计入。另一个实用口径是**在同样总费用或时限下，能解决多少题**。

Reflexion 第 4.2 节图 4(c) 报告，在提供标准支持材料的 CoT (GT) 设置中，相比只保留最近一次轨迹，加入反思后再提高约 8 个百分点。这里已经提供了支持材料，不能把这个数直接当成开放检索的收益。若最终判分只能在所有尝试完成后进行，还要说明系统怎样选出最后交付的答案。“几次里有一次对过”也许高于“实际交付了正确答案”。

### 4.2 换成能看网页的多模态模型，哪些环节变了？

[VisualWebArena（ACL 2024）](https://www.alphaxiv.org/abs/2401.13649?utm_source=alphaxiv-mcp&utm_medium=mcp) 图 2 要求根据参考图找到相应帖子，进入评论区。同一页面上有多个“评论”链接，光看文字很难知道要点哪个。作者采用 Set-of-Marks（SoM）提示，在当前截图上给可交互元素画框、编号。多模态大语言模型（MLLM）可以对照两张图，输出图中的 `click [31]`。

[观察处理器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/browser_env/processors.py#L1121-L1135)生成带标记的截图、编号到位置的映射和文本。[多模态提示构造器](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L284-L322)整理目标、网址、文本观察和上一步动作，再把[页面截图与任务参考图](https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py#L371-L398)一起送入模型。这里的 31 只在当前页面的编号映射中有意义。跨页面记忆更适合保存帖子链接或可识别的内容，再按新观察选动作。成功仍要检查是否进入了目标帖子的评论区。

## 5. 两个可以单独检验的问题

以下是根据论文与源码提出的假设和最小对照，尚未运行实验。

### 5.1 反思有用，还是多试了一次？

**已有证据**　Reflexion 比较过保留轨迹与增加反思。在检索问答中，一次重试还可能受生成随机性、提示长度和额外提醒影响。

**假设与改动**　如果真正有用的是针对本次错误的诊断，那么交换两题的诊断后，纠错率应当下降。可在 `ReactReflectAgent._build_agent_prompt` 组装输入前替换 `reflections_str`。从每条失败轨迹生成一句去除具体答案和实体名的诊断，例如“问的是设备名，不能给是非回答”。记录重试的第一处动作变化、是否纠正答案类型，以及最终精确匹配结果。无需更新参数。

**最小对照**　从可复用的问答日志里取 20 条首轮失败样本，人工标注主要错误类型。每题从相同起点各重试一次，分别不给反思、给本题诊断、给另一题等长但错误类型不同的诊断。固定检索快照、模型、解码设置与动作上限，比较配对纠错数和总成本。前两组衡量增加诊断的净收益，后两组检查内容是否对症。若只有错配组恶化，本题组与无反思组相同，证据只支持错误提示有害。

**收益与风险**　若短诊断就能减少同类错误，可减少重读原轨迹的开销。去掉实体名也可能恰好抹掉多跳题的关键线索，需人工核查改写后的诊断仍有可执行含义。小样本结果只能用来发现机制线索。

### 5.2 目标达成时，额外改动会被漏判吗？

**已有证据**　WebArena 表 1 的发帖判据核对最新帖子的版面和正文，这两项没有描述同一账户还新增了几条帖子。由此能构造反例，实际漏判频率仍未知。

**假设与改动**　对明确要求“只发一次”的任务，在 `EvaluatorComb` 旁加入一项独立核验。输入为任务约束、操作前后的帖子 ID、作者和版面，输出为“目标满足”“额外新增的帖子 ID”“证据是否完整”。只统计该账户在本次任务中的新增记录。缺少前态时标作无法判断。先用确定性规则验证，不向行动模型暴露额外判分信息。

**最小对照**　为 5 个发帖任务各构造 4 对离线前后快照，分别表示正确发一次、重复发两次、只发到错误版面、自己正确发一次但其他账户也发帖。以人工标注为准，比较原条件与增加核验后的误通过数、误拒数和额外读取次数。无需在真实网站发帖。

**收益与风险**　新判据若能识别重复提交且不误罚其他账户的正常活动，就能区分目标完成和副作用。若同一账户有并发操作，单凭账户和时间难以归因。还可能有先发后删的操作，前后快照对此不可见，需有事件日志才能判断。

---
本文依据链接所指论文与作者仓库的固定版本做静态阅读。教学改写、手算与研究假设分别标出，未调用模型或复现实验。
