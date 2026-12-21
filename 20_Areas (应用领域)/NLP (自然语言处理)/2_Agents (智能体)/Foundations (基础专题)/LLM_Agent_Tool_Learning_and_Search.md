---
type: overview-note
tags: [nlp, agent, language-model, retrieval, fine-tuning, prompt-engineering]
status: done
aliases: [Agent 工具学习与搜索]
---

# 语言模型怎样学会用工具，又怎样在多条路径中选择

[智能体研究](../_Agents_Hub.md) · [Agent 基础](LLM_Agent_Foundations.md) · [ReAct 精读](../ReAct/ReAct_paper_notes.md) · [ReAct 源码笔记](../ReAct/ReAct_code_notes.md) · [记忆、反思与评估](LLM_Agent_Memory_Reflection_and_Evaluation.md)

[ReAct 图 1](../../../../99_Assets%20(资源文件)/images/ReAct_Figure1.png) 里，面对“除了 Apple Remote，还有什么能控制它最初配套的程序”这道题，试着在第 2 步停一下，想想下一步需要什么证据。

1. `Search[Apple Remote]` 查到程序名 Front Row。
2. `Search[Front Row]` 未直接命中。候选中同时有 `Front Row Motorsports` 和 `Front Row (software)`。
3. Act-only 和 ReAct 都选了 `Search[Front Row (software)]`。随后 Act-only 提交 `yes`，ReAct 提交 `keyboard function keys`（键盘功能键）。

图中第三条观察只印出软件简介和省略号，键盘功能键的完整说法出现在 ReAct 的 Thought 4。单凭图中可见文字，无法复原工具返回的完整原句。这也提示我们，**选对工具、填对参数、读懂返回值、答对问题，分别需要检查**。

站在第 2 步的分岔口，可以问两个独立的问题。

- **怎样让模型更常选中软件词条？** 把“当前已有的信息 → 合适的下一步”做成训练样本，改变模型参数。ToolLLM 展示了这类样本的来历。
- **如果第一条路选错了，能否换一条？** 保留分岔前的历史，尝试不同后续并比较。即使固定模型参数，也能改变最终结果。ToolLLM 和 Tree of Thoughts 分别展示了两种搜索顺序。

## 1　从工具说明到一次真实调用

[ToolLLM 论文](https://www.alphaxiv.org/abs/2307.16789?utm_source=alphaxiv-mcp&utm_medium=mcp) 图 1 举了一个查影片的例子。接口 `Search By Title` 按片名搜索，需要标题和国家，示例请求里有 `title=batman` 与 `country=us`。下面用简化名称补成一轮对话，返回内容为教学示意。

```text
用户      查美国区片名含 Batman 的电影，排除剧集。
工具说明  search_by_title(title, country, show_type)，show_type 默认为 all。
模型输出  Action: search_by_title
          Action Input: {"title":"batman","country":"us","show_type":"movie"}
工具返回  [{"title":"Batman","type":"movie"}, ...]
```

哪怕请求能执行，漏掉 `show_type` 也可能让结果混入剧集。问题出在模型没有把“排除剧集”落实到参数上。另一种失败发生得更早，假如候选工具只有“按演员搜”和“查类型列表”，模型连正确的接口说明都看不到。

### 谁决定模型能用哪些工具

ToolLLM 是整套方法，**ToolBench** 是数据集，**ToolLLaMA** 是在这些数据上微调的语言模型。论文收集了 16,464 个 API。开放工具库场景中，系统先缩小候选集，再让模型选择和填写具体调用。

| 环节 | 看见什么，产出什么 | 怎样学习 |
|---|---|---|
| API 检索器 | 把问题和各接口文档分别编码成向量，按余弦相似度取候选 | 论文 §3.1 采用基于 BERT 的 Sentence-BERT。训练代码把问题与相关文档配对，用同批其他文档作负例，提升匹配文档的相对排名 |
| ToolLLaMA | 读取指令、候选接口说明和已有交互，生成下一段助手回复 | 论文 §3.2 用 LLaMA-2 7B 做监督微调，学习逐个生成示范回复中的 token |
| 执行器 | 解析函数名和参数，访问接口，把返回内容和状态交给控制程序 | 这一步由程序执行，接口服务不参与语言模型的梯度更新 |

可沿 [检索训练](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/retrieval/train.py#L66-L100) → [相似度检索](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/retriever.py#L30-L56) → [筛选有文档的接口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L138-L155) 追踪候选集。若题目已给出可用 API，便可直接从候选文档开始。这里的检索返回**如何查影片的说明**，影片本身要等调用后才会返回。

### 一条轨迹如何变成多道训练题

论文 §2.2–2.3 先给 ChatGPT 一组接口文档，让它构造任务并标注相关接口，再让它实际尝试调用，搜索能完成任务的路径。作者报告获得 126,486 对指令与解题路径。一条路径可以教模型做多次决定。

把开头的三次查询简写成 $a_1,a_2,a_3$，对应观察写成 $o_1,o_2,o_3$，把问题和工具说明合写为 $q$。下表是**把 ReAct 例子改写成 ToolBench 的逐步监督形式**，没有假定这道题出现在 ToolBench 中。

| 样本的已知前缀 | 这一次要预测的助手动作 |
|---|---|
| $q$ | $a_1$，查 Apple Remote |
| $q,a_1,o_1$ | $a_2$，查 Front Row |
| $q,a_1,o_1,a_2,o_2$ | $a_3$，查带 `(software)` 的候选 |
| $q,a_1,o_1,a_2,o_2,a_3,o_3$ | $a_4$，提交答案 |

看第 3 行。要是把 $o_2$ 删掉，模型便看不到候选列表。要是把 $o_3$ 提前放进输入，等于让模型先看到执行结果再决定调用什么。源码用下面三步划定边界。

1. [Tree.py](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Tree/Tree.py#L137-L169) 从选定节点往上追溯，取出各步历史。对于动作参数节点，去掉末尾工具回复，截到助手消息为止。
2. [预处理脚本](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L17-L108) 把函数名和参数写成 `Action` 与 `Action Input`。若助手在调用前用独立消息写了思考，脚本会把它并入这一步的 `Thought`。若直接发起调用，`Thought` 可以为空。之前的调用和工具回复进入历史。
3. [单轮模板](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/tool_conversation.py#L276-L287) 配合 [train.py 的 preprocess](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/train/train.py#L110-L166)，先把整段对话编码成 `input_ids`，再复制一份作 `labels`。前缀和填充位置的标签设为忽略值，监督留给最后一段助手回复。这里的“单轮”指每个样本预测一次回复，历史可以有很多轮。

令 $x_i$ 为序列第 $i$ 个 token，$M$ 为保留监督的位置集合。对有效样本，[语言模型交叉熵](../../../../10_Knowledge_Base%20(知识库)/3_DL_Core_Concepts%20(深度学习核心概念)/cross_entropy_loss_for_language_models%5B交叉熵损失(语言模型)%5D.md) 可写成

$$
\mathcal L=-\frac{1}{|M|}\sum_{i\in M}\log p_\theta(x_i\mid x_{<i}).
$$

关键区别在 `labels` 和 `attention_mask`。第 3 行的 $o_2$ 不单独计预测损失，它仍是可见的前文。模型在生成 `software` 时可以利用候选列表，预测误差也能促使它学会利用这些词。至于未选的 `Motorsports` 分支到底差多少，这条示范没有直接给出分数。

## 2　第一次选错了，系统能退回哪一步

“先确定程序名，再找另一种控制方式”是一种**规划**，它指出两个子目标的依赖关系。模型可以在一段文字里写出这样的推理。执行 `Search` 会引入新的外部观察。**树搜索**还需要程序记住分岔点，决定接下来把计算花在哪一条路径上。

以第 2 步之后的历史为根，假设模型先选错了词条。下面的 A 分支是为了说明回退而添加的反例，原图直接走了 B。

```text
共同历史 H，已知目标是媒体中心程序，手里有多个候选
├─ A  查 Front Row Motorsports → 内容涉及赛车队 → 放弃这条路径
└─ B  查 Front Row (software) → 核对软件及控制方式 → 提交答案
```

- **沿单条轨迹纠错**时，模型可以读到赛车队信息后再查软件。第二次查询的历史包含 A 的完整经过。
- **从分岔点重试**时，控制程序回到 $H$，另建 B。它可以额外提示“这个候选已经试过”，同时把两条路径的后续记录分开保存。
- **从头多做几次**时，每次重新开始，可能再次付出查到 Front Row 的代价。

### ToolLLM 的深度优先搜索

论文把这种基于深度优先搜索的决策树称作 **DFSDT**。它既用于让教师模型生成示范，也可以配合训练好的模型解新题。沿作者 [README 的推理示例](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L280-L294) 看 `DFS_woFilter_w2` 这条路径。

1. [入口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L464-L478) 读出宽度 2，关闭候选排序。每个分岔点至多尝试两个子分支。先沿第一条往下走，找到可提交的答案就能提前结束。
2. [ToolLLaMA.parse](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/LLM/tool_llama_model.py#L87-L124) 把说明和历史拼进提示，生成文本，再解析为 `function_call`。搜索程序[复制分支状态并调用 step](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L255-L275)，把[工具返回写成 function 消息，继续递归](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L286-L319)。
3. 若模型发出 `Finish(give_up_and_restart)`，程序[标记剪枝并回退](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L120-L146)。重访已有子节点的位置时，[提示里列出试过的函数、参数和返回值](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L148-L181)，鼓励换路。实际回退位置由递归返回值决定，图中 $H$ 是简化的分岔点。

**回退能恢复程序里的记录。** 如果外部工具已经发送邮件或创建订单，复制 Python 对象无法逆转那些操作。只读查询适合直接试探，有副作用的动作应在可隔离的模拟环境里比较，确认后再实际执行。

论文 §3.1 表 3 用同一 ChatGPT 比较生成示范时的搜索方式。三类指令平均通过率，单次 ReAct 为 **35.3%**，重复 ReAct 直到花费接近 DFSDT 为 **44.5%**，DFSDT 为 **63.8%**。第二组对照很重要，它把“只是多试了几次”这个解释考虑进来。实验比较的是整套搜索策略，无法单独算出复用前缀或提示已试动作各贡献多少。

> [!warning] 看到 success 或 valid_data 时，先看它由谁写入
> [rapidapi.py](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Downstream_tasks/rapidapi.py#L318-L329) 收到 `give_answer` 并找到 `final_answer` 字段，就把 `success` 设为 1。这里检查了提交格式。再看 [DFS.to_json](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/toolbench/inference/Algorithms/DFS.py#L65-L92)，当没有可用的终答节点时，一条主动放弃的路径也可能标为 `valid_data=True`。[预处理入口](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/preprocess/preprocess_toolllama_data.py#L41-L49) 只用这一标志做初筛。
>
> 因此，导出时要另查 `finish_type`，任务是否完成还需看评估结果。论文 §2.3 说保留通过的路径，§3.1 的 ToolEval 另用模型判定完成情况。仅凭公开脚本无法断言发布的训练集含多少放弃样本。

## 3　只在纸面上推理，也能搜索吗

可以。[Tree of Thoughts（ToT）](https://www.alphaxiv.org/abs/2305.10601?utm_source=alphaxiv-mcp&utm_medium=mcp) §4.1 用 24 点展示了一个干净的例子。给定 `4 9 10 13`，每个数恰好用一次，只用加减乘除和括号，使结果为 24。这里先把“一步思考”定成一次二元运算。**每走一步，从手里的数取走两个，放回一个结果。**

```text
4 9 10 13
├─ 4 + 9 = 13     剩 10 13 13
└─ 13 − 9 = 4     剩 4 4 10
   └─ 10 − 4 = 6  剩 4 6
      └─ 4 × 6 = 24
```

第二条沿用论文正文的算式，第一条是图 2 中的另一个候选。第二条中有两个 4，保留它们各自的来源才能写回完整答案 $4\times(10-(13-9))=24$。这解释了为什么程序既保存**完整算式路径**，又单独抽取**剩余数字**来决定下一步。

### 怎样选出下一层值得继续的路径

[作者示例配置](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L46-L54) 采用逐层展开的广度优先搜索，限制保留宽度为 5。跟踪 [bfs.py 中的 solve](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L49-L88) 就能看见一层的三个操作。

| 操作 | 源码中的数据变化 | 容易混淆的细节 |
|---|---|---|
| 提议 | 每条已有路径生成多行候选，按行拆开并接到原路径，合并成 `new_ys` | [一次生成](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L34-L37) 可以给出多种下一步 |
| 估值 | 抽取末行 `left:` 后的数字，请模型判断还能否凑出 24，得到 `values` | [代码](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L92) 把 `sure / likely / impossible` 分别记为 20、1、0.001，三次判断求和 |
| 选择 | 按分数排序，取前 5 条成为下一轮的 `ys` | 所有父节点的孩子一起竞争这 5 个位置。低分路径一旦被丢弃，下一轮就看不到它 |

例如一条路径得到一次 `sure` 和两次 `impossible`，总分 20.002，仍高于三次 `likely` 的 3 分。**这个分数体现了作者设定的取舍，不能读作成功概率。** 它也解释了为何模型偶尔过于肯定，会让有希望的路径过早出局。

最后还要区分三种判断。

- **模型估值**在中间步骤判断剩余数字还能否凑出 24。程序从字符串里读 `left:`，中间某步算错也可能得到高分。[末行没有 `left:` 时](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L75-L83)，程序改用原题和末行答案，请模型评估完整表达式。
- **生成完整答案**需要再走一轮。[任务定义](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L27-L36) 设了四轮，理想路径做三次运算后，[剩下 24 时改用完整历史提示](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L65-L73)，让模型写出最终表达式。
- **程序验算**另有 [test_output](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/tasks/game24.py#L44-L55)。它取最后一行等号左边，核对数字及各自出现次数，再用 SymPy 判断结果是否为 24。[运行入口](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/run.py#L24-L39) 还分别统计候选平均得分和至少一条通过的题数。末行通过无法证明前面每一步都写对了。

论文表 2 对 100 道较难题报告的成功率为单条思维链平均 **4%**，独立采样 100 次、其中至少一次答对 **49%**，ToT 保留 1 条 **45%**、保留 5 条 **74%**。保留 1 条也要先生成并比较多个中间候选，仍然比直接续写一条思维链多做了工作。附录 B.3 表 7 给出了对应开销。[作者 README](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/README.md#L81-L84) 注明宽度 5 的公开日志来自另一次运行，得分 **69%**。这些结果限于该任务和配置。

> [!tip] 回到 Apple Remote，怎样判断系统有没有用树搜索
> 看见 `Search` 只能确认模型提出了查询。要找树搜索，去控制程序里找保存分支、选择路径、决定回退或淘汰的代码。DFSDT 可以一条路走到底，ToT 可以完全不访问外部知识库。两者共同决定的是**有限的下一次计算花在哪里**。

## 4　两个可检验的研究问题

以下是从代码行为推导的假说和最小对照，尚未实施。上面的数字来自论文或作者记录。

### 模型能学会只在缺证据时调用工具吗？

**已有证据与动机。** ToolBench 逐步示范给出了当时采取的动作。同一问题如果事先附上了足够证据，是否还该查询，需要另一种示范。以影片题为例，已有完整的美国区电影条目时可以直接汇总，只给出其他地区的同名影片时仍需查证。这里假定任务要求依据给定材料或工具返回作答。

**假说与做法。** 对同一问题配两版长度接近的前缀。一版含所需证据，一版用同主题、缺少关键条件的材料替换。前者监督 `Finish(give_answer)` 并给出依据，后者监督一次能补足缺口的函数调用。只改样本构造，沿用已有动作格式与助手回复交叉熵。预期模型能随证据变化切换动作，降低多余查询。

**最小对照。** 用只读影片库构造问题，按片名隔离训练与测试。两组用同一批训练问题，每题各两条样本。实验组每题一条证据充分、一条证据不足。对照组随机抽一半问题只配两条证据充分的材料，另一半只配两条证据不足的材料。这样题目覆盖、样本量和两类动作的总体比例相同，再匹配训练 token 预算。测试时每题都给充分和不足两版，统计两版动作同时正确的题占比、证据充足时的多查率、证据不足时的早停率和最终答案正确率。

**什么会推翻解释？** 如果模型只凭是否出现片名判断，加入同名但地区错误的干扰项后就会失效。若调用次数下降却伴随早停率升高，也不能说明它学会了判断证据是否充足。

### 同样的搜索预算，保留不同状态能否少丢掉可行解？

**已有证据与动机。** [ToT 的 get_values](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py#L6-L26) 对同层完全相同的路径字符串重复项给零分，另按估值提示缓存分数。在同一道题中，`4 + 9` 和 `9 + 4` 留下的数完全一致，写法不同却可能占两个位置。缓存节省了估值请求，却没有保证保留的状态各不相同。

**假说与做法。** 固定模型和估值方法，只改 `solve` 的选择步骤。先逐步核验运算是否合法，把剩余数用精确分数表示并排序，保留重复次数。输入为候选路径、分数和剩余数，输出为优先覆盖不同剩余数组合的前 5 条路径。每组先取最高分路径，不足 5 条再按原分数补满。完整历史仍保留给末轮还原表达式。这里无需更新模型参数。

**最小对照。** 先在相同的候选池上比较原排序与分组排序，两组共用相同的合法性检查。用穷举程序离线标出哪些状态还能到达 24，只用于评价。记录“候选中本来有解，筛选后一个可解状态都没有”的比例。再在相同题目、宽度和模型 token 预算下比较最终解出率与实际花费。若不同状态数上升但可解状态丢失率没有下降，就缺少支持机制的证据。

**风险与边界。** 两条路径剩余数字相同，模型最终还原算式的难度可能不同。过早只留一条会丢掉更易写对的历史。换成网页问答时，两个分支即使显示同样的标题，也可能拥有不同证据或会话状态。要先说明哪些信息足以决定可行后续，才有理由合并。

## 原文与实现

- Qin 等，[ToolLLM](https://www.alphaxiv.org/abs/2307.16789?utm_source=alphaxiv-mcp&utm_medium=mcp)，[ICLR 2024 Spotlight，第一作者主页](https://yujia-qin.github.io/)。图 1、§2.3、表 3、附录 A.8 按 [arXiv v2](https://arxiv.org/pdf/2307.16789v2) 标注。[OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench/tree/d56fdd89faf8c91fa135090b212bb9057ee5cfc2) 提供预处理、训练、推理与评估实现，[README](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L150) 列出不同版本权重。论文 §3.2 用 LLaMA-2 7B，[训练命令示例](https://github.com/OpenBMB/ToolBench/blob/d56fdd89faf8c91fa135090b212bb9057ee5cfc2/README.md#L209-L215) 仍指向较早的 LLaMA 7B，复核版本时应区分。
- Yao 等，[Tree of Thoughts](https://www.alphaxiv.org/abs/2305.10601?utm_source=alphaxiv-mcp&utm_medium=mcp)，[NeurIPS 2023 论文集](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html)。参照 §4.1、表 2、附录 B.3 与 [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm/tree/8050e67d0e3a0fddc424d7fa5801538722a4c4cc) 的 24 点任务。作者公开了控制程序、提示和日志，示例通过接口调用 GPT-4。
