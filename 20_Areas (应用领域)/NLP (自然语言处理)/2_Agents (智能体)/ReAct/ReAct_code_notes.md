---
status: todo
---

# ReAct 源码学习笔记｜让模型读到自己上一步行动的结果

模型写出 `Search[Colorado orogeny]`，并不会自动得到维基百科的内容。作者在这里让生成暂停，把动作交给 Python 执行，再把查到的文字接到原来的提示后面。下一次生成时，模型才能根据查到的内容决定改搜别的条目、在当前页面继续找，还是提交答案。

- [ICLR 2023 论文](https://arxiv.org/abs/2210.03629) · [[ReAct_Translation]] · [[ReAct_paper_notes]] · [作者仓库 ysymyth/ReAct](https://github.com/ysymyth/ReAct/tree/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9)
- 先读 [hotpotqa.ipynb · webthink](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L76-L115)，再追到 [wikienv.py · WikiEnv](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L59-L160) 与 [wrappers.py · 任务包装器](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L80-L194)。换成事实核验时对照 [FEVER.ipynb](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/FEVER.ipynb#L71-L108)。
- 想看模型怎样自行决定何时思考，读 [alfworld.ipynb · alfworld_run](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/alfworld.ipynb#L91-L109) 和 [WebShop.ipynb · webshop_run](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L338-L366)。Notebook 链接中的行号对应文件的 JSON 原文，在渲染视图里可以直接搜函数名。

论文第 2 节的主要实验使用冻结的 PaLM-540B。[公开仓库](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/README.md#L1-L3)给出的是 GPT-3 提示实现。四个 notebook 的 `llm` 都通过 `openai.Completion.create` 调用 `text-davinci-002`，读取 `response["choices"][0]["text"]`。这里能沿源码核对的是字符串、列表、字典和环境状态。服务端的 token 张量、注意力权重与梯度对这段 Python 不可见，论文中的微调实验也没有出现在这条推理路径里。下文依据静态阅读，未调用模型或复现实验分数。

## 1. 一轮问答里，哪些字由谁写

以 HotpotQA 的多跳问答为例。把 [示例文件](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/prompts/prompts_naive.json) 的 `webthink_simple6` 和 [提示拼接代码](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L71-L93) 放在一起读，能看到提示分为三段。固定指令规定允许的动作，六条人工示例展示何时切换动作，最后接上 `env.reset(idx=idx)` 返回的新问题。示例中的观察已写好，新问题的观察要在本轮执行后才有。

```mermaid
flowchart TD
    A["指令、示例、本题 Question"] --> B["程序在末尾写 Thought i 标记"]
    B --> C["模型续写思考和一条动作"]
    C --> D{"能按本轮 Action 标记切成两段吗？"}
    D -->|能| E["只把动作送进 WikiEnv"]
    D -->|不能| F["取首行作为思考，单独补生成动作"]
    F --> E
    E --> G["任务包装器返回 obs、reward、done、info"]
    G --> H["程序把思考、动作、观察追加到 prompt"]
    H --> I{"done？"}
    I -->|是| J["返回任务得分与轨迹"]
    I -->|否且仍有轮次| B
    I -->|否且已用尽轮次| K["执行空答案 finish"]
    K --> J
```

论文第 2 节用 $c_t=(o_1,a_1,\ldots,o_t)$ 表示决策时可用的历史，用 $\hat{\mathcal A}=\mathcal A\cup\mathcal L$ 把语言思考加入动作空间。代码里的 `prompt` 还包括固定指令与示例。论文所说的语言动作把上下文更新为 $c_{t+1}=(c_t,\hat a_t)$，在问答代码里有一个很具体的实现方式。

> [!note] 我的理解｜思考在本轮就能影响动作
> `webthink` 在一轮里通常只发出一次生成请求。模型先生成思考，再接着生成动作，动作部分已经能读到前面的思考。程序随后把二者一起写回历史，供下一轮使用。论文中的一次语言动作、Python 的一次循环、一次模型请求，三者计数可以不同。

### 1.1 先设好停止位置，再解析动作

摘自 [hotpotqa.ipynb · webthink](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L91-L102)，省略打印和计数。

```python
thought_action = llm(prompt + f"Thought {i}:", stop=[f"\nObservation {i}:"])
try:
    thought, action = thought_action.strip().split(f"\nAction {i}: ")
except:
    thought = thought_action.strip().split('\n')[0]
    action = llm(prompt + f"Thought {i}: {thought}\nAction {i}:", stop=[f"\n"]).strip()
obs, r, done, info = step(env, action[0].lower() + action[1:])
```

取示例中的第 2 步，假设模型照着格式续写。程序已经放入 `Thought 2:`，下面两行是希望从一次调用拿到的正文。

```text
 It does not mention the eastern sector. So I need to look up eastern sector.
Action 2: Lookup[eastern sector]
```

1. `stop` 匹配换行和本轮的 `Observation 2:`，目的是在生成观察正文前把控制权交还给程序。[`llm`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L21-L32) 还设了 `max_tokens=100`，如果先碰到长度上限，也可能只拿到半截输出。
2. `strip` 去掉两端空白，`split` 在精确的 `\nAction 2: ` 处切开，解包要求恰好两段。轮号写错、缺少冒号后的空格，或分隔符出现两次，都会使这次解包失败。
3. 失败分支保留第一行，手工补上动作标记，再请求模型只续写一行。该分支多一次模型调用，尚未执行环境动作。它只修复生成格式，拼错的命令仍可能顺利通过切分。
4. `action[0].lower() + action[1:]` 只将首字符小写。`Search[High Plains]` 变为 `search[High Plains]`，参数中的大小写保留下来。此处假定动作非空，迁移时应先检查是否为空、动词是否允许、括号是否完整。

### 1.2 环境返回四个量，下一轮能看到几个

[hotpotqa.ipynb · 回写与终止](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L102-L115) 的关键三行如下。

```python
obs = obs.replace('\\n', '')
step_str = f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n"
prompt += step_str
```

`obs` 是环境给的文本，这一行 `replace` 删除字面上的反斜杠和字母 n 组成的序列，真实换行符仍可保留。`step_str` 使用原始动作拼写，所以提示里还能继续用大写的 `Lookup` 与示例对齐。`prompt +=` 才真正让下一轮看见这次执行结果。

`r` 是得分，`done` 控制循环退出，`info` 携带答案、步数等信息。程序没有把整个字典发给模型。任务包装器在终止时会把得分写入末次观察，并向 `info` 加入参考答案，此时循环已准备退出。这样可以解释为什么保存的结果里有标准答案，而做下一步决策的提示里看不到它。

另一个容易混淆的地方是 [`LoggingWrapper`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L214-L226) 也有 `traj`。它保存执行过的动作与返回的观察。`webthink` 最后写入 `info["traj"]` 的却是含指令、示例和思考的整段提示。若轮次耗尽，额外执行的 `finish[]` 位于回写循环外，环境动作记录会多出这一步。

## 2. 为什么同一句 Lookup 可以两次返回不同结果

在 [`WikiEnv.__init__`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L22-L34) 里，`page` 保存当前页面文本，`obs` 保存这一次返回给模型的内容。两者通常长短不同。再加上 `lookup_keyword`、`lookup_list` 和 `lookup_cnt`，环境就能记住“正在这页查什么，已经读到哪一条”。

### 2.1 Search 选页，Lookup 在页内继续读

[`search_step`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L98-L122) 请求英文维基百科搜索页，按网页结构分支处理。

- 如果找到了搜索结果标题，`obs` 返回最多五个候选标题。这个分支没有重置旧的 `page` 和查找游标。假如上一页有效，此时直接调用 `Lookup` 仍可能查到上一页的内容。
- 进入具体条目后，代码从段落与列表中收集文本，处理消歧情形，成功装载新页时更新 `page` 并清空查找状态。[`get_page_obs`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L76-L87) 按换行分段、按 `'. '` 粗分句，拼接前五句作为 `obs`。这与论文第 3.1 节的“五句”一致。[提示指令](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L77-L80) 写的是“首段”，两种范围可能不同。

[`construct_lookup_list`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L59-L74) 从整个缓存页重新分句，按 `keyword.lower() in p.lower()` 做子串匹配。接着看 [`WikiEnv.step` 的查找分支](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L137-L147)。

```python
if self.lookup_keyword != keyword:  # reset lookup
  self.lookup_keyword = keyword
  self.lookup_list = self.construct_lookup_list(keyword)
  self.lookup_cnt = 0
if self.lookup_cnt >= len(self.lookup_list):
  self.obs = "No more results.\n"
else:
  self.obs = f"(Result {self.lookup_cnt + 1} / {len(self.lookup_list)}) " + self.lookup_list[self.lookup_cnt]
  self.lookup_cnt += 1
```

假设页内有 8 句，只有第 2、7 句含 `river`，则显示给模型的前五句里只出现一次。下面是根据源码手算的游标变化。

| 输入 | 取值前的游标 | 返回内容 | 取值后的游标 |
|---|---|---|---|
| `lookup[river]` | 新建列表后为 0 | 第 2 句，标为 1 / 2 | 1 |
| `lookup[river]` | 1 | 第 7 句，标为 2 / 2 | 2 |
| `lookup[river]` | 2 | `No more results.` | 2 |
| `lookup[River]` | 关键词拼写改变，重置为 0 | 又返回第 2 句 | 1 |

第一次查找会从整页开头算起，因而可能重复刚才见过的句子。匹配时忽略大小写，判断是否换词时却直接比较原字符串。若希望大小写变化也能接着翻，复用时要让缓存键和匹配规则使用同一套规范化方式。

> [!note] 我的理解｜为记忆分清两个位置
> 提示历史保存模型已经看到的内容，环境另外保存可继续查询的数据。换成文档问答时，可以在环境里保留文档标识、完整段落与匹配位置，每轮只返回一小段。检索失败时要明确告诉模型当前还选中了哪篇文档，或主动清空旧页，避免下一轮把旧证据归到新标题下。

### 2.2 顺着作者的示例走到 Finish

下面压缩了 [`webthink_simple6` 的第一条示例](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/prompts/prompts_naive.json)。题目问科罗拉多造山运动东段延伸到的地区海拔是多少。这里读的是作者预先写好的轨迹，在线网页内容可能已经改变。

| 动作 | 看到什么 | 对下一次决策有什么用 |
|---|---|---|
| `Search[Colorado orogeny]` | 简介提到造山运动，没提东段 | 先在这页找 `eastern sector` |
| `Lookup[eastern sector]` | 匹配句提到 High Plains | 取出跨页查询需要的新实体 |
| `Search[High Plains]` | 有两个同名地区 | 给实体名加上国家限定 |
| `Search[High Plains (United States)]` | 找到约 1,800 到 7,000 英尺的海拔范围 | 已能回答原问题 |
| `Finish[1,800 to 7,000 ft]` | 演示在这里结束，未再附观察 | 实际执行时由环境接收答案并终止 |

[`WikiEnv.step`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wikienv.py#L148-L160) 去掉 `finish[` 和末尾的 `]`，把里面的字符串放到 `self.answer`，设 `done=True`。知道“本题结束”与知道“答对了没有”分属两层。底层环境的 `reward` 初始为 0，[`HotPotQAWrapper.step`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L109-L134) 取回 `info["answer"]`，按[同一套规则](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L42-L56)规范化提交答案与参考答案，再做精确匹配。没有损失函数沿这条路径更新语言模型。

### 2.3 换成 FEVER，哪些代码没必要重写

[FEVER.ipynb](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/FEVER.ipynb#L71-L108) 沿用相同的 `webthink`、动作切分、搜索与查找。变的是 [`FeverWrapper`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/wrappers.py#L158-L194) 给出的 `Claim: ...`，以及 [`fever.json` 中 `webthink_simple3`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/prompts/fever.json) 的三条示例。最后一次 `Finish` 提交 `SUPPORTS`、`REFUTES` 或 `NOT ENOUGH INFO`。实际判分比较规范化后的标签，检索证据本身没有进入这个标签匹配函数。

有个细节值得留意。指令首行把第三类写成 `NOT ENOUGH INFORMATION`，第三条演示提交的却是 `NOT ENOUGH INFO`。`normalize_answer` 能统一大小写、移除标点和英语冠词、整理空白，无法把 `information` 缩成 `info`。若参考标签是 `NOT ENOUGH INFO`，照抄首行的全称就会失分。

这里还要区分两种回退。上面的格式修复只补生成一行。论文第 3.2 节的 **ReAct → CoT-SC** 则是在 HotpotQA 经过 7 步、FEVER 经过 5 步仍没有答案时，切换到多次采样思维链并按答案投票的自一致性方法。公开的 [HotpotQA 循环](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/hotpotqa.ipynb#L91-L111) 和 [FEVER 循环](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/FEVER.ipynb#L84-L104) 都用 `range(1, 8)`，最多生成 7 轮，没结束就执行 `finish[]`。读这两个函数只能学到单独的 ReAct 路径。

## 3. 长任务里，怎样让模型自己决定什么时候思考

问答时每轮都由程序写好 `Thought i:`。如果把同样的开头用在家务任务里，连“开冰箱”这样连续动作之间都得填一段思考。论文第 4 节的稀疏思考依赖两处配合。示例展示思考和操作怎样交错出现，程序每轮留出的空位也允许填写这两类内容。ALFWorld 每次从 `>` 后续写一行，WebShop 每次从 `Action:` 后续写一行。模型可以连续选择普通动作，也可以把这一行留给思考。

### 3.1 ALFWorld 的批量接口里只有一个房间

[`prefixes` 与示例选择](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/alfworld.ipynb#L121-L141) 根据环境信息中的 `extra.gamefile` 路径识别任务类型。比如 `pick_clean_then_place` 映射到 `clean`，从 [alfworld_3prompts.json](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/prompts/alfworld_3prompts.json) 取 `react_clean_1`、`react_clean_0` 两条演示，按这个顺序加到新任务之前。论文还比较了不同示例排列，这个单元格固定使用其中一组。迁移到没有任务类型元数据的环境时，得重新决定用什么依据选择示例。

[`alfworld_run`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/alfworld.ipynb#L91-L109) 把示例和初始观察存在 `init_prompt`，把后续历史单独存在 `prompt`。下面摘录循环里的生成和执行部分。

```python
action = llm(init_prompt + prompt, stop=['\n']).strip()
observation, reward, done, info = env.step([action])
observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
if action.startswith('think:'):
    observation = 'OK.'
```

[初始化使用 `batch_size=1`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/alfworld.ipynb#L57-L63)。例如生成 `go to fridge 1` 后，传入的是含一个字符串的列表 `['go to fridge 1']`。返回的 `observation[0]` 表示第一个环境的整段文字，取出的不是一句话的首字符。`process_ob` 会去掉特定到达地点前缀。接着 `reward` 被改成该环境的 `info['won'][0]`，`done[0]` 才决定是否结束。将来把批量大小改成 8 时，8 段历史和各自的终止标记也要分开维护，继续写死 `[0]` 只会跟踪第一个环境。

用 `react_clean_1` 的一小段来看。演示里先有两条 `think:`，随后是走到冰箱、打开冰箱、再走向餐桌。代码用 `prompt += f' {action}\n{observation}\n>'` 给每行都留出相同的输入位置，所以没有额外的“每隔几步思考一次”调度器。

> [!note] 我的理解｜看到 OK. 能推断什么
> `alfworld_run` 先执行 `env.step([action])`，再用 `OK.` 覆盖 `think:` 的观察。它仍使用这次调用返回的终止标记，思考也占用 `range(1, 50)` 中的一轮。仅凭 `OK.` 无法推断底层环境是否推进了计时。若自己的环境要求思考完全不消耗外部步数，应该在调用前分流，同时给连续思考单独设上限。

### 3.2 WebShop 的动作要到下一轮才执行

与 ALFWorld 相比，[`webshop_run`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L338-L366) 把 `env.step` 放在循环开头，`llm` 放在末尾。初始动作为 `reset`。第 0 轮拿到任务要求并生成第一条动作，第 1 轮才真正执行这条动作。`range(15)` 中有一次重置，因此最多能执行 14 条模型动作。若一直没有结束，最后生成的那条动作已经没有下一轮可以执行。

[`webshopEnv.step`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L149-L212) 按 `session` 保存各自的页面状态。[`webshop_text`](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L64-L147) 将网页内容转成模型能看的文字，同时提取用于检查动作的选项与商品编号。跟着 [`prompt1` 的演示](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L228-L277) 看一次购买过程。演示写到点击购买为止，表格最后一行的得分处理来自代码。

| 当前动作 | 环境保存的状态 | 程序写入历史的反馈 |
|---|---|---|
| `search[...]` | 进入搜索页，记录查询词与页码 | 带方括号的商品编号和摘要 |
| `think[...]`（先检查哪件商品） | 留在搜索页 | `OK.` |
| `click[B078GWRC1J]` | 检查编号后进入商品页，记住所选商品 | 香型、规格、价格和购买按钮 |
| `think[...]`（核对香型和规格） | 留在商品页 | `OK.` |
| `click[bright citrus]` | 按选项名称反查类别，写入 `options` 的香型项 | `You have clicked bright citrus.` |
| `click[3 ounce (pack of 1)]` | 继续写入规格项，保留已选香型 | 确认已点击的文字 |
| `click[Buy Now]` | 切到结束页并设置 `done=True` | 写入页面给出的任务分数，随即返回，模型不会再读到它 |

这个实现里，“环境可以接受什么”与“给模型看了什么”有差别。[商品链接处理](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L123-L145) 从第 4 个起不显示商品编号，却继续把编号加入 `asins`。反过来，演示里能看到 `[Next >]`，但[翻页分支](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L174-L177)直接执行 `assert False`。在启用断言时，点击它会得到 `Invalid action!`。迁移时可以用同一份可用动作列表生成页面提示和校验规则，避免把不可用的按钮展示给模型。

表中的两次 `think[...]` 也会经过 `env.step` 和页面读取，外层再把显示给模型的结果改成 `OK.`。这两轮保留了商品页或搜索页的状态，也消耗了动作次数。

### 3.3 历史过长时，原问题会不会被切掉

[`webshop_run` 的生成行](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/WebShop.ipynb#L356-L366) 保留示例前缀，截取历史末尾。

```python
action = llm(init_prompt + prompt[-(6400-len(init_prompt)):], stop=['\n']).lstrip(' ')
```

这里的 `len` 和切片按 Python 字符串计数。仓库中的 `prompt1` 长 1,786 个字符，给剩余内容留出 4,614 个字符。假设此时 `prompt` 有 5,000 个字符，前 386 个会被裁掉。`init_prompt` 存放的是示例，真正待解的购物指令来自 `reset`，位于 `prompt` 的开头，恰好容易在长轨迹里丢失。即使程序仍记得选中的商品，模型也可能忘记价格上限。

这行切片还有一个边界。若示例刚好占满 6,400 个字符，`prompt[-0:]` 等价于 `prompt[0:]`，会留下全部历史。复用时应先检查剩余预算，为零时明确传入空历史，若固定部分已经超长就先缩减示例。

> [!note] 我的理解｜给自己的任务分配上下文
> 我会把“本次任务和必须满足的条件”单独保留，历史按完整动作与观察成对裁剪，并用实际分词器核对输入和预留输出的长度。直接照搬 6,400 这个数，既无法保证当前模型的 token 预算，也无法保证裁剪后的第一行还看得出是谁写的。

## 4. 换一个任务时，先改哪几处

做一个能反复查资料的问答系统，先从 `webthink` 学会怎样在观察前停止生成，从 `WikiEnv` 学会把可继续查询的整页与本次返回的片段分开保存。换成能连续操作的助手，再看 `alfworld_run` 和 `webshop_run` 怎样留出一整行动作、记录状态和检查结束条件。

我会用三个小问题先检查实现。**动作有没有真的执行过？** 对齐最后一次生成和最后一次 `step`。**模型知道执行结果吗？** 看下一轮实际发送的提示中有没有本次观察。**它还知道最初的目标吗？** 在一条足够长的轨迹上检查裁剪之后的提示。三者都能从接口直接核对。

可复用的写回与裁剪方式见 [[Prompt_Construction#9.5 ReAct 案例｜把环境观察写回下一轮提示]]。返回 [[_Agents_Hub]]。
