# Claude-Code-Clone 项目全面评估

> 评估对象：`claude_code_clone`（基于 LangGraph 的 Claude Code 克隆教学项目）
> 评估日期：2026-12-29（并发工具调用问题已于 2026-12-30 对照 LangGraph 0.2.45 源码核实）
> 代码基线：`main` 分支 `82c55ee`（4 个 Python 文件，约 420 行）

## 一、项目全貌

| 项目 | 内容 |
|------|------|
| 代码规模 | 4 个 Python 文件，约 420 行（`agent.py` 370 行 + `main.py` 14 行 + 2 个工具文件） |
| 核心依赖 | `langgraph==0.2.45`、`langchain==0.3.7`、`langchain-anthropic`、`langchain-mcp-adapters`、`langgraph-checkpoint-sqlite`、`anthropic==0.39.0` |
| 模型 | `claude-3-7-sonnet-latest`，`temperature=0.3`，`max_tokens=4096` |
| 交互 | Rich 终端 UI，同步终端输入，非流式 |
| 持久化 | `AsyncSqliteSaver` 写入 `checkpoints.db`，`thread_id="1"` 固定 |
| 工具 | 本地工具只有 `run_unit_tests`；另有 4 个 Docker stdio MCP（Python 沙箱、DuckDuckGo、DesktopCommander、GitHub） |
| 测试 | **无 tests 目录**，无任何自动化测试 |

一句话总结：该项目用 LangGraph 的**最小状态图（3 个节点）**复刻了 Claude Code 的“思考 → 调工具 → 再思考 → 回到用户”循环，本质是 **ReAct agent 的手工图实现**，外加 MCP 工具、SQLite checkpointer 与 Rich 输出。

---

## 二、实现原理拆解

### 2.1 整体架构（对应真实 Claude Code 的核心循环）

```mermaid
flowchart TD
    Start([entry point]) --> U[user_input<br/>console.input 追加 HumanMessage]
    U --> M[model_response<br/>SystemMessage + cwd + 历史消息<br/>model_with_tools.invoke]
    M --> C{check_tool_use<br/>最后一条 AIMessage.tool_calls 非空?}
    C -->|有 tool_calls| T[tool_use<br/>执行工具<br/>追加 ToolMessage]
    C -->|无 tool_calls| U
    T --> M
```

图结构见 `agent.py:59-79`：`StateGraph` 注册 3 个节点，入口为 `user_input`；`user_input → model_response`；`model_response` 经条件边分流到 `tool_use` 或 `user_input`；`tool_use → model_response`。**没有通往 END 的边**，图是一个永不终止的循环（`agent.py:122-129` 注释亦写明 `never exits automatically`）。

### 2.2 State 设计（LangGraph 核心原语 #1）

```python
class AgentState(BaseModel):                                # agent.py:27
    messages: Annotated[Sequence[BaseMessage], add_messages]
```

- `messages` 使用 `add_messages` reducer：节点只需返回**增量** `{"messages": [新消息]}`，LangGraph 按消息 ID 自动合并、去重、追加，而非覆盖。
- 节点接收 `AgentState` 的 pydantic 实例，读 `state.messages`，写时返回 dict（`agent.py:205, 277, 348`）。
- 状态内保存完整的 LangChain 消息序列：`SystemMessage / HumanMessage / AIMessage(含 tool_calls) / ToolMessage(含 tool_call_id)`，即 Anthropic Messages API 的 tool-use 协议格式。

### 2.3 Model 层（LangChain 原语）

`agent.py:48-53` 创建 `ChatAnthropic`；`agent.py:100` 用 `bind_tools(self.tools)` 把 LangChain 工具（含 MCP 转换而来的工具）绑定到模型，模型据此把工具定义注入 API 请求的 `tools` 字段。

每次进入 `model_response`（`agent.py:208-277`）都重新拼消息头：

```python
messages = [
    SystemMessage([{"type":"text","text":system_text,
                    "cache_control":{"type":"ephemeral"}}]),   # agent.py:234-242
    HumanMessage(f"Working directory: {os.getcwd()}"),          # agent.py:243
] + state.messages                                              # agent.py:244
```

两个值得注意的模式：

- **Prompt Caching**：system 块加 `cache_control: ephemeral`，让系统提示在 Anthropic 侧缓存复用（Claude Code 同类技巧）。
- **动态上下文注入**：工作目录作为 HumanMessage 插入，不入 state、每轮重放，保证不依赖历史也能被模型看到。

同步 `.invoke()`（`agent.py:247`）：因为 `model_response` 是同步 `def`，LangGraph 的 `ainvoke` 会把它放进线程池执行，不会阻塞事件循环；但与 `tool_use` 的 `async def` 风格不统一，且失去异步并发能力。

### 2.4 路由与工具执行（LangChain + LangGraph 原语）

**路由**（`agent.py:280-286`）：只看最后一条消息的 `tool_calls` 是否非空——AIMessage 带工具调用 → `tool_use`，纯文本回复 → `user_input`。这是 ReAct 的“决定是否行动”分支。

**工具执行**（`agent.py:289-348`）：

```python
for tc in state.messages[-1].tool_calls:       # 逐个遍历工具调用
    tool = tools_by_name[tc["name"]]
    tool_node = ToolNode([tool])               # 每次临时造一个 ToolNode
    tool_result = await tool_node.ainvoke(state)
    response.append(tool_result["messages"][0])
    ...
except Exception as e:
    response.append(ToolMessage(content=f"ERROR: {e}", tool_call_id=tc["id"]))
```

设计意图正确：把 `ToolMessage` 带上 `tool_call_id` 写回 state，下一轮模型据此把结果对应回自己的 tool_use 请求；异常被捕获并转成 ERROR ToolMessage 供模型“看到错误并自我纠正”，这是 agent 容错的关键。

此外 `agent.py:307-315` 有注释掉的 `interrupt(...)`，说明作者意识到 Claude Code 的**工具调用人工审批**机制——LangGraph 用 `interrupt` + checkpointer 实现 human-in-the-loop，但未启用。

**工具定义**（两种 LangChain 写法均演示）：

- `@tool` 装饰函数：`tools/run_unit_tests_tool.py:5-11`，docstring 即工具描述，Pydantic 从签名推导参数 schema（无参数）。
- `BaseTool` 子类：`tools/file_read_tool.py:9-23`，用 `args_schema` 定义入参、`_run` 实现读取。**该工具从未注册进 agent**（README 亦承认因改用 Desktop Commander MCP 而弃用）。

**MCP 工具（LangChain 原语 #3）**（`agent.py:136-196`）：`MultiServerMCPClient` 配置 4 个 stdio 传输的 Docker 容器（`docker run -i --rm ...`），`get_tools()` 把 MCP server 暴露的 tools 转成 LangChain `BaseTool` 列表，与本地 `@tool` 合并后统一 `bind_tools`。这是项目中最具“Claude Code 味”的部分：**通过 MCP 协议以外部进程扩展能力**，本地只保留最薄一层。

### 2.5 持久化（LangGraph 原语 #4）

`agent.py:103-110` 用 `AsyncSqliteSaver` 作为 checkpointer 编译图，调用时传 `config={"configurable": {"thread_id": "1"}}`（`agent.py:126`）。LangGraph 在每个 super-step 后把**整个 AgentState** 序列化写入 SQLite，因此：

- 同一 `thread_id` 重启后消息历史自动恢复（resume 能力的基础）；
- 也是 `interrupt` 恢复执行的前提（当前未用）；
- 代价：状态无限增长，无裁剪。

### 2.6 UI 与可视化

- Rich 负责所有渲染：Markdown 面板、Syntax 工具结果、错误红框（`agent.py:252-275, 321-344`）。
- `get_graph().draw_mermaid_png()` 把 LangGraph 编译后的拓扑导出为 `langgraph_workflow.png`（仓库已有该文件，`agent.py:350-370`）。

---

## 三、Channel、上下文累积与压缩机制

### 3.1 Channel 的本质（与 State 字段的关系）

理解基本正确：**State 的每个字段在编译后对应一个 channel（以字段名为 key）**。但需要区分两个层次：

- **字段（field）**：Pydantic / TypedDict schema 层面的声明，描述“状态里有哪些数据”；
- **channel**：LangGraph 运行时内部的概念，是“一个存储当前值的槽位 + 一套写入更新规则”，还参与序列化与 checkpoint 存储。

例如：

```python
class State(TypedDict):
    topic: str
    joke: str
    story: str
    poem: str
```

编译 `StateGraph(State)` 后会有 4 个 channel：`topic`、`joke`、`story`、`poem`。它们都是**默认的 `LastValue` channel**——节点返回某个 key 就整体覆盖该 channel 的值，未返回的 key 保持原值：

```python
def node(state: State):
    return {"joke": "..."}          # 只更新 joke channel，topic/story/poem 不变
```

如果某个字段用 `Annotated` 绑定了 reducer，它就成了 **reducer channel**（如 `BinaryOperatorAggregate`），更新时不是覆盖，而是把旧值与节点返回值交给 reducer 合并：

```python
class AgentState(BaseModel):
    messages: Annotated[Sequence[BaseMessage], add_messages]   # reducer channel
```

本项目 `AgentState` 只有 `messages` 一个字段，所以整个图只有 1 个 reducer channel。补充两点：

1. channel 不只是“字段的当前值”，它还**绑定了更新语义**（LastValue 覆盖 vs reducer 合并）和序列化行为；`checkpoints.db` 里保存的 `channel_values` 就是各 channel 当前值的快照。
2. 节点总是收到全量 state，但返回的 partial dict 只更新它出现的 key；LangGraph 按字段名把这些 key 路由到对应的 channel 上。

### 3.2 上下文如何累积

**唯一事实来源**：所有节点共享且可变的上下文就是 `state.messages` 这个 channel。

**持久内容 vs 临时内容**：`model_response`（`agent.py:232-247`）每次调用模型时临时拼两个消息头，**它们不进入 state、不进入 checkpoint**：

```python
messages = [
    SystemMessage(system_text, cache_control=ephemeral),  # 临时拼接，不入 state
    HumanMessage(f"Working directory: {os.getcwd()}"),    # 临时拼接，不入 state
] + state.messages                                        # 持久上下文
```

模型每次实际看到的输入形态：

```
[System] 你是一个代码维护 agent ...          ← 临时
[Human]  Working directory: /path/to/proj     ← 临时
── 以下全部来自 state.messages ──
[AI]     What can I do for you?                ← run() 的初始问候
[Human]  Show me main.py                       ← 用户输入
[AI]     (tool_calls: read_file ...)           ← 模型决定调工具
[Tool]   "import ..." (tool_call_id=...)       ← 工具结果
[AI]     main.py 的内容是 ...                   ← 模型最终回答
[Human]  run the tests                         ← 下一轮用户输入
...
```

**一轮交互中的累积过程**：

```mermaid
sequenceDiagram
    participant U as user_input 节点
    participant Graph as LangGraph State<br/>state.messages
    participant M as model_response 节点
    participant T as tool_use 节点

    Note over Graph: 初始: [AI 问候] (来自 run() 的输入)
    U->>Graph: add_messages([Human 提问])
    Graph->>M: 读取全部 state.messages
    M->>Graph: add_messages([AI tool_calls])
    Graph->>T: 读取最后一条 AI 的 tool_calls
    T->>Graph: add_messages([Tool 结果])
    Graph->>M: 读取全部 state.messages (又多了一条)
    M->>Graph: add_messages([AI 最终回答])
    Graph->>U: 无 tool_calls, 回到用户输入
```

每经过一个节点列表只增不减：用户输入 +1，模型回复 +1，每个工具调用再 +K 条 `ToolMessage`。代码中没有任何删除或改写消息的逻辑，因此 `state.messages` 是单调递增的完整流水账。

**两个累积放大器**：

1. **工具结果永久驻留**：`ToolMessage` 携带完整文件内容/命令输出，写进 state 后再也删不掉，之后每一轮模型调用都会被重新发送（单次请求 token 数持续膨胀，总消耗大致按轮数平方增长）。
2. **跨重启继续累积**：`AsyncSqliteSaver` 按 `thread_id` 保存 state，重启后从 checkpoint 恢复继续追加；`thread_id` 硬编码为 `"1"`，且每次运行还会追加一条初始问候 `AIMessage`（`agent.py:126-129`）。一旦超过模型上下文窗口（claude-3-7 约 200K），API 直接报错，本项目无任何保护。

**State 之外的另一层累积——checkpoint**：checkpointer 在**每个 super-step（每个节点执行完）之后**把当前各 channel 的值序列化写入 `checkpoints.db`（含 `thread_id`、`checkpoint_id` 链、`channel_values` 里的完整 `messages`）。所以 SQLite 里存的是按步的完整快照，磁盘占用同样递增；它换来 resume 与 `interrupt` 恢复能力，但本项目只用到“重启后接着聊”。

### 3.3 压缩现状：本项目完全没有

`agent.py` 中没有 `RemoveMessage`、没有 `trim_messages`、没有 token 计数、没有摘要/compaction 节点。唯一与省 token 沾边的只有：

```python
"cache_control": {"type": "ephemeral"}   # agent.py:239
```

这是 Anthropic 的 **Prompt Caching**：缓存不变前缀以降低重复发送的费用和延迟，但**不会减少上下文长度**，也不改变 state 内容。`max_tokens=4096` 只是限制**输出**长度，同样不是压缩。真实 Claude Code 有 auto-compact（接近上限时将旧对话总结为摘要并替换）与工具输出截断，本项目均未实现。

### 3.4 如果要加压缩，在 LangGraph 里怎么做

压缩本质就是“对 `state.messages` 做一次 update”，而 `add_messages` 支持替换与删除，因此可自然做成图节点：

**方案 A：状态级压缩（真正缩减 state，推荐）**

在 `model_response` 之前插入 `compact` 节点（或写在 `model_response` 开头）：

```python
from langchain_core.messages import RemoveMessage, HumanMessage

MAX_TOKENS = 100_000

def compact(self, state: AgentState):
    msgs = state.messages
    if count_tokens(msgs) < MAX_TOKENS:
        return {}                                  # 不动状态

    # 1) 保留最近 N 轮（按"最后一条保留的 HumanMessage"切边界，避免拆散 tool_call/tool_result 配对）
    keep_from = find_cut_index(msgs, keep_last_turns=2)
    old, recent = msgs[:keep_from], msgs[keep_from:]

    # 2) 让模型把旧消息总结成一段摘要
    summary = self.model.invoke(
        "请把以下对话压缩成要点摘要，保留已修改文件、关键结论、未完成事项：\n" + to_text(old)
    ).content

    # 3) 删除旧消息 + 用摘要替代
    return {"messages":
        [RemoveMessage(id=m.id) for m in old]
        + [HumanMessage(content=f"[历史对话摘要]\n{summary}", id="summary")]
    }
```

要点：

- `RemoveMessage` 必须带原消息的 `id`。节点里构造的消息虽未显式设 `id`，但经 `add_messages` 落进 state 后都会自动获得 UUID，可从 `state.messages` 取 `m.id`。
- **切分边界必须按整轮/整对切**：不能留下“AI 有 tool_calls 但对应 ToolMessage 被删掉”的残片，否则 Anthropic API 会因 tool_use 无配对 tool_result 报 400。
- 压缩后 state 真的变小，后续 checkpoint 也变小。
- 图的连接改为：进入模型前先 `compact → model_response`（或把 compact 作为 `model_response` 第一行逻辑）。

**方案 B：仅发送时裁剪（不改 state）**

在 `model_response` 拼 `messages` 时用 `trim_messages` 只取最近窗口：

```python
from langchain_core.messages import trim_messages

trimmed = trim_messages(state.messages, max_tokens=80_000, strategy="last",
                        token_counter=self.model, include_system=True)
messages = [SystemMessage(...), HumanMessage(cwd)] + trimmed
```

优点是简单、不动历史；缺点是 checkpoint 仍无限膨胀、历史信息彻底丢失（不可回溯），也无法生成摘要，更适合作为兜底。

**方案 C：工具结果截断（治本的一部分）**

累积的大头往往是 `ToolMessage`。可在 `tool_use` 写回前统一截断：

```python
content = content[:MAX_TOOL_CHARS] + "\n...[输出已截断]"
```

或把大结果存入 Store/文件，`ToolMessage` 只保留摘要 + 引用路径，模型需要时再读——这也是真实 Claude Code 处理大输出的思路。

**方案 D：会话隔离（顺带解决跨会话累积）**

把 `thread_id="1"` 改为每次启动生成/参数传入，并去掉 `run()` 初始输入的 `AIMessage` 问候（问候只是 UI 文本，没必要进 `messages`），新会话从零开始累积。

---

## 四、LangGraph / LangChain 原语 ↔ Claude Code 概念对照

| Claude Code 概念 | 本项目实现 | 评价 |
|---|---|---|
| Agent 主循环（agentic loop） | `StateGraph` + 条件边循环 | 清晰，手工版 ReAct |
| 对话上下文 | `AgentState.messages` + `add_messages` | 标准做法 |
| 模型调用 + tool schema | `ChatAnthropic.bind_tools` | 标准做法 |
| 工具定义 | `@tool` / `BaseTool` / MCP adapters | 三种方式齐备 |
| 工具结果回填 | `ToolMessage(tool_call_id=...)` | 协议正确 |
| 会话持久化 / 恢复 | `AsyncSqliteSaver` + `thread_id` | 已具备雏形 |
| 权限审批（permission prompt） | 注释掉的 `interrupt` | 未实现 |
| 提示缓存 | `cache_control: ephemeral` | 有意识使用 |
| 工具生态扩展 | MCP over stdio + Docker | 亮点 |
| 工作流可视化 | `draw_mermaid_png` | 学习友好 |
| 流式输出 / 中断 | 无 | 缺失 |

---

## 五、问题与风险清单（按严重度）

### CRITICAL / HIGH

1. **`tool_use` 节点的并行工具调用处理有结构性缺陷**（`agent.py:299-320`）

   对照 LangGraph 0.2.45 上游源码 `langgraph/prebuilt/tool_node.py:341-369` 核实：

   ```python
   def _parse_input(self, input, store):
       ...
       elif messages := getattr(input, self.messages_key, None):
           # Assume dataclass-like state that can coerce from dict
           output_type = "dict"
           message = messages[-1]
       ...
       tool_calls = [self._inject_tool_args(call, input, store) for call in message.tool_calls]
   ```

   - `ToolNode._parse_input` 每次取的是**最后一条 AIMessage 的全部 `tool_calls`**，不是单个 `tc`；
   - `ToolNode([tool])` 只注册一个工具，其余 `tool_calls` 会经 `_validate_tool_call`（`tool_node.py:371-381`）生成 `INVALID_TOOL_NAME_ERROR_TEMPLATE` 错误 `ToolMessage`，按顺序进入结果列表；
   - 于是模型并行调用 `[toolA, toolB]` 时：
     - 第 1 轮（`ToolNode([A])`）：`messages = [A 的结果, B 的 "invalid tool name" 错误]`，代码取 `messages[0]` → 拿到 A 结果；
     - 第 2 轮（`ToolNode([B])`）：`messages = [A 的 "invalid tool name" 错误, B 的结果]`，代码仍取 `messages[0]` → **追加 A 的错误 ToolMessage，B 的真实结果被丢弃**；
     - 最终 state 中出现**两条相同 `tool_call_id`（A）的 ToolMessage，且 B 没有结果** → Anthropic API 会拒绝（tool_use 与 tool_result 必须一一对应）。
   - 同理，模型两次调用同一工具 `[A, A]` 时每轮都会执行两次 A、取第一条，产生重复同 ID 结果。
   - 说明：LangGraph 0.2.45 的 `ToolNode` 已通过 `getattr(input, messages_key)` 兼容 pydantic BaseModel 状态（1.x 亦然），因此 `ToolNode.ainvoke(state)` 传入 `AgentState` **不会**触发 TypeError；问题仅在并行/重复 tool_calls 的处理逻辑。
   - 另一隐患：`Syntax("\n" + tool_result["messages"][0].content + "\n")` 假设 content 是 str，而 LangChain 新版工具结果常为 content blocks 列表；若此处抛异常，`response` 中已 append 的结果不会回滚，except 又 append 一条同 `tool_call_id` 的 ERROR 消息，产生重复 tool_result。
   - **修复方向**：把 `ToolNode(self.tools)` 一次性注册为图节点（`self.workflow.add_node("tool_use", ToolNode(self.tools))`），或调用 `await tool_node.ainvoke({"messages": [state.messages[-1]]})` 并去掉外层逐 `tc` 循环与 `messages[0]` 取法。

2. **无退出路径 + 无任何人工审批，等于全自动执行任意代码**

   - 图没有 `END` 边，`main.py:9-10` 的 `close_checkpointer()` 正常情况下永远执行不到；Ctrl+C 时 SQLite 连接未优雅关闭。
   - 已挂载 DesktopCommander（文件系统）与 run-python MCP，模型可无确认读写文件/执行代码；注释掉的 `interrupt` 说明原本想做审批。
   - README 第 122 行“不会执行任意 shell 命令或用户文件”与事实不符（MCP 容器内可执行代码）。

3. **`initialize()` 重复编译图**（`agent.py:103-110`）

   先用 `async with` 编译一次（退出即关闭 checkpointer），再重新打开一次覆盖。第一段是死代码，且注释“防止反复开关”与实际行为相矛盾。

### MEDIUM

4. **`run()` 固定 `thread_id="1"` 且每次追加问候 `AIMessage`**（`agent.py:126-129`）

   重启后历史持续累积，每次运行再插入一条 `What can I do for you?` 助手消息；无会话隔离、无 `/new`，且上下文无限增长（无 compaction / 裁剪），最终必然超出上下文窗口。对比 Claude Code 有 auto-compact 与 session 管理。

5. **MCP 配置硬编码且不可移植**（`agent.py:142-190`）

   - DesktopCommander 挂载 `/Users/lorreatlan/...`（macOS 路径，Linux 直接失败）；
   - `deno-docker:latest` 需手工 build；
   - 任一 Docker 容器缺失/未启动会导致 `initialize()` 整体抛异常，**无降级到本地工具**的容错；
   - `-e GITHUB_PERSONAL_ACCESS_TOKEN=...` 把 token 暴露在进程命令行参数中；
   - `GITHUB_READ-ONLY=1` 环境变量名含连字符，GitHub MCP 实际期望 `GITHUB_READ_ONLY`（不会生效）。

6. **`run_unit_tests` 工具信息不完整**（`tools/run_unit_tests_tool.py:8-11`）

   只返回 `stdout`，丢弃 `stderr`、`returncode`（失败时也可能返回空串，模型无从判断）；无参数（不能指定路径/`-k`）；无超时；`uv` 不存在时直接抛异常。

7. **`model_response` 用同步 `.invoke`**（`agent.py:247`）

   虽由 LangGraph 线程池兜底，但应改为 `await self.model_with_tools.ainvoke(...)`，否则整个节点占用线程池且无法实现流式。

8. **模型与依赖版本过旧**

   `claude-3-7-sonnet-latest`（已淘汰）、`langgraph 0.2.45`、`langchain 0.3.7`、`anthropic 0.39.0`。当前 LangGraph 1.x / LangChain 1.x 已提供 `create_agent`、标准 `ToolNode`、`interrupt`、`InMemoryStore`/`SqliteStore` 等，升级可删掉一半手写代码。`max_tokens=4096` 偏小，长工具参数可能被截断；`temperature=0.3` 对工具调用 agent 不如接近 0。

9. **调试 `print` 散落**（`agent.py:86, 94, 195, 302, 304, 319`）

   未用 `logging`，与 Rich 输出混排。

### LOW

10. `AgentState` 使用 `BaseModel` 而非官方更推荐的 `TypedDict`/dataclass；节点返回注解为 `AgentState` 实为 dict。
11. `file_read_tool.py` 属死代码（未注册、无相对路径解析实现，与 description 描述不符，且无 `_arun`）。
12. `print_mermaid_workflow` 中 `mermaid = ...draw_mermaid_png(...)` 返回值未使用；每次启动都联网生成 PNG。
13. 无任何测试（连 `run_unit_tests` 指向的 `tests/` 目录都不存在），无法回归验证上述问题。
14. `main.py` 未处理 `KeyboardInterrupt`/异常关闭 checkpointer。
15. 用户输入无 `/exit`、`/help` 等斜杠命令，无 history（Claude Code 用 prompt_toolkit）。

---

## 六、演进为“真正的 Claude Code 克隆”的改进路线

### P0（让它正确、安全地跑起来）

1. 修 `tool_use`：注册单一 `ToolNode(self.tools)` 为图节点，支持并行 tool_calls，正确按 `tool_call_id` 回填；`content` 统一转字符串。
2. 用 `interrupt()` + checkpointer 做工具审批（allow/deny/remember），定义危险工具（bash/write）。
3. 加 `END` 边与 `/exit`，`KeyboardInterrupt` 优雅关闭 checkpointer。
4. 删除 `initialize()` 第一段重复编译；MCP 改为配置文件（`.mcp.json` 风格），失败降级并给出提示，去掉硬编码路径，token 走环境变量而非命令行。
5. 升级到最新 `langgraph` + `langchain-anthropic` + 当前 Claude 模型，改 `ainvoke` + 流式输出。

### P1（对齐 Claude Code 核心能力）

6. 补齐本地核心工具集：`Read / Write / Edit(multi) / Glob / Grep / Bash(timeout+沙箱) / TodoWrite`，不再只依赖重型 DesktopCommander MCP；`run_unit_tests` 返回 returncode+stderr+截断输出。
7. 上下文管理：加载 `CLAUDE.md` 到 system prompt、token 计数、超阈值自动 compaction、工具输出截断。
8. 会话管理：多 `thread_id`、`--resume`、`/new`、`/compact`；持久化从 SQLite 升级为 checkpointer + store 分离。
9. 权限模式（plan / acceptEdits / bypass）、hooks（PreToolUse 拦截）、斜杠命令。

### P2（体验与工程化）

10. pytest 单测 + 假模型（scripted fake ChatModel）测试图路由、工具回填、恢复与审批，覆盖率 80%+。
11. 子 agent（subgraph + 独立上下文）、Task 工具、后台任务。
12. 日志/可观测（LangSmith 或 OpenTelemetry）、token/成本统计、`ruff`/`mypy` CI。

---

## 七、总体评分

| 维度 | 分数 | 说明 |
|---|---|---|
| 架构清晰度 / 可读性 | 8/10 | 状态图拓扑一目了然，是极好的 LangGraph 教学样本 |
| 功能正确性 | 5/10 | 主循环与消息协议思路正确，但并行工具调用、重复编译、无退出路径存在实质缺陷 |
| Claude Code 还原度 | 3/10 | 仅还原“ReAct 循环 + MCP 工具 + 持久化 + 缓存”骨架；缺权限、编辑/搜索/bash 工具、CLAUDE.md、compaction、流式、审批、hooks、子 agent |
| 工程与安全 | 4/10 | 无测试、无配置化、硬编码路径与 token 传递方式、无审批即可执行任意代码、README 安全声明不准确 |
| 学习价值 | 9/10 | 420 行覆盖 StateGraph、reducer、条件边、checkpointer、bind_tools、MCP、Prompt Caching、图可视化，作为起步模板非常合适 |

**结论**：这是一份高质量的 LangGraph Agent **最小可运行教学原型**。它清楚地证明了 Claude Code 的核心不过是“消息状态 + 模型决策 + 工具执行 + 循环 + 状态持久化”五件事，并用 LangGraph 的 StateGraph/Checkpointer 和 LangChain 的 ChatModel/Tool 抽象各就各位地实现了它们。但距离可用的 Claude Code 克隆，还差安全审批（interrupt）、核心编辑工具、上下文压缩以及一套正确的并行工具执行，且现有 `tool_use` 实现存在必须先修的正确性问题。
