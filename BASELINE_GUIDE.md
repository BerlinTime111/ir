# Baseline 架构与完整实验结果说明（组内交接文档）

本文档介绍本组在 IR 2026 课程大作业中冻结的两套核心基线（**Baseline 1：单轮混合检索流水线** 与 **Baseline 2：最简 ReAct 检索 Agent**）及无模型 **BM25** 参照的完整架构、复现步骤、完整验证集（`dev` 50 题）实验结果与后续改进扩展点。

> **防污染与安全说明**：本仓库遵循 [DATA_USE.md](DATA_USE.md) 与 [SPEC.md](SPEC.md) 规范，**不包含**任何 API 密钥（`qwen.txt`、`deepseek.txt`）、课程语料原文（`corpus/`）、问答与标注数据（`datas/`）、向量缓存（`cache/`）和原始运行轨迹（`output/`）。

---

## 1. 同学快速上手与环境配置

### 1.1 获取数据与安装依赖

1. 克隆本仓库：
   ```bash
   git clone https://github.com/BerlinTime111/ir.git
   cd ir
   ```
2. 从课程网站下载原始数据包 `IR_2026_Project.rar`，将其中的 `corpus/` 和 `datas/` 目录拷贝到本仓库根目录，并验证完整性：
   ```bash
   python3 verify_data.py --full
   ```
3. 创建虚拟环境并安装依赖（推荐 Python 3.12，最低 3.10+；核心依赖仅需 `numpy`）：
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
4. 运行全量单元测试（纯本地合成语料，**0 API 费用**）：
   ```bash
   .venv/bin/python -m unittest discover -s tests
   # 预期：Ran 98 tests ... OK
   ```

### 1.2 配置 API 密钥（双平台隔离）

当前两套 Baseline 均采用 **百炼 Embedding + 百炼 Rerank + DeepSeek Chat** 组合，密钥通过独立路径读取且已在 `.gitignore` 中排除：

- **阿里云百炼（Embedding & Rerank）**：设置环境变量 `DASHSCOPE_API_KEY`，或在仓库根目录新建 `qwen.txt`（仅写入一行密钥）。
- **DeepSeek 官方 API（Chat / Agent 推理）**：设置环境变量 `DEEPSEEK_API_KEY`，或在仓库根目录新建 `deepseek.txt`（仅写入一行密钥）。

```bash
chmod 600 qwen.txt deepseek.txt
```

使用合成短文本验证三路 API 连通性：
```bash
bash run.sh --config configs/baseline1_deepseek_flash.json doctor
```

### 1.3 准备混合索引（`cache/hybrid_flash_v1/`）

- **推荐（组内共享）**：向量索引已完成 100% 编码（10,000 篇文档、236,103 个切块，总磁盘约 1.7 GB），可直接从组内拷贝 `cache/hybrid_flash_v1/` 到本地 `cache/` 目录，**无需重复付费编码**。
- **从零构建/断点续建**：
  ```bash
  bash run.sh --config configs/baseline1_deepseek_flash.json prepare
  bash run.sh --config configs/baseline1_deepseek_flash.json status
  ```

---

## 2. 共享底座与模型配置

两套 Baseline 与传统 BM25 参照严格共享同一套本地语料、索引与底层模型，确保后续改进与消融实验可控：

| 组件 | 选型 / 规格 | 说明 |
| --- | --- | --- |
| 语料切块 | 单层 L3 平铺切块，每块 ≤ 1800 Unicode 字符，重叠 300 字符，附 ≤ 200 字符标题 | 共 236,103 块；保留精确原文 `[start, end]` 偏移，不截断文档末尾 |
| 词面索引 | SQLite FTS5 BM25（`porter unicode61`，`k1=1.2, b=0.75`，标题权重 2） | 存于 `cache/hybrid_flash_v1/chunks.sqlite` |
| 向量模型 | `qwen3.7-text-embedding-flash`（1024 维，L2 归一化） | 百炼原生接口；查询显式传 `text_type=query` 与检索指令 |
| 重排模型 | `qwen3-rerank` | 百炼重排接口 |
| 阅读/推理模型 | `deepseek-flash`（DeepSeek 官方 `https://api.deepseek.com/chat/completions`） | `thinking: {"type": "disabled"}`，`temperature=0`，**禁用联网工具** |
| 课程硬预算 | 每题 ≤ 600s、最终 ≤ 10 篇文档、≤ 5 段连续原文引用（20–1200 字）；Agent 工具调用 ≤ 32 次、单次观测 ≤ 12,000 字符 | 严格遵循 `ir2026.retrieval.v2` 协议并通过 `check_results.py --submission` |

> **说明**：项目早期曾探索过离线 L1/L2/L3 层级聚合（`retrieval/hierarchy.py`），该结构仅为纯本地偏移映射表、未编码父节点向量。本基线体系直接复用干净的单层 L3 混合索引，无重建开销。

---

## 3. Baseline 1 架构：单轮混合检索流水线（`hybrid_baseline`）

- **定位**：标准现代 IR / RAG 单轮基线（`method_type = "retrieval"`，`tool_calls = 0`），用于衡量无多跳交互时的单轮检索与阅读上限。
- **核心代码**：[retrieval/pipeline.py](retrieval/pipeline.py)、[retrieval/index.py](retrieval/index.py)、[retrieval/api.py](retrieval/api.py)
- **冻结配置**：[configs/baseline1_deepseek_flash.json](configs/baseline1_deepseek_flash.json)

### 3.1 数据流架构

```text
自然语言问题 Q
   │
   ├──▶ SQLite FTS5 BM25 (Top-100 片段)
   │                                       ├──▶ RRF 融合 (k=60)
   └──▶ qwen3.7-text-embedding-flash       │    每文档最多 3 块，截断 Top-50 候选片段
        余弦检索 (Top-100 片段) ───────────┘
                                           │
                                           ▼
                                   qwen3-rerank 精排
                                           │
                                           ▼
                               按文档最高分聚合 Top-10 文档
                             (每篇截取命中片段 ≤ 1800 字符)
                                           │
                                           ▼
                          deepseek-flash 单轮阅读生成 (compact JSON)
                                           │
                                           ▼
                       程序严格校验：引用必须逐字匹配原文且 20–1200 字
                    (通过 → status="ok"；未通过或证据不足 → status="no_answer")
```

### 3.2 复现命令

```bash
# 传统零模型词面参照（本地约 20s 跑完）
bash run.sh --config configs/baseline1_deepseek_flash.json run \
  --split dev --variant bm25 --output output/baseline1_bm25_dev50 --evaluate

# Baseline 1（单轮混合检索 + deepseek-flash）
bash run.sh --config configs/baseline1_deepseek_flash.json run \
  --split dev --variant baseline --output output/baseline1_hybrid_deepseek_dev50 --evaluate
```

---

## 4. Baseline 2 架构：最简 ReAct 检索 Agent（`agent_basic`）

- **定位**：同范式最简多跳检索 Agent 基线（`method_type = "agent"`，`method = "agent-basic-v1"`），刻意不加入复杂技巧（无正则 `grep`、无文档内搜索、无旧观测压缩、无跨跳频率终排），方便组员直接在其上叠加模块并做严格的单因素消融实验。
- **核心代码**：[retrieval/agent_baseline.py](retrieval/agent_baseline.py)、[retrieval/api.py](retrieval/api.py)（`chat_messages` Function Calling 接口）、[retrieval/cli.py](retrieval/cli.py)
- **冻结配置**：[configs/baseline2_agent_deepseek_flash.json](configs/baseline2_agent_deepseek_flash.json)
- **单元测试**：[tests/test_agent_baseline.py](tests/test_agent_baseline.py)

### 4.1 交互循环架构

```text
问题 Q + 工具预算说明 (默认上限 12 次工具调用，低于课程 32 次硬上限)
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│  deepseek-flash (Function Calling, tool_choice="auto")   │
└──────────────────────────┬───────────────────────────────┘
                           │
         ┌─────────────────┴─────────────────┐
         ▼ (模型请求工具调用)                 ▼ (停止调用工具 / 达到步数上限)
  执行本地语料工具 (仅 2 个基础工具)：         若未返回合法 JSON，追加一次
  1) search(query, top_k=8)                  无工具强制总结 (json_mode=True)
     └─ BM25(50) + Dense(50) → RRF(30)                      │
        → qwen3-rerank → Top-8 紧凑摘要                      ▼
  2) read_doc(doc_id, start, max_chars=3500)      解析 {"answer","doc_ids","evidence"}
     └─ 按 Unicode 偏移读原文                                │
         │                                                  ▼
         ▼                                        严格校验与合规组装：
  严格记录 event_type="model_tool"                 • 仅保留 trace 中实际观测过的 doc_ids
  (自动截断确保 JSON ≤ 12,000 字符)                • 引用逐字核验 20–1200 字，≤ 5 段
         │                                        • 终排顺序：引用文档 > 模型提交 > 已读 > 搜索出现序
         └────────── 原样追加到对话历史 ─────────▶  • 异常/超时自动保留已观测文档与原文保底证据
```

### 4.2 协议日志划分（严格符合 `SPEC.md`）

| 事件类型 (`event_type`) | 记录内容 | 计入 32 次工具上限 | 受 12,000 字符观测限制 |
| --- | --- | :---: | :---: |
| `model_tool` | 模型自主发起的 `search` 与 `read_doc` 调用及实际返回给模型的 JSON 观测 | 是 | 是 |
| `retrieval` | 内部 `api_request` 审计、`agent_finalize` 校验日志、`agent_failure` 异常日志 | 否 | 否 |

### 4.3 复现命令

```bash
# Baseline 2（最简 ReAct Agent + deepseek-flash）
bash run.sh --config configs/baseline2_agent_deepseek_flash.json run \
  --split dev --variant agent_basic --output output/baseline2_agent_deepseek_dev50 --evaluate
```

---

## 5. 完整验证集（`dev` 50 题）详细实验结果

以下三组实验均在完整 `dev` 50 题上端到端运行，**0 运行错误**，**100% 通过 `check_results.py --split dev --submission`**，所有引用均通过原文字面连续性校验，且所有 API token 用量完整记录。

### 5.1 核心指标总表

| 方法 | `method_type` | Hit@1 | Hit@5 | **Hit@10（主指标）** | 课程效果分 (`/6`) | EvidenceRecall@10 | AnswerEM（辅助） | 完成率 (`ok`) | 平均工具数 | 平均耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25`（零模型参照） | `retrieval` | 0.12 | 0.34 | **0.44** (22/50) | 2.64 | 0.2144 | 0.00 (0/50) | 0.00 | 0.0 | 0.38 s |
| **Baseline 1 (`hybrid_baseline`)** | `retrieval` | 0.26 | 0.56 | **0.58** (29/50) | 3.48 | 0.2907 | 0.24 (12/50) | 0.26 (13/50) | 0.0 | 1.96 s |
| **Baseline 2 (`agent_basic`)** | `agent` | **0.78** | **0.94** | **0.94** (47/50) | **5.64** | **0.7540** | **0.44** (22/50) | **0.58** (29/50) | 10.5 | 13.87 s |

### 5.2 按 10 题分段的稳定性分布（`dev` 1–50）

| 验证集分段 | `bm25` Hit@10 / EvRec@10 | **Baseline 1** Hit@10 / EM / EvRec@10 | **Baseline 2** Hit@10 / EM / EvRec@10 |
| --- | --- | --- | --- |
| dev 1–10 | 2/10 / 0.210 | 3/10 / 2/10 / 0.275 | **10/10** / 4/10 / 0.624 |
| dev 11–20 | 4/10 / 0.194 | 6/10 / 5/10 / 0.366 | **10/10** / 6/10 / 0.874 |
| dev 21–30 | 3/10 / 0.129 | 3/10 / 0/10 / 0.152 | **9/10** / 2/10 / 0.719 |
| dev 31–40 | 4/10 / 0.232 | 8/10 / 2/10 / 0.298 | **8/10** / 4/10 / 0.814 |
| dev 41–50 | 9/10 / 0.307 | 9/10 / 3/10 / 0.363 | **10/10** / 6/10 / 0.740 |
| **合计 / 均值** | **22/50 / 0.214** | **29/50 / 12/50 / 0.291** | **47/50 / 22/50 / 0.754** |

### 5.3 配对变化（Baseline 1 → Baseline 2）

- **GoldHit@10**：**+19 题提升 / 仅 1 题回退**（净增 +18 题，47/50 命中）。
  - 新增命中（19 题）：`650, 255, 353, 471, 1055, 223, 497, 713, 692, 1163, 1153, 81, 553, 1092, 1026, 209, 1237, 221, 1005`
  - 回退（1 题）：`405`（离线核查确认其 gold 文档已在 `trace` 中出现，仅因未做跨跳终排被挤出前 10）
- **AnswerEM**：**+13 题提升 / 3 题回退**（净增 +10 题，22/50 完全精确匹配）。
  - 新增答对（13 题）：`650, 471, 692, 266, 81, 553, 64, 191, 887, 347, 234, 324, 540`
  - 回退（3 题）：`963, 1232, 371`

### 5.4 资源消耗与延迟分布（全量 50 题）

| 方法 | 延迟 P50 / P90 / P95 / Max (s) | 总 API 请求 | Embedding 请求 / 输入 Token | Rerank 请求 / 输入 Token | Chat 请求 / 输入 Token / 输出 Token |
| --- | --- | ---: | --- | --- | --- |
| `bm25` | 0.37 / 0.49 / 0.50 / 0.52 | 0 | 0 / 0 | 0 / 0 | 0 / 0 / 0 |
| **Baseline 1** | 1.74 / 2.77 / 2.90 / 4.14 | 150 | 50 / 8,694 | 50 / 1,365,627 | 50 / 232,448 / 2,218 |
| **Baseline 2** | 13.89 / 17.60 / 20.53 / 22.14 | 1,132 | 395 / 25,265 | 395 / 5,052,171 | 342 / 3,010,649 / 57,194 |

> 索引构建成本单列：`cache/hybrid_flash_v1` 全量编码 236,103 块共发起 11,944 次请求，按公开单价保守上界估算约 ¥13.22（预算上限 ¥14.90），构建后由所有实验零成本复用。

---

## 6. 失败原因诊断与同组改进 / 消融指南

### 6.1 Baseline 1 漏斗诊断（为什么单轮止步 0.58）
- `BM25 Top-100` 含 gold：`30/50`；`Dense Top-100` 含 gold：`33/50`；**两者并集：`39/50`（78%）**；
- `RRF Top-50` 融合截断后降至 `31/50`（截断丢失 8 题）；`qwen3-rerank` 取 Top-10 保住 `29/50`（58%）；
- 另有 `11/50` 题在单轮原问题召回中完全缺失，属于典型隐匿实体多跳题；
- `deepseek-flash` 非常克制：13 题 `ok` 中 **13/13 全中 gold、12/13 完全答对**，其余 34 题因单轮片段证据不足主动弃答（仅 3 题因引用校验被拒）。

### 6.2 Baseline 2 瓶颈诊断（如何从 0.94 冲更高并大幅降本）
1. **Hit@10 仅漏 3 题（`666, 127, 405`）**：其中 `405` 已出现在检索轨迹中，仅因最简终排顺序落榜。
2. **工具配额偏紧且分布失衡**：`33/50` 题打满 12 次工具上限；525 次工具调用中 `search` 占 **395 次**、`read_doc` 仅 **130 次**，说明模型反复换词做混合搜索，精读时间与精确字面定位能力不足。
3. **无历史折叠导致输入膨胀**：总 Chat 输入达 3.01M token、Rerank 输入达 5.05M token。
4. **未作答分析**：21 道 `no_answer` 中，16 道因步数耗尽或未验证充分而弃答，5 道因部分引用未通过严格字面校验被拒收。

### 6.3 推荐给组员的模块化改进与单因素消融切入点

所有改进均可直接在 [retrieval/agent_baseline.py](retrieval/agent_baseline.py) 上通过新增配置布尔开关实现，并严格遵循 **在 `train` 集调参 → 冻结配置 → 跑完整 `dev` 50 题对照消融 → 最终跑 `test` 50 题** 的规范：

1. **工具扩展（消融开关 `enable_grep`）**：新增零 API 成本的 `grep_corpus(pattern, mode)`（精确短语/正则/多词共现）与 `find_in_doc(doc_id, pattern)`（长文档内快速跳到目录/致谢/关键句），减少冗余 `search` 与 Rerank 消耗，并尝试救回 `666`、`127`。
2. **确定性旧观测折叠（消融开关 `compress_old_observations`，呼应课程 PPT 第 15 页示例）**：保留最近 2 轮完整工具返回，将更早的历史长观测以确定性规则折叠为简短占位符（零额外模型调用），大幅压低 Chat input token 并支持把步数上限从 12 放宽至 16～20。
3. **跨跳证据终排聚合（可做离线零成本消融）**：综合模型引用、已读文档、多轮搜索跨查询命中频次与重排分数生成最终 Top-10，稳定拉回 `405` 这类已搜到文档。
4. **引用与输出格式优化**：采用更不易出错的片段编号引用（或沿用 [retrieval/answer_protocol.py](retrieval/answer_protocol.py) 的确定性姓名/日期规范化），消除 5 例引用拒收并进一步拉升 AnswerEM。
5. **（选做加分项二衔接）**：`agent_basic` 已按 `ir2026.retrieval.v2` 生成标准 `model_tool` 多轮轨迹，若负责后训练加分项，可直接基于改进后的 Agent 在 `train` 100 题采集成功轨迹用于小模型 LoRA SFT（严禁使用 `dev`/`test` 训练）。
