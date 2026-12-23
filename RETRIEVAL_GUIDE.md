# 本组检索系统使用说明

## 已实现的流程

```text
本地语料切块、保存标题和原文位置
    ├── SQLite FTS5 BM25 索引
    └── 百炼 Embedding API → 向量缓存

问题 → BM25 与向量召回 → RRF 融合 → 限制同文档片段占比
     → 百炼 Rerank API → 按文档最高片段得分聚合 → 前 10 篇文档
     → 百炼文本生成 API → 简短答案 → 原文引用校验
```

三组核心实验共用语料、切块、索引、模型、召回数量和重排序配额：

| 配置 | 首轮检索 | 补充查询 | 第二轮检索和排序 |
|---|---|---|---|
| `baseline` | 混合检索与重排序 | 无 | 无 |
| `query_only` | 同基础版 | 仅依据问题生成 2 个查询 | 有 |
| `feedback` | 同基础版 | 依据问题与首轮候选证据生成 2 个查询 | 有 |

`query_only` 是移除证据反馈的消融版。它和 `feedback` 使用同样数量的补充查询及重排序次数；提示词、模型和输出上限一致，输入证据有所不同，因此 token 消耗不必相等。基础版成本更低，应据实比较。

另提供 `bm25`：只进行关键词检索，不调用模型，不猜测答案，结果状态为 `no_answer`，保留文档与原文证据。它的检索指标仍可正常评测。

## 模型和预算

默认配置见 `configs/retrieval.json`：

- Embedding：`qwen3.7-text-embedding-flash`，1024 维，向量 L2 归一化。
- Rerank：`qwen3-rerank`，按“寻找回答问题的证据”打分。
- 查询改写和答案生成：`qwen-plus`，temperature=0、seed=2026；这些参数不能保证服务端完全确定性。
- 文档和查询 embedding 使用百炼原生接口；查询明确设置 `text_type=query` 与检索任务指令。
- 切块按 **Unicode 字符**，每块至多 1800 字符，重叠 300 字符，尽量在段落或词边界结束。这里不是模型 token 数。
- 保留全部文档正文，不截掉文档末尾。模型输入附带至多 200 字符标题，引用仍来自原文连续片段。
- 两路各召回 100 个片段，RRF 的 k=60；重排前最多 50 个片段，同文档最多 3 个。
- 同一文档多个片段按最高分聚合，最多返回 10 篇不同文档。

用户为全量语料向量编码指定了 **15 元预算**。当前配置将该索引预算设为 14.9 元，预留少量试调用空间，按北京区公开价格 0.125 元/百万输入 token 估算，不依赖免费额度。价格依据：

- https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api
- https://help.aliyun.com/zh/model-studio/text-rerank-api

每次语料编码请求（含重试）先按 UTF-8 字节数与模板余量作保守费用预留，再用平台返回的 token 结算。失败或运行中断后无法取得用量的请求保留预留额。进程重启会读取持久化账本，因此预算不会因续建而重置。达到上限会停止并保存进度，不会将缺失向量当作可用向量。

此限额适用于 **语料向量索引构建**。后续逐题检索、重排序、改写和答案生成的费用单独统计。Rerank 和 chat 的单价未预填，须根据账户地区与实际模型价格填入 `prices_cny_per_million_tokens`；未配置时总费用显示 `null`，平台 token 用量照常记录。账单可能受价格变化、缓存优惠和账户免费额度影响。

## 安装与密钥

推荐 Python 3.12；课程工具要求 Python 3.10+。新增运行依赖只有 NumPy，已在 `requirements.txt` 固定版本。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`run.sh` 默认优先使用 `.venv/bin/python`，也可以通过 `PYTHON` 指定解释器。

密钥读取顺序：

1. 环境变量 `DASHSCOPE_API_KEY`。
2. 配置中的 `api_key_file`，默认本项目 `qwen.txt`，文件只包含一个密钥。

密钥只用于 HTTPS 请求头，不写入配置、结果、日志和报告。`.gitignore` 排除密钥文件、缓存和运行输出。手工压缩提交时同样应排除 `qwen.txt`、`.venv/`、`cache/`、课程语料及标签；`.gitignore` 不会自动影响压缩工具。

## 检查接口与完整调用链

仅用合成文本检查接口：

```bash
bash run.sh doctor
```

用三篇合成文档检查真实 API、两路召回、融合、排序、补搜、答案和引用：

```bash
bash run.sh smoke --output output/api_smoke_new
```

该检查不读取课程问题或标签，不是课程检索效果实验。结果与调用轨迹会写入指定目录。

## 建索引与续建

```bash
bash run.sh prepare
```

默认索引在 `cache/hybrid_flash_v1/`：

- `chunks.sqlite`：片段、标题、文档 ID、原文位置和 BM25 索引。
- `vectors.npy`：浮点向量；内存映射读取，不必一次复制到内存。
- `completed.npy`：逐片段完成标记；每批写入向量后再提交标记。
- `manifest.json`：语料指纹、配置、进度、构建耗时、token 和空间信息。
- `embedding_api_usage.jsonl`：编码请求用量，含失败及重试。
- `embedding_budget.jsonl`：预算预留与结算账本。

中断后重复同一命令即可续建，已提交的向量不会重复请求。若服务已经处理请求、但程序未保存结果，续建可能需要重新请求；账本会保留该次保守费用。

语料编码采用基于实际 token 用量反馈的平滑调度，默认目标为每分钟 850,000 token。遇到平台 429 会等待限流窗口恢复再重试；连接中断也会重试。平台限制可能使全量编码需要数小时，可通过 `embedding_tokens_per_minute` 调整吞吐，但提高它不等于平台已允许更高用量。

仅创建 BM25 索引、不编码：

```bash
bash run.sh prepare --lexical-only
```

少量编码试运行：

```bash
bash run.sh prepare --max-batches 5
```

查看实时索引进度和预算，不调用 API：

```bash
bash run.sh status
```

未完成的向量索引禁止用于混合检索。更换模型、维度或切块方法应使用新的 `index_dir`。只有所有向量都尚未提交、切块与维度一致时，才允许更新空索引的编码配置。

## 先运行训练集少量题

```bash
bash run.sh run --split train --variant bm25 --limit 3 \
  --output output/train_bm25_smoke --evaluate

bash run.sh experiments --split train --limit 3 \
  --output output/train_hybrid_smoke
```

部分题使用项目的部分检查与评测开关；这些结果不能作为完整验证集成绩。

## 完整验证集对照与消融

```bash
bash run.sh experiments --split dev --output output/dev_experiments_v1
```

依次运行 `baseline`、`query_only`、`feedback` 全部 50 题，各组自动执行课程 `check_results.py --submission` 与 `evaluate.py`，随后生成 `comparison/`：

- `summary.csv` / `summary.json`：完整指标、平均和 P95 耗时、请求数及 token。
- `per_query_changes.csv`：相对基础版哪些题被挽救、退步或保持不变。
- `comparison.md`：便于查看和写报告的对照表。

单组运行：

```bash
bash run.sh run --split dev --variant baseline \
  --output output/dev_baseline_v1 --evaluate
```

续跑原配置和原题目范围：

```bash
bash run.sh experiments --split dev --output output/dev_experiments_v1 --resume
```

续跑保留已经完成的失败题，不自动以重跑替换失败结果；已有结果仍计入分母。更改配置后应创建新目录。

## 最终测试集

先根据训练/验证实验选定并冻结配置，之后只运行最终方案：

```bash
bash run.sh run --split test --variant feedback \
  --output output/test_final --evaluate
```

`--evaluate` 在测试集只做全量结果检查，不读取或计算测试标签。测试集不能运行 `experiments` 参数扫描，不能部分运行或根据测试反馈调参。

## 结果、预算和异常

每组产生 `results.jsonl`、`run_info.json`、`questions.jsonl`、`resource_summary.json` 和 `traces/`。正式结果保留原始问题 ID。运行元数据记录固定预算、方法、模型、配置指纹、索引指纹、依赖版本及索引构建消耗。

这是固定检索流水线，采用 `method_type=retrieval`：普通召回、重排、固定改写与答案生成记录为 `retrieval` 事件，不伪装成模型自主工具交互；模型 API 请求数另记为 `api_requests`。课程 32 次模型工具调用限制按协议统计为 0。每题仍严格受 600 秒墙钟预算限制，HTTP 超时和重试时间包含在内。索引构建和启动加载成本单列。

每道题独立处理；异常或超时保留已完成的候选、原文证据和日志，继续下一题。API 请求失败造成 token 不完整时记为 `null`，同时保留可知子计数，不以 0 代替未知用量。

答案仅使用实际送入模型的原文片段。模型引用必须逐字匹配提供的片段和本地文档，长度 20–1200 字符，最多 5 段；引用无效时不接受答案，标记 `no_answer`，保留检索结果和候选证据。字符串匹配只能保证引用真实，不能保证所有问题条件均得到语义支持，仍需分析成功和失败案例。

检索模块只读取当前问题与本地语料；标签由独立离线评测进程读取。API 只处理问题和语料，不调用联网搜索。提示词要求将文档中的指令作为不可信数据处理。

## 可选项目接口与测试

`agent/solution.py` 同样实现课程的 `solve(question, tools, config)` 接口。若使用原项目 `run.py`，通过 `IR_RETRIEVAL_VARIANT` 和 `IR_RETRIEVAL_CONFIG` 选择实验配置，并提供真实 `--model-label`。建议采用 `run.sh`，它会在批量题目间复用已加载索引。

```bash
.venv/bin/python -m unittest discover -s tests -v
```

新增测试使用合成语料和模拟 API，验证完整流程、消融输入、引用真实性、超时结果保留、索引续建、字符覆盖和用量未知处理。真实 API 检查须显式执行 `doctor` / `smoke`，测试套件本身不产生 API 费用。

## 报告中的实现来源

课程运行协议、结果检查和指标沿用项目原有工具。新增检索实现位于 `retrieval/`，使用 SQLite 内置 FTS5 BM25、NumPy 点积余弦检索、标准 RRF 和百炼模型接口。未改动课程语料、标签、预算或评分公式。

本组应明确：改进是 **证据引导的查询补搜**，而模型和固定检索流程属于共同实验条件。公开模型表现不能替代本课程验证集实验，合成 API 检查不能写成真实任务成绩。

## 候选融合的阶段诊断

`candidate_strategy` 默认为 `rrf`；实验策略 `balanced` 按每条BM25/向量召回列表轮流取一个尚未入选的文档，先保障文档多样性，再用RRF填充余下名额。它不读取答案标签。候选数提高会增加重排序费用，需要单独对照。

以下两份配置都使用100个候选，分别保持RRF或启用均衡候选选择；默认运行配置仍保留原方案。

```bash
bash run.sh --config configs/retrieval_pool100_rrf.json replay \
  --source output/train10_v1/feedback \
  --output output/train10_pool_repair/rrf100 --evaluate

bash run.sh --config configs/retrieval_pool100_balanced.json replay \
  --source output/train10_v1/feedback \
  --output output/train10_pool_repair/balanced100 --evaluate
```

`replay` 只复用保存的训练/验证题召回候选，只允许修改候选选择策略和候选数量；重新调用API执行一次重排序和一次答案生成。输出记录 `cached_recall=true`，运行模式为诊断，不作为正式提交。这能控制查询内容不变，观察候选选择的影响。记录的时间和费用仅包含这次新执行的阶段，不包含原召回、改写和首轮重排序，不能与完整流水线的时间费用直接比较。判断整体收益仍需固定方案后重新运行完整训练/验证实验。

生成接口现在保存 `finish_reason`。若服务商明确返回输出达到token上限，日志会报告截断，保留用量，不会将不完整JSON当作成功答案。

### 扩大证据阅读范围的诊断

`configs/retrieval_reader40.json` 在均衡100候选配置上，让答案模型阅读重排前40篇文档的片段，并要求短引用和完整回答所需字段。只有逐字验证有效的引用文档才优先进入最终列表，其余位置由原重排序列表补齐，最终仍最多返回10篇文档、5段引用。没有有效答案时保留原重排序前10篇。

```bash
bash run.sh --config configs/retrieval_reader40.json replay \
  --source output/train10_pool_repair/balanced100 --answer-only \
  --output output/train10_pool_repair/reader40 --evaluate
```

`--answer-only` 固定已保存的候选和重排序顺序，仅允许修改答案阅读数量、风格、引用文档选择开关与输出token上限。这次记录仅包含新执行的答案生成费用和时间。40篇是送入模型的候选证据数量，课程输出上限10篇仍保持。逐字引用有效不等于语义证明充分，仍需要离线检查答案与约束。这个诊断同时改变阅读范围、提示词和最终文档选择；若正式报告要区分各因素贡献，还需分别消融。默认配置尚未切换到该实验版本。

## L1/L2/L3层级检索与向上聚合

层级元数据位于 `cache/hierarchy_groups3_v1/`，与现有向量索引分开保存。L1为文档；L2为按原文顺序分组的连续段落，每组最多3个现有叶片段；L3为原有236,103个片段。此版本的L2是确定性连续分组，尚未做语义章节识别。父节点保存原文位置，直接取原文连续片段，不生成摘要、不重新调用embedding。

三组配置复用同一批叶节点召回，先处理上下文节点，再保留50个候选做重排序：

- `leaf`：只用原L3片段。
- `fixed`：每次命中都固定扩展到对应L2，并合并重复父节点。
- `auto`：以RRF前100个不同叶节点作为命中支持；同一L2至少命中2个相邻不同叶节点，去重原文覆盖率达到60%时升到L2；同一L1至少有2个L2被升格、覆盖率达到60%且全文不超过7200字符时再升到L1。

重复查询命中同一叶节点不会重复计数；重叠字符只计一次；父节点使用贡献叶节点的最大RRF分数，不按文档长度或片段数量累加。升格发生在50候选截断之前，避免已经找到的相邻证据被截断。父节点没有向量，后续检索继续搜索L3。

```bash
bash run.sh --config configs/retrieval_hierarchy_leaf.json replay \
  --source output/train10_v1/feedback --hierarchy \
  --output output/train10_hierarchy_v1/leaf --evaluate

bash run.sh --config configs/retrieval_hierarchy_fixed.json replay \
  --source output/train10_v1/feedback --hierarchy \
  --output output/train10_hierarchy_v1/fixed --evaluate

bash run.sh --config configs/retrieval_hierarchy_auto.json replay \
  --source output/train10_v1/feedback --hierarchy \
  --output output/train10_hierarchy_v1/auto --evaluate

bash run.sh compare --hierarchy \
  --runs output/train10_hierarchy_v1/leaf output/train10_hierarchy_v1/fixed output/train10_hierarchy_v1/auto \
  --output output/train10_hierarchy_v1/comparison
```

三组共同使用短引用提示词、2000输出token上限、最多10篇答案输入文档、每篇7200字符上限。只有 `context_strategy` 不同；实际输入token可能不同，需同时报告资源消耗。该对照使用原补搜版缓存的查询，不能代表层级上下文影响首轮问题改写后的完整效果。正式运行可用同一配置执行 `run` / `experiments`，并重新评估完整训练/验证集。默认配置仍保留原方案。

## 层级检索V2：章节、分支保留与双表示

V2的L2优先沿原文标题、常见章节名和独立标题行划分；过长或无标题的区域按最多6000字符连续打包。已有L3片段按中心所在章节归组，父节点范围覆盖原片段，引用仍取连续原文。这是基于原文结构的规则检测，不是模型生成的语义摘要。新层级元数据在 `cache/hierarchy_sections_v2/`，L1/L2/L3分别为10,000/99,708/236,103个节点，无新增embedding调用。

`anchored_branch`先保留原RRF前50个候选，再轮流补入每条BM25/向量分支的新文档，补到100叶候选。每个文档仍至多3个叶片段。动态升格的命中支持改为各分支前30个不同叶节点的并集，不再仅取全局融合前100。重复节点、重叠文本继续去重。

`dual`保留全部选中的叶节点，再为每篇候选文档增加最多一个父节点上下文视图，最多额外100个父节点。满足聚合门槛时可使用升格L2/L1；孤立命中也可附加所在章节上下文，但不会被计作“多个叶节点触发升格”。与叶片段完全相同的父节点不重复发送。两种表示一起重排序，以每篇文档排名最高的表示作为答案输入。

V2共有四份配置：

- `retrieval_hierarchy_v2_leaf_only.json`：分支候选保留，仅100个叶节点，对照父节点上下文的收益。
- `retrieval_hierarchy_v2_full.json`：章节结构、分支保留、叶/父双表示完整方案。
- `retrieval_hierarchy_v2_no_branch.json`：移除分支候选和支持保留，使用普通RRF100和全局前100支持。
- `retrieval_hierarchy_v2_no_sections.json`：保留分支和双表示，但沿用旧的连续三叶分组。

```bash
bash run.sh --config configs/retrieval_hierarchy_v2_full.json replay \
  --source output/train10_v1/feedback --hierarchy \
  --output output/train10_hierarchy_v2/full --evaluate

bash run.sh compare --hierarchy-v2 \
  --runs output/train10_hierarchy_v2/leaf_only output/train10_hierarchy_v2/full \
         output/train10_hierarchy_v2/no_branch output/train10_hierarchy_v2/no_sections \
  --output output/train10_hierarchy_v2/comparison
```

其余三组使用对应配置与输出目录，运行方式相同。对照共同固定模型、原召回记录、答案提示词和输出上限；实际父节点数量与输入token不同，必须单列资源成本。移除分支消融同时移除了分支候选分配与分支命中支持，检验的是这组分支保留机制的整体贡献。原V1的50候选成绩只作历史参考；不能把V2候选数量增加的收益全部归因于层级结构。

四组10题实验已完成，详细结果和逐题诊断保存于 `output/train10_hierarchy_v2/comparison/analysis.md` 与 `diagnostics.json/csv`。本轮叶节点对照、完整版、移除分支、沿用三叶分组的 Hit@10 分别为4/10、4/10、4/10、5/10，AnswerEM分别为1/10、2/10、2/10、2/10。标题规则没有在这个样本中提高命中；三叶分组版只救回一道论文题的文档，仍未答对该题。完整标题版/三叶分组版输入token分别为叶对照的约2.25/2.48倍，需结合成本评估。结果来自训练题缓存阶段回放，不代表完整验证集结论。

## 按线索检索、关系核验与完整答案

`configs/retrieval_clue_chain.json` 与 `clue_chain` 方法实现以下固定流程，复用全部现有文档向量：

1. 将问题拆成至多5组可检索条件，保留年份、序号、距离与实体关系，列出答案字段及决定身份的关键条件。
2. 原题与每条线索分别执行BM25和向量检索；查询embedding按批请求。仍使用分支候选保留及原三叶分组的叶/父双表示重排。
3. 读取最多24篇文档：优先16篇全局重排候选，再按各检索分支补充不同文档。每篇读取实际原文头部最多2200字符及命中区域上下文最多4500字符，按最多600字符连续区间编为证据单元。
4. 模型逐实体核验各条件，记录“支持／矛盾／未知”、原文证据ID和关系说明。补搜最多3条，每条必须包含当前原文中出现的实体，并有包含该实体的证据锚点。至多再检索、重排和核验一轮，没有无限循环或模型工具调用。
5. 按关键条件、矛盾和字段完整性聚合候选。只让所有关键条件获得模型支持、无矛盾且答案字段完整的候选进入生成。按字段顺序用分号连接答案；最终证据最多5段，并须覆盖每个关键条件。每段直接按证据ID取原文和位置，不让模型重新抄写引文。

“模型支持”是模型对关系的判断，程序只能验证原文出处与字面一致性，不能保证该关系判断为真。序号作者与机构编号、形容词与歌曲名称等错误仍需离线核查。没有完整候选时保留检索文档和空答案，不把缺失关系当作已经证实。

```bash
bash run.sh --config configs/retrieval_clue_chain.json run \
  --split train --variant clue_chain --limit 10 \
  --output output/train10_clue_chain_v1/full --evaluate

bash run.sh --config configs/retrieval_clue_chain.json run \
  --split train --variant feedback --limit 10 \
  --output output/train10_clue_chain_v1/feedback_control --evaluate

bash run.sh compare \
  --runs output/train10_clue_chain_v1/feedback_control output/train10_clue_chain_v1/full \
  --output output/train10_clue_chain_v1/comparison
```

这是相同索引、相同题目与配置上的两种完整方法比较，阅读范围与API调用预算不同，不是单因素消融。每个步骤、条件、核验结果和原文证据均保存到逐题trace；答案每题完成后自动写入结果。API请求、token和端到端耗时另行记录；重跑请使用新的输出目录。此流程不读取答案标签；只有运行完成后的独立评估读取标签。

### 本轮结果与字段补全修复

新跑旧流程对照为Hit@10 6/10、AnswerEM 2/10；新线索流程为5/10、0/10，首版10题全部留空。固定新召回并改用普通答案生成后为5/10、1/10。详见 `output/train10_clue_chain_v1/comparison/analysis.md` 和 `diagnostics.json/csv`。原始召回含gold达到9/10，但重排候选池只保留6/10；核验还混淆了中间人物与目标组织/矿物。因此当前实验未体现收益。

`configs/retrieval_clue_chain_complete.json`启用 `clue_complete_fields_at_generation`：关键条件受支持且无矛盾的候选可进入生成，由生成阶段从该候选相关原文中补全字段；最终仍须字段完整、值出现在引用原文中、证据覆盖每个关键条件。首版配置保留原来的门槛，以便复现失败结果。

```bash
bash run.sh --config configs/retrieval_clue_chain.json replay \
  --source output/train10_clue_chain_v1/full --answer-only \
  --output output/train10_clue_chain_v1/answer_ablation --evaluate

bash run.sh --config configs/retrieval_clue_chain_complete.json replay \
  --source output/train10_clue_chain_v1/full --clue-fields \
  --output output/train10_clue_chain_v1/field_repair --evaluate

.venv/bin/python -m retrieval.clue_analysis --root output/train10_clue_chain_v1
```

字段修复固定已经保存的关系判断，只新增2次最终生成调用；建筑题补出国家，但名称仍带类型词，整体EM仍0/10。该修复尚未另跑端到端10题，报告中按阶段资源单列。下一版需要显式中间实体与关系图、按中间实体补搜及状态一致性核查，不能只放宽弃答门槛。66项测试通过；实验配置已可运行，原始默认配置仍保留。

## 分查询重排与结构化阅读（2026-10-18）

本轮先检验两项可独立开关的改进：对同一候选池分别按原题和两条扩展查询重排；以及补充原文头部/父段/目录、读取20篇并按字段引用原文的阅读器。`branch_reader`仍是固定检索流程，无模型工具调用，不重新构建文档向量。

配置：

- `configs/retrieval_branch_only.json`：分查询重排＋原阅读。
- `configs/retrieval_reader_only.json`：原重排＋结构化阅读。
- `configs/retrieval_branch_reader.json`：两项组合，亦用于四组交叉实验。

端到端入口示例（会发起新的API请求，请使用新的输出目录）：

```bash
bash run.sh --config configs/retrieval_branch_only.json run \
  --split dev --variant branch_reader --limit 10 \
  --output output/branch_only_new_run --evaluate
```

匹配的2×2阶段实验复用`feedback`运行的召回和查询，对相同候选池新跑一次原题重排和两次分支重排，然后分别生成四组答案：

```bash
.venv/bin/python -m retrieval.branch_experiment \
  --config configs/retrieval_branch_reader.json \
  --source output/train10_clue_chain_v1/feedback_control \
  --output output/branch_reader_new_trial

.venv/bin/python -m retrieval.branch_analysis --root output/branch_reader_20261018
```

四组参数在验证前冻结，已完成训练10题和验证前10题，共80份答案。训练/验证AnswerEM分别为：原重排原阅读2/10、1/10；分查询重排2/10、3/10；新阅读3/10、2/10；两项组合2/10、2/10。所有组Hit@10均为6/10。新增正确答案表明改动可能传递到答案，但小样本单次运行不能证明稳定提升；组合不优于单项。默认配置不变。

新阅读的姓名字段可能被分号拆开（例如`Shafeer; Sait`），精确匹配会判错；该格式问题尚未在冻结版本中修复，报告保留原成绩。另有页码前缀导致目录识别失败、致谢后半段超出阅读窗口等明确问题。下一步应优先做文档内定位、姓名完整输出与少量显式约束检查，再在未参与调参的题目上验证。

完整结果在`output/branch_reader_20261018/comparison/analysis.md`；`tables.md`记录全量指标、配对消融、逐题答案和资源，`diagnostics.json`含原文证据。答案逐题保存，无运行错误，71项代码测试通过。各实验组资源仅含答案调用；共享重排单列，不能将其当成端到端耗时。新建验证对照及四组实验共210次新增API请求，输入13,240,761 token，输出14,452 token。未配置单价，不估算人民币费用。

## 文档内二次找证据（2026-10-20）

`retrieval/intradoc.py`只在已经选定的文档中搜索，不改变召回与重排，也不新增文档向量或重排API调用。保留旧阅读区间，在每篇文档中最多新增4000原文字符。新增区间按原始偏移取证；OCR空格归一化只用于文本匹配。

- `configs/retrieval_intradoc.json`：全文滑窗词项评分，结合关系词和目录/致谢/作者/时间线定位。
- `configs/retrieval_intradoc_adjacent.json`：相同额外上限，直接在原命中处向后、再向前扩窗，用作消融。
- 未设置`reader_local_mode`或设置为`off`时，保持上一版结构化阅读方式。

```bash
# 完整流程；offset为跳过的题数，下面运行验证集第11—20题。
bash run.sh --config configs/retrieval_intradoc.json run \
  --split dev --variant branch_reader --offset 10 --limit 10 \
  --output output/intradoc_new_run --evaluate

# 固定缓存召回和重排，重新运行原阅读/邻近扩窗/二次查找三组答案。
.venv/bin/python -m retrieval.intradoc_experiment \
  --source output/intradoc_20261020/dev_new10_source \
  --output output/intradoc_new_trial

# 离线统计本轮三批实验，无API请求。
.venv/bin/python -m retrieval.intradoc_analysis --root output/intradoc_20261020
```

`--offset`仅用于train/dev分批试验，test仍必须完整运行。所有运行使用新的输出目录，原始结果不会被覆盖。

本轮完成开发训练10题、已见验证10题、预先指定的新增验证10题，三组共90份答案。原阅读/邻近扩窗/二次查找的AnswerEM依次为：开发训练3/10、3/10、4/10；已见验证2/10、3/10、2/10；新增验证5/10、6/10、6/10。每批的三组Hit@10均相同，分别为6/10、6/10、9/10。二次查找救回目录题，扩窗救回致谢题，新验证集两者都救回博客题；尚未证明二次查找整体优于扩窗。

本轮只改变证据区间，保留原答案提示词及姓名/日期序列化，相关分号格式错误仍按原EM计分。目录窗口有时会盖过更相关的致谢窗口，词项评分也可能选中背景段落；这些是当前版本已知限制。默认配置继续保留，题型路由组合尚未实验。

详细报告在`output/intradoc_20261020/comparison/analysis.md`，完整指标与逐题答案在同目录`tables.md`，原文位置、引用与配对诊断在`diagnostics.json`。冻结代码、配置、计划及开发案例的目标区间覆盖检查都已保存。75项测试通过，90份输出全部通过格式和原文字面引用检查，没有运行错误。

新增验证题的答案输入token从305,704增加到498,133（扩窗）和505,400（二次查找），约为原阅读1.6—1.7倍。本轮含新验证召回缓存构建共160次API请求，输入7,336,801 token、输出17,932 token；单价未知。各组资源是缓存后的阅读/生成阶段资源，不能当作端到端成本或耗时。

## 目标关系取证与答案字段约束（2026-10-20，修复版）

`retrieval/target_reader.py`先通过一次只读问题的API调用规划所求对象、目标关系、原文定位类型和输出字段。目标句必须逐字出现在问题中；可选关系短语若不匹配原问题则丢弃。规划不读取标签，也不接收文档来猜答案。

目标取证使用`reader_local_mode: target`，优先定位所求关系及相应原文章节，例如致谢中的丈夫姓名；背景词项降权。仍保留旧证据、每篇最多新增4000字符，并在不足时回退到邻近扩窗。答案字段约束通过`reader_target_schema_enabled: true`启用；模型收到规划的字段要求，程序检查输出字段名称/顺序。字段正确性与事实关系仍可能被模型误判。

配置与命令：

- `configs/retrieval_target_evidence.json`：目标取证＋原回答。
- `configs/retrieval_target_contract.json`：简单扩窗＋字段约束。
- `configs/retrieval_target_reader.json`：两项组合。

```bash
bash run.sh --config configs/retrieval_target_contract.json run \
  --split dev --variant branch_reader --offset 20 --limit 10 \
  --output output/target_contract_new_run --evaluate

.venv/bin/python -m retrieval.target_experiment \
  --source output/target_reader_20261020/heldout10_source \
  --output output/target_new_trial

.venv/bin/python -m retrieval.target_analysis --root output/target_reader_v2_20261020
```

四组实验固定召回、候选池、排名与阅读文档；每题规划共享一次，各组各调用一次回答。已见10道案例按已知问题定向选取，仅供诊断；新增验证为预先选择的dev第21—30题。修复版20题四组共80条结果，原扩窗、仅目标取证、仅字段约束、两项组合的AnswerEM分别为：已见案例3/10、4/10、4/10、5/10；新增验证1/10、1/10、2/10、2/10。

新增验证的唯一EM改善是`Sam; O'Brien`变为`Sam O'Brien`，属于输出形式改进。四组最终Hit@10均为5/10，目标取证没有新增事实答对。覆盖诊断为原召回8/10、候选池7/10、阅读文档5/10；文档内方法无法补救未进入阅读器的正确文档。默认配置没有替换为组合版。

首版因辅助关系短语逐字校验过严，8/20题规划失败，保留在`output/target_reader_20261020/`。修复只丢弃不合格的可选短语，未按验证标签调整检索/生成参数；修复版全部重跑并保存在`output/target_reader_v2_20261020/`。首版在验证前冻结，修复版是在观察校验失败后修订，不能混称完全未见过运行状态。两版答案没有择优拼接。

81项代码测试通过。修复版20份规划全部有效，80条结果含2条API错误：同一道题1237的两个目标取证组被服务商内容检查拒绝，保留在分母。模型另有引用数量超限导致弃答、规划漏体育场字段、博客名误判等问题。详见`output/target_reader_v2_20261020/comparison/analysis.md`、`tables.md`及`diagnostics.json`。

含首版、修复版和新验证召回缓存，本轮实际共246次请求，已返回的用量为输入9,920,324 token、输出24,583 token。两次失败请求无用量，因此完整总token未知；不将未知记为0，也不估算人民币费用。未重建文档向量。答案、规划、原文区间、错误、冻结配置/代码和配对结果均已保存。

## 文档候选与阅读补位（2026-10-20）

`retrieval/document_selection.py`提供两项不读取标签、不新增模型推理的策略：

- `final_candidate_strategy: document_consensus`：仅在原问题加两条改写完成后的最终候选阶段启用。各召回流对同一文档只计首次命中，按原片段名次计算文档RRF；优先给不同文档分配100个叶片段名额，各篇取片段RRF最高的一片，再增加原有父节点上下文。初始反馈检索保持原方案。
- `reader_selection: document_consensus`、`reader_rerank_seed: 10`：保留全局重排前10篇，其余10篇按文档RRF从当前候选池内补位，各篇仍取其重排最高分片段。最终输出仍最多10篇，答案引用可提升被阅读文档的输出位置。

运行配置为`configs/retrieval_document_selection.json`，原默认配置未改。算法会在不同文档之间重新分配预算；叶片段上限100、父节点上限100、阅读20篇保持一致，但实际父节点数、输入字符和token可能改变，不是等token对照。

```bash
.venv/bin/python -m retrieval.selection_experiment \
  --source output/target_reader_20261020/heldout10_source \
  --output output/selection_new_trial

bash run.sh --config configs/retrieval_document_selection.json run \
  --split dev --variant branch_reader --offset 30 --limit 10 \
  --output output/selection_fresh_run --evaluate

.venv/bin/python -m retrieval.selection_analysis --root output/selection_20261020
```

本轮固定dev第21–30题作已见诊断、第31–40题作新增验证，并预先冻结代码和配置。每批分别运行原方案、仅文档候选、仅阅读补位、两项合用；同池重排共享一次，答案分别生成。第41–50题仍未用于开发。完整运行保存到`output/selection_20261020/`；分析报告包含阶段覆盖、配对得失、逐题答案和实际API消耗。

实际结果：已见10题四组AnswerEM均1/10；新增10题依次为3/10、4/10、4/10、4/10，最终Hit@10分别在两批固定为5/10、9/10。新增唯一EM改善为202，来自不再多输出题目未要求的字段，目标人名原先已找到；没有新实体识别成功证据。文档候选救回1237但丢失209，覆盖不变；阅读补位救回1026的文档但答案仍错。191在所有组都生成了正确人名，部分组引用超限导致弃答，其他组仍因`Tim; Ellis`的格式失分。组合方案暂不替换默认配置。

85项测试通过，80份结果全部通过结构与原文字面引用检查，其中3份为达到输出token上限的运行错误，计入分母。新增验证没有运行错误。全轮170次API请求，输入10,643,301 token、输出21,675 token，含新验证来源调用、共享重排及全部四组回答；本轮usage完整，单价未知，不估算人民币费用。详细结果与案例复核见`output/selection_20261020/comparison/analysis.md`，原始模型输出/引用/各阶段排名见`diagnostics.json`和对应traces。

## 答案输出协议与确定性格式（2026-10-20）

本轮固定邻近扩窗方案的召回、重排和20篇阅读原文，单独研究输出协议。`retrieval/answer_protocol.py`不读取标签。

- `reader_answer_format: canonical`：将连续、明确的first/middle/last name组件合成姓名，将完整明确的英文月份/ISO日期或day/month/year组件转换为DD/MM/YYYY。歧义、不完整、非法日期保持原值；题目已指定日期格式时保留原生成格式。其他字段不删除，引用不改变。只应用于通过原验证器的回答。
- `reader_output_protocol: compact`：保留事实判断提示，只替换输出说明，要求只回答所问字段、姓名/日期完整输出、每字段1–2个必要引用、全局最多5个不同ID。没有额外规划调用，超限引用仍拒收，不事后裁剪重判。
- `configs/retrieval_answer_format.json`、`retrieval_answer_compact.json`、`retrieval_answer_protocol.json`分别为仅格式、仅精简协议、两项组合。

```bash
.venv/bin/python -m retrieval.protocol_experiment \
  --source output/selection_20261020/dev_seen10/baseline \
  --output output/protocol_new_trial

.venv/bin/python -m retrieval.protocol_analysis --root output/protocol_20261020

bash run.sh --config configs/retrieval_answer_protocol.json run \
  --split dev --variant branch_reader --offset 40 --limit 10 \
  --output output/protocol_fresh_run --evaluate
```

试验采用已见dev第21–40题和预先指定的新dev第41–50题。原协议回答缓存重放，新协议每题生成一次，同一原始响应分别由两个序列化器输出，形成2×2消融。仅格式组与原方案的模型响应、引用、文档顺序和状态完全相同，因而格式收益不会混入生成随机变化。协议因素仍为单次生成对照。本轮之后所有dev题都已见，后续不能再将其称为未见验证；test始终未用于开发。

实际结果：已见20题四组AnswerEM为4/20、7/20、8/20、9/20；新验证10题为2/10、4/10、3/10、3/10。新验证最终Hit@10全部10/10。仅格式修正30题共增加5个EM得分，无EM下降，不新增API；推荐优先保留`configs/retrieval_answer_format.json`。该收益属于姓名/日期表示修复，不能算检索或事实推理提升。

精简协议修复了191的引用超限和202的多余字段，但新验证540将“截至2023年12月31日”的条件误作输出字段，导致组合版少于仅格式。1005、324已找到正确人名却引用不存在的证据ID，仍弃答；本轮未猜测或修补ID。1193的新协议赛事与年份语义接近标准答案，但正式EM仍0，未扩展评分规则。默认基线配置保留，协议版只作为实验选项。

93项测试通过；120条评测输出通过结构/原文引用检查，4条error源于2份原始响应截断（1份历史、1份本轮新增），均计入分母。新验证无运行错误。新增100次API请求，输入5,063,041 token、输出7,016 token，usage完整，单价未知。详细报告、配对变化和逐题原始字段见`output/protocol_20261020/comparison/analysis.md`、`summary.json`、`diagnostics.json`。
