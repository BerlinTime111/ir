# IR 2026 检索大作业

基于 BrowseComp-Plus 课程子集（`IR2026-BCP-200-v1`，10,000 篇固定本地语料；train 100 / dev 50 / test 50，运行协议 `ir2026.retrieval.v2`）的多跳检索与证据问答系统。

## 文档导航

- **[SETUP.md](SETUP.md)**：组内同学开箱步骤（克隆仓库、群文件压缩包解压、依赖安装、双平台密钥配置与离线校验）。
- **[BASELINE_GUIDE.md](BASELINE_GUIDE.md)**：Baseline 1 / Baseline 2 详细架构、完整 `dev` 50 题实验结果、失败漏斗诊断，以及后续改进与消融开发指南。
- **[SPEC.md](SPEC.md)**：课程提交格式、预算限制与评分规则。
- **[DATA_USE.md](DATA_USE.md)**：数据来源与防污染规范。

---

## 当前 Baseline 完整验证集（`dev` 50 题）结果

共享底座：本地 SQLite FTS5 BM25 + `qwen3.7-text-embedding-flash`（1024 维单层 L3 切块）+ `qwen3-rerank` + `deepseek-flash`（禁用联网）。以下三组均 0 错误通过 `check_results.py --split dev --submission`：

| 方法 | `method_type` | Hit@1 | Hit@5 | **Hit@10（主指标）** | EvidenceRecall@10 | AnswerEM（辅助） | 平均工具数 | 平均耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25`（传统参照） | `retrieval` | 0.12 | 0.34 | **0.44** (22/50) | 0.2144 | 0.00 | 0.0 | 0.38 s |
| **Baseline 1 (`hybrid_baseline`)** | `retrieval` | 0.26 | 0.56 | **0.58** (29/50) | 0.2907 | 0.24 (12/50) | 0.0 | 1.96 s |
| **Baseline 2 (`agent_basic`)** | `agent` | **0.78** | **0.94** | **0.94** (47/50) | **0.7540** | **0.44** (22/50) | 10.5 | 13.87 s |

---

## 快速运行

请先按 [SETUP.md](SETUP.md) 解压群文件数据包与向量索引，并配置个人密钥（百炼 `qwen.txt` / `DASHSCOPE_API_KEY` 与 DeepSeek `deepseek.txt` / `DEEPSEEK_API_KEY`）：

```bash
# 1. 运行全量本地单元测试（0 API 费用）
.venv/bin/python -m unittest discover -s tests

# 2. 检查三路 API 连通性
bash run.sh --config configs/baseline1_deepseek_flash.json doctor

# 3. 运行 Baseline 1（单轮混合检索 + deepseek-flash）
bash run.sh --config configs/baseline1_deepseek_flash.json run \
  --split dev --variant baseline --output output/baseline1_hybrid_deepseek_dev50 --evaluate

# 4. 运行 Baseline 2（最简 ReAct Agent + deepseek-flash）
bash run.sh --config configs/baseline2_agent_deepseek_flash.json run \
  --split dev --variant agent_basic --output output/baseline2_agent_deepseek_dev50 --evaluate
```

最终测试集（冻结最终方案后统一运行全部 50 题）：
```bash
bash run.sh --config <最终冻结配置.json> run \
  --split test --variant <最终方法> --output output/test_final --evaluate
```

---

## 核心目录结构

```text
.
├── SETUP.md                                 # 组内同学开箱安装与群文件解压步骤
├── BASELINE_GUIDE.md                        # Baseline 1/2 架构、详细结果与改进切入点
├── SPEC.md / DATA_USE.md                    # 课程评测协议与防污染说明
├── run.sh                                   # 统一运行入口
├── configs/
│   ├── default.json                         # 课程固定硬预算与协议版本
│   ├── baseline1_deepseek_flash.json        # Baseline 1 冻结配置（单轮混合检索）
│   └── baseline2_agent_deepseek_flash.json  # Baseline 2 冻结配置（最简 ReAct Agent）
├── retrieval/
│   ├── cli.py                               # 命令行与批量评测入口
│   ├── index.py                             # SQLite FTS5 BM25 + 向量检索索引
│   ├── api.py / settings.py                 # 双平台 API 客户端、密钥脱敏与配置校验
│   ├── pipeline.py                          # Baseline 1 单轮混合检索流水线
│   └── agent_baseline.py                    # Baseline 2 最简 ReAct Agent（改进主入口）
├── tests/                                   # 48 项单元测试（合成语料 + Mock API）
├── ir2026.py / check_results.py / evaluate.py / verify_data.py
└── (以下本地目录已在 .gitignore 中排除，不入库)
    ├── corpus/                              # 10,000 篇原始语料
    ├── datas/                               # train / dev / test 问题与标注
    ├── cache/hybrid_flash_v1/               # 已构建好的 BM25 + 向量索引
    ├── output/                              # 实验输出与轨迹日志
    └── qwen.txt / deepseek.txt              # 个人 API 密钥
```

---

## 核心规则提醒

- **硬预算**：每题 ≤ 600 秒，最多返回 10 篇有序文档与 5 段连续原文引用（每段 20–1200 字符）；Agent 工具调用 ≤ 32 次，单次观测 ≤ 12,000 字符。
- **防泄露与防污染**：检索时不访问标签、不联网搜索；`test` 集不得用于训练或调参；禁止将密钥、`corpus/`、`datas/`、`cache/` 和 `output/` 上传至公开仓库。
