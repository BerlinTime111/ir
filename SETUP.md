# 组内同学快速上手步骤（开箱即用）

本说明面向同组同学：通过 **GitHub 代码仓库 + 群文件压缩包（语料 & 已构建好的向量索引）** 快速配置环境，无需重新付费构建 Embedding 索引。

> **前置准备**：
> 1. Python 3.10+（推荐 Python 3.12）
> 2. 从小组群文件下载以下两个压缩包（不含任何 API 密钥）：
>    - `course_data.tar.gz`（约 106 MB，含 `corpus/` 与 `datas/`）
>    - `hybrid_flash_v1.tar.gz`（约 853 MB，含 `cache/hybrid_flash_v1/` 完整 BM25 + 向量索引）
> 3. 准备自己的 API Key：
>    - 阿里云百炼 Key（用于 `qwen3.7-text-embedding-flash` 查询向量和 `qwen3-rerank` 重排）
>    - DeepSeek 官方 API Key（用于 `deepseek-flash` 阅读与 Agent 推理）

---

## 第 1 步：克隆仓库

```bash
git clone https://github.com/BerlinTime111/ir.git
cd ir
```

---

## 第 2 步：放入群文件压缩包并解压

将群文件下载的 `course_data.tar.gz` 和 `hybrid_flash_v1.tar.gz` 放到项目根目录（`ir/`）。

**（可选）核对文件完整性（SHA256）**：
- `course_data.tar.gz`：`ff2b808ac6d835526610bc58796032a0738936745df0eaa089a49b5e3cfaa4d1`
- `hybrid_flash_v1.tar.gz`：`aaf8671dba2510ff1f5d646bad4fade5b42d6fded503ef820731d6803df1d706`

```bash
# macOS / Linux 校验命令（可选）
shasum -a 256 course_data.tar.gz hybrid_flash_v1.tar.gz
```

**在项目根目录直接解压**（压缩包内路径已对齐，会自动解压到 `corpus/`、`datas/`、`cache/hybrid_flash_v1/`）：

```bash
tar -xzf course_data.tar.gz
tar -xzf hybrid_flash_v1.tar.gz
```

解压完成后可删除这两个 `.tar.gz` 压缩包以节省空间（切勿 `git add` 它们）。

---

## 第 3 步：安装 Python 依赖

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

> `run.sh` 会自动优先使用 `.venv/bin/python`。

---

## 第 4 步：离线验证数据、索引与单元测试（0 API 费用）

依次运行下面三条命令，确认本地环境 100% 就绪：

```bash
# 1. 校验 10,000 篇语料与问题集完整性
python3 verify_data.py --full

# 2. 检查向量索引状态（应显示 percent: 100.0, ready_for_hybrid_retrieval: true）
bash run.sh --config configs/baseline1_deepseek_flash.json status

# 3. 运行全量本地单元测试（应全部通过：Ran 48 tests ... OK）
.venv/bin/python -m unittest discover -s tests
```

---

## 第 5 步：配置个人 API 密钥并检查连通性

支持**环境变量**或**根目录密钥文件**两种方式（任选其一，密钥文件均已在 `.gitignore` 中排除，提交代码时请勿移除忽略规则）：

- **方式 A（推荐，本地文件）**：在项目根目录新建两个纯文本文件，各自只写一行密钥：
  - `qwen.txt`：填入你的阿里云百炼 API Key
  - `deepseek.txt`：填入你的 DeepSeek 官方 API Key
  ```bash
  chmod 600 qwen.txt deepseek.txt
  ```
- **方式 B（环境变量）**：
  ```bash
  export DASHSCOPE_API_KEY="你的百炼Key"
  export DEEPSEEK_API_KEY="你的DeepSeekKey"
  ```

用合成短文本测试 Embedding / Rerank / DeepSeek Chat 三路接口连通性：

```bash
bash run.sh --config configs/baseline1_deepseek_flash.json doctor
```

看到 `"rerank_ready": true` 且 `"chat_ready": true` 即表示配置成功。

---

## 第 6 步：运行 Baseline 与开始改进开发

### 复现两套 Baseline（完整 `dev` 50 题）

```bash
# 0. 零模型 BM25 参照（本地约 20s 跑完）
bash run.sh --config configs/baseline1_deepseek_flash.json run \
  --split dev --variant bm25 --output output/my_bm25_dev50 --evaluate

# 1. Baseline 1：单轮混合检索 + deepseek-flash（约 2 分钟）
bash run.sh --config configs/baseline1_deepseek_flash.json run \
  --split dev --variant baseline --output output/my_baseline1_dev50 --evaluate

# 2. Baseline 2：最简 ReAct Agent + deepseek-flash（约 12 分钟，支持 --resume 断点续跑）
bash run.sh --config configs/baseline2_agent_deepseek_flash.json run \
  --split dev --variant agent_basic --output output/my_baseline2_dev50 --evaluate
```

### 调试开发规范（重要）
- 调试新工具、提示词或参数时，请先用 `train` 集少量题目试跑（例如 `--split train --offset 10 --limit 5`），**不要在 `test` 集上调试或调参**。
- 两套 Baseline 的详细架构、dev 50 题基准成绩、失败诊断与推荐改进/消融切入点，请阅读 **[BASELINE_GUIDE.md](BASELINE_GUIDE.md)**。
