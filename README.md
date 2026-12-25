# CyberStand

> **纯本地离线、零第三方依赖的赛博分身聊天语料深度清洗工具**  
> 专为微信 / IM 导出聊天记录设计，接收 `JSON` / `JSONL`，输出可直接用于 `mlx-lm`、`LLaMA-Factory` 微调（SFT）及 RAG 记忆库的高质量脱敏语料。

## 为什么需要二次深度清洗？

直接拿导出的聊天记录去微调大模型，常见翻车包括：
- 模型变成**「嗯 / 好的 / 哈哈」复读机**（高频敷衍回复占比过高）；
- 莫名其妙吐出**淘宝/抖音分享口令、纯 URL、快递单号、报错日志或转发小作文**；
- 50~100 轮的超长会话撑爆显存、稀释注意力；
- 真实姓名、住址、学校、密码、Token、代理节点等隐私被微调进模型权重。

**CyberStand** 将上述问题抽象为可配置、可审计、可复现的 6 阶段本地流水线，仅使用 Python 3 标准库，全程离线运行。

---

## 核心功能与清洗流水线

```text
JSON / JSONL / 原始微信导出 JSON
  │
  ├─ 1. 隐私二次脱敏 & 凭据防泄（JWT / API Key / 代理 URI / 密码 / 手机号 / 自定义词表）
  ├─ 2. 剔除“非本人表达”脏内容（刷屏压缩 → 行级剥离口令/URL/快递单号 → 整条过滤日志/AI粘贴/超长文 → 断句切分）
  ├─ 3. 角色严格交替规范化（合并连续同角色消息、裁齐 user 开头与 assistant 结尾）
  ├─ 4. 滑动窗口切分过长对话（4~12 轮紧凑片段，保留 1~2 轮重叠，限制单片段字符数）
  ├─ 5. 高频敷衍词降采样 & 低信息量短互回剔除（固定种子抽样保留 5%~10%，豁免优质长回复）
  └─ 6. 精确去重 & 按原会话分组切分 train / valid（彻底杜绝滑动窗口重叠导致的数据泄露）
```

### 规则亮点

| 阶段 | 能力说明 |
| :--- | :--- |
| **隐私二次脱敏** | 内置手机号、身份证、银行卡、邮箱、验证码、明文/随机密码、JWT、API Key、代理 URI（`vless://` 等）脱敏；支持本地 `config/sensitive_words.json`（`{"真实词": "替换词"}`，最长词优先匹配，支持 `_regex` 自定义正则）。 |
| **行级脏内容剥离** | 微信连发合并后的多行气泡中，精准剔除淘宝/抖音/小红书/B站分享口令、纯 URL 行、快递单号与系统占位符，**保留同一条消息里你自己打的正常聊天文字**。 |
| **刷屏/复读压缩** | 在超长判定之前，将 `[流泪]×50`、`哈哈×30`、短语刷屏压缩为自然长度，保留个人情绪表达而不误杀。 |
| **非本人表达过滤** | 自动识别复制粘贴的 Markdown/AI 回复、代码块与报错日志（Traceback/部署错误）、超长小作文；整条丢弃时在断点切分会话，避免上下文错位拼接。 |
| **敷衍词降采样** | 直接丢弃整段低信息量短互回（如 `user: 到了` → `assistant: 好的`）；对敷衍占比过高的片段按比例降采样（默认保留 `8%`），兼顾信息密度与日常人味。 |
| **滑动窗口 & 防泄露切分** | 长会话切分为 4~12 轮（相邻 2 轮重叠）；导出 `train.jsonl` / `valid.jsonl` 时按原始会话分组切分，防止重叠窗口跨集泄露。 |
| **体检 & 审计机制** | 支持 `--inspect-only` 预演统计报告，并导出 `audit_dropped.jsonl` 抽样记录每条删改的前后对照，方便人工核对有无误杀。 |

---

## 目录结构

```text
CyberStand/
├── clean_corpus.py                  # CLI 入口（零外部依赖，Python 3.10+）
├── cleaner/
│   ├── config.py                    # 规则配置数据类与加载/校验
│   ├── io_utils.py                  # JSON / JSONL / ShareGPT / 原始微信导出自适应读写
│   ├── rules.py                     # 脱敏、刷屏压缩、脏内容剔除、敷衍判定引擎
│   ├── pipeline.py                  # 多阶段流水线、滑动窗口、去重与防泄露切分
│   └── report.py                    # 终端体检看板、JSON 统计报告与审计样例导出
├── config/
│   ├── cleaner_config.json          # 默认规则配置（可直接按需微调）
│   └── sensitive_words.example.json # 自定义脱敏词表模板
└── tests/
    └── test_cleaner.py              # 单元测试套件
```

---

## 快速开始

### 环境要求
- Python 3.10+（无需 `pip install` 任何第三方包）

### 1. 配置本地自定义脱敏词表

复制模板创建你自己的本地词表（`config/sensitive_words.json` 已被 `.gitignore` 忽略，不会提交到仓库）：

```bash
cp config/sensitive_words.example.json config/sensitive_words.json
```

按 `{"真实词": "替换词"}` 编辑 `config/sensitive_words.json`：

```json
{
  "你的真实姓名": "我",
  "某朋友真实姓名": "某同学",
  "某某小区": "某小区",
  "某某大学": "某高校",
  "_regex": {
    "(?<!\\d)209\\d{5}(?!\\d)": "[学号]"
  }
}
```

### 2. 先跑一次数据体检（推荐）

只看统计指标并导出删改抽样，不写入清洗后的语料：

```bash
python3 clean_corpus.py \
  -i your_chat_corpus.jsonl \
  --inspect-only \
  --report output/report.json \
  --audit-dropped output/audit_dropped.jsonl
```

打开 `output/audit_dropped.jsonl` 抽查被删/被改的样例，确认无误杀即可正式导出。

### 3. 一键清洗并生成微调 + RAG 数据集

```bash
python3 clean_corpus.py \
  -i your_chat_corpus.jsonl \
  -o output/cleaned_corpus.jsonl \
  --split-dir output/sft \
  --rag-output output/rag_corpus.jsonl \
  --report output/report.json \
  --audit-dropped output/audit_dropped.jsonl
```

产出文件说明：
- `output/cleaned_corpus.jsonl`：全量清洗后的 SFT 语料（将输出后缀改为 `.json` 则自动输出 JSON 数组）
- `output/sft/train.jsonl` & `output/sft/valid.jsonl`：9:1 按原会话分组切分的纯净 `{"messages": [...]}`，可直接用于 `mlx-lm` / `LLaMA-Factory`
- `output/rag_corpus.jsonl`：已完成脱敏和脏内容过滤、但保留完整上下文的对话记录，用于 RAG 事实记忆库
- `output/report.json` & `output/audit_dropped.jsonl`：统计报告与删改审计样例

---

## 支持的输入与输出格式

### 输入（自动识别，支持单文件 / 多文件 / 目录）
1. **OpenAI Chat JSONL / JSON**：`{"contact_remark": "朋友A", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
2. **ShareGPT JSONL / JSON**：`{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}`
3. **原始微信导出 JSON**：`{"contact": {"remark": "...", "is_group": false}, "messages": [{"timestamp": 1700000000, "is_self": true, "type": "text", "content": "..."}]}`

### 常用 CLI 参数

```bash
# 只保留 >= 2 轮的多轮对话，敷衍会话保留率降为 5%，窗口切分为 4~10 轮
python3 clean_corpus.py -i chat.jsonl -o output/strict.jsonl \
  --min-rounds 2 \
  --filler-keep-rate 0.05 \
  --min-window-rounds 4 \
  --max-window-rounds 10 \
  --window-overlap 2

# 导出为 ShareGPT 格式 JSON 数组，并注入自定义 system prompt
python3 clean_corpus.py -i chat.jsonl -o output/sharegpt.json \
  --format sharegpt \
  --system-prompt "你是我本人，正在和{contact}日常聊天。"

# 一次传入多个 JSON 文件或整个文件夹
python3 clean_corpus.py -i ./raw_exports/ -o output/merged_clean.jsonl
```

完整参数可通过 `python3 clean_corpus.py --help` 查看，或直接修改 [config/cleaner_config.json](config/cleaner_config.json)。

---

## 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

## 隐私提醒

- 本工具所有处理均在本地离线完成，不发起任何网络请求。
- `.gitignore` 已默认忽略 `cyber_twin_corpus.jsonl`、`output/`、`config/sensitive_words.json` 及 `*.db` 文件，请勿手动强制提交个人聊天记录或真实脱敏词表到任何远程仓库。
