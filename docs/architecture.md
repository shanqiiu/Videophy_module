# VideoPhy-2 AutoEval — 技术架构方案

## 1. 项目背景

VideoPhy 是 ICLR 2025/2026 论文项目，目标是**自动评估 AI 生成视频的物理常识遵守程度**。

核心能力：
- 输入一个视频 + 文本描述 → 输出多维度质量评分
- 无需人工标注，模型自动判断视频是否"符合物理规律"

当前方案直接使用 **VideoPhy-2-AutoEval**（ICLR 2026），这是最新版本，评分更精细（1-5 量表）。

---

## 2. 评估维度

| 维度 | 含义 | 输出 | 示例问题 |
|---|---|---|---|
| **SA** (Semantic Adherence) | 视频内容是否与文本描述一致 | 1-5 分 | "视频是否匹配描述：'猫跳上桌子'？" |
| **PC** (Physical Commonsense) | 视频是否符合物理常识 | 1-5 分 | "视频是否遵守物理定律？" |
| **Rule** (Physical Rule) | 特定物理规则是否成立 | 0=违反 / 1=遵守 / 2=无法判断 | "球是否在重力作用下下落？" |
| **Joint** | 联合得分 | True/False | SA≥4 且 PC≥4 的比例 |

**业务价值**：可自动筛选生成质量低的视频，用于 T2V 模型评测、视频质量审核、AIGC 平台内容过滤等场景。

---

## 3. 模型架构

```
┌─────────────────────────────────────────────────┐
│              VideoPhy-2-AutoEval                 │
├─────────────────────────────────────────────────┤
│  基座模型: mPLUG-Owl-Video                       │
│  ├── Vision Encoder (ViT-L/14)    ← 视频帧编码    │
│  ├── Q-Former (Bridge)            ← 视觉-语言对齐  │
│  └── LLaMA-7B (Language Model)   ← 文本生成      │
│                                                   │
│  微调方式: LoRA (Low-Rank Adaptation)             │
│  ├── r=32, alpha=32, dropout=0.05                │
│  ├── 仅训练 language_model 的 attention/proj 层   │
│  └── 可训练参数: ~2% (对比全量 7B)                │
│                                                   │
│  训练数据: ~4600 条人工标注视频                    │
│  训练方式: Instruction Tuning                     │
│  初始化: VideoPhy-1 checkpoint → 继续微调          │
└─────────────────────────────────────────────────┘
```

### 推理流程

```
输入 CSV (videopath + caption)
        │
        ▼
┌──────────────────────┐
│  视频预处理            │
│  decord 抽取 32 帧     │
│  归一化 + resize       │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│  Prompt 构造           │
│  PROMPT_SA:            │
│  "<|video|> Does this  │
│   video match: {caption}│
│   ? Rate 1-5..."       │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│  mPLUG-Owl-Video       │
│  Vision Encoder →      │
│  Q-Former →            │
│  LLaMA-7B generate →   │
│  输出: "5" 或 "three"   │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│  分数解析              │
│  word match: "five"→5  │
│  digit fallback: "5"→5 │
│  default: 0            │
└──────┬───────────────┘
       │
       ▼
  输出 CSV (score 列)
```

---

## 4. API 服务设计

### 4.1 接口设计

```
POST /api/v1/evaluate/sa          # 语义一致性评估
POST /api/v1/evaluate/pc          # 物理常识评估
POST /api/v1/evaluate/rule        # 物理规则评估
POST /api/v1/evaluate/all         # 全维度评估（推荐）
GET  /api/v1/health               # 健康检查
```

### 4.2 请求/响应格式

**请求** (`POST /api/v1/evaluate/all`):
```json
{
  "videos": [
    {
      "video_url": "https://cdn.example.com/video1.mp4",
      "caption": "A cat jumps onto a wooden table"
    },
    {
      "video_path": "/data/videos/video2.mp4",
      "caption": "Water pours from a glass kettle"
    }
  ]
}
```

**响应**:
```json
{
  "results": [
    {
      "video_url": "https://cdn.example.com/video1.mp4",
      "caption": "A cat jumps onto a wooden table",
      "sa_score": 4,
      "pc_score": 3,
      "joint_pass": false
    },
    {
      "video_path": "/data/videos/video2.mp4",
      "caption": "Water pours from a glass kettle",
      "sa_score": 5,
      "pc_score": 5,
      "joint_pass": true
    }
  ],
  "summary": {
    "total": 2,
    "joint_pass_rate": 50.0
  }
}
```

### 4.3 核心模块

```
eval_runner.py          # 评估引擎（已实现）
├── load_model()        # 模型加载（单例，启动时加载一次）
├── run_inference()     # 单任务推理
├── compute_joint()     # 联合得分计算
└── print_summary()     # 统计摘要

api_server.py           # FastAPI 服务（待实现）
├── /evaluate/sa        # SA 评估端点
├── /evaluate/pc        # PC 评估端点
├── /evaluate/all       # 全维度评估（批量）
└── /health             # 存活检查
```

---

## 5. 性能基线

| 指标 | 数值 |
|---|---|
| 模型大小 | ~14GB（bf16） |
| 单视频推理耗时 | ~3-5 秒（A100）/ ~8-15 秒（RTX 3090） |
| 显存占用 | ~16GB（推理）/ ~25GB（训练） |
| 批量评估吞吐 | ~300-500 视频/小时（单 A100，三任务并行） |
| 输入限制 | 视频 ≤60s，分辨率自动 resize |

---

## 6. 与 VideoPhy-1 的差异

| | V1 (VideoCon-Physics) | V2 (AutoEval) |
|---|---|---|
| 评分粒度 | Yes/No 二值 | **1-5 Likert 量表** |
| 物理规则分类 | ❌ | **✅** |
| 推理方式 | entailment (概率比) | generate (文本输出) |
| 模型继承 | mPLUG-Owl + VideoCon | **V1 → 继续训练** |
| 论文 | ICLR 2025 | ICLR 2026 |

**结论**：V2 完全覆盖 V1 能力且更精细，直接使用 V2。
