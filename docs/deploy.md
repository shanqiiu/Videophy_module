# VideoPhy-2 AutoEval — 服务器部署文档

> 适用环境：Linux (Ubuntu 20.04/22.04) + NVIDIA GPU + CUDA 12.1

---

## 1. 硬件要求

| 项目 | 最低配置 | 推荐配置 |
|---|---|---|
| GPU | NVIDIA RTX 3090 (24GB) | NVIDIA A100 (40/80GB) |
| 显存 | ≥16GB | ≥24GB |
| CPU | 8 核 | 16 核+ |
| 内存 | 32GB | 64GB+ |
| 磁盘 | 50GB（模型 14GB + 系统） | 100GB+（含视频存储） |

---

## 2. 软件环境

| 组件 | 版本 | 说明 |
|---|---|---|
| OS | Ubuntu 20.04/22.04 | — |
| Python | **3.10**（严格） | transformers 4.28.1 不兼容 3.11+ |
| CUDA | 12.1 | 需与 PyTorch 版本匹配 |
| PyTorch | 2.1.x (CUDA 12.1) | — |
| transformers | 4.28.1 | 论文原始版本 |
| peft | 0.4.0 | LoRA 微调框架 |
| decord | 0.6+ | 视频解码 |
| git-lfs | 3.x | 下载大模型文件 |

---

## 3. 部署步骤

### 3.1 基础环境

```bash
# 1. 安装 CUDA 12.1（如未安装）
# 参考: https://developer.nvidia.com/cuda-12-1-0-download-archive

# 2. 安装 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/bin/activate

# 3. 安装 git-lfs
sudo apt-get update
sudo apt-get install -y git-lfs
git lfs install
```

### 3.2 Python 环境

```bash
# 创建 conda 环境（必须是 Python 3.10）
conda create -n videophy python=3.10 -y
conda activate videophy

# 安装 PyTorch (CUDA 12.1)
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# 安装核心依赖
pip install transformers==4.28.1 peft==0.4.0 accelerate==0.20.3
pip install einops sentencepiece opencv-python decord==0.6.0
pip install pandas tqdm numpy scipy
pip install icecream ruamel.yaml sconf

# 安装 API 服务依赖
pip install fastapi uvicorn python-multipart aiofiles

# 验证 GPU 可用
python -c "import torch; assert torch.cuda.is_available(); print(f'GPU OK: {torch.cuda.get_device_name(0)}')"
```

### 3.3 拉取项目代码

```bash
# 项目代码
git clone <your-repo-url> /opt/videophy
cd /opt/videophy

# 下载模型 (~14GB，需稳定网络)
cd /opt/videophy
git clone https://huggingface.co/videophysics/videophy_2_auto

# 验证模型文件完整性
ls videophy_2_auto/
# 应包含: config.json, pytorch_model.bin, preprocessor_config.json,
#         tokenizer.model, tokenizer_config.json, generation_config.json
```

> **网络受限时的替代方案**：使用 HuggingFace 镜像或 ModelScope
> ```bash
> # HuggingFace 镜像
> export HF_ENDPOINT=https://hf-mirror.com
> git clone https://hf-mirror.com/videophysics/videophy_2_auto
>
> # 或使用 huggingface_hub 下载
> pip install huggingface_hub
> python -c "from huggingface_hub import snapshot_download; snapshot_download('videophysics/videophy_2_auto', local_dir='./videophy_2_auto')"
> ```

### 3.4 验证推理

```bash
cd /opt/videophy/VIDEOPHY2

# 测试 SA 评估
python eval_runner.py \
  --input examples/sa_pc.csv \
  --checkpoint ../videophy_2_auto \
  --task sa \
  --output /tmp/test_sa.csv

# 测试 PC 评估
python eval_runner.py \
  --input examples/sa_pc.csv \
  --checkpoint ../videophy_2_auto \
  --task pc \
  --output /tmp/test_pc.csv

# 测试全量评估
python eval_runner.py \
  --input examples/sa_pc.csv \
  --checkpoint ../videophy_2_auto \
  --output /tmp/test_result \
  --all
```

---

## 4. 服务化部署

### 4.1 FastAPI 服务启动

```bash
# 启动服务（单 GPU）
cd /opt/videophy/VIDEOPHY2
uvicorn api_server:app --host 0.0.0.0 --port 8080 --workers 1

# 后台运行
nohup uvicorn api_server:app --host 0.0.0.0 --port 8080 --workers 1 > /var/log/videophy.log 2>&1 &

# 使用 systemd（推荐生产环境）
# 见 4.3 节
```

> **注意**：`--workers` 必须设为 1，因为模型加载到 GPU 显存，多 worker 会导致 OOM。

### 4.2 API 调用示例

```bash
# SA 评估
curl -X POST http://localhost:8080/api/v1/evaluate/sa \
  -H "Content-Type: application/json" \
  -d '{
    "videos": [{
      "video_path": "/data/videos/test.mp4",
      "caption": "A cat jumps onto a table"
    }]
  }'

# 全维度评估
curl -X POST http://localhost:8080/api/v1/evaluate/all \
  -H "Content-Type: application/json" \
  -d '{
    "videos": [
      {"video_path": "/data/videos/v1.mp4", "caption": "Water boils in a kettle"},
      {"video_path": "/data/videos/v2.mp4", "caption": "A ball bounces on concrete"}
    ]
  }'

# 健康检查
curl http://localhost:8080/api/v1/health
```

### 4.3 systemd 服务配置

```ini
# /etc/systemd/system/videophy.service
[Unit]
Description=VideoPhy-2 AutoEval Service
After=network.target

[Service]
Type=simple
User=videophy
WorkingDirectory=/opt/videophy/VIDEOPHY2
Environment="CUDA_VISIBLE_DEVICES=0"
ExecStart=/home/videophy/miniconda3/envs/videophy/bin/uvicorn api_server:app --host 0.0.0.0 --port 8080
Restart=on-failure
RestartSec=10
StandardOutput=append:/var/log/videophy/stdout.log
StandardError=append:/var/log/videophy/stderr.log

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable videophy
sudo systemctl start videophy
sudo systemctl status videophy
```

---

## 5. 多 GPU 扩展（可选）

当单 GPU 吞吐不足时：

```bash
# GPU 1 启动 SA 服务
CUDA_VISIBLE_DEVICES=1 uvicorn api_server:app --host 0.0.0.0 --port 8081 &

# GPU 2 启动 PC 服务
CUDA_VISIBLE_DEVICES=2 uvicorn api_server:app --host 0.0.0.0 --port 8082 &

# Nginx 反向代理，按 task 路由
```

---

## 6. 运维要点

### 6.1 监控指标

```bash
# GPU 显存
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# 服务健康
curl -s http://localhost:8080/api/v1/health

# 推理耗时（在 api_server 中添加日志）
```

### 6.2 常见问题

| 问题 | 原因 | 解决 |
|---|---|---|
| CUDA out of memory | 显存不足 | 减少 `num_frames`（默认 32→16），或换更大显存 GPU |
| decord 安装失败 | 缺少 ffmpeg 依赖 | `sudo apt install libavcodec-dev libavformat-dev` |
| transformers 导入报错 | Python 版本不匹配 | 必须 Python 3.10 |
| 模型下载失败 | 网络问题 | 使用 HF 镜像或手动下载后 scp |
| 推理结果全是 0 | 模型加载失败 | 检查 checkout 路径、文件完整性 |

### 6.3 视频预处理建议

```bash
# 服务端建议预处理视频（减少网络传输和存储开销）
# 1. 统一转 mp4 + 控制长度
ffmpeg -i input.mov -t 30 -vf "scale=320:240" -c:v libx264 output.mp4

# 2. 控制文件大小（≤10MB）
ffmpeg -i input.mp4 -crf 28 -preset fast output_small.mp4
```

---

## 7. 目录结构总览（部署后）

```
/opt/videophy/
├── videophy_2_auto/          # 模型文件 (~14GB)
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.model
│   └── ...
├── VIDEOPHY2/
│   ├── eval_runner.py        # 评估引擎
│   ├── api_server.py         # FastAPI 服务 ✅
│   ├── inference.py          # 原始推理脚本
│   ├── template.py           # Prompt 模板
│   └── examples/             # 示例视频
└── docs/
    ├── architecture.md       # 架构文档
    └── deploy.md             # 部署文档（本文档）
```

---

## 8. 快速部署检查清单

- [ ] GPU 可用 (`nvidia-smi`)
- [ ] CUDA 12.1 已安装
- [ ] conda 环境 `videophy` (Python 3.10) 已创建
- [ ] PyTorch + CUDA 已验证 (`torch.cuda.is_available()`)
- [ ] 模型已下载 (`ls videophy_2_auto/pytorch_model.bin`)
- [ ] 示例推理通过 (`python eval_runner.py --input examples/sa_pc.csv ...`)
- [ ] systemd 服务已配置并启动
- [ ] 健康检查通过 (`curl /api/v1/health`)
