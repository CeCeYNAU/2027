# 野生菌智能识别辅助系统

**当前分支的 Qwen3-VL 分类实验**　从[工作站一键训练](工作站一键训练.md)开始，或在 VS Code 打开[野生菌分类工作区](野生菌分类.code-workspace)。[新版工程](fungi-vlm/README.md)位于 `fungi-vlm/`。下方说明用于原有工程。

基础代码框架。系统定位为形态描述、相似种对比、科普问答和安全拒答，不判定野生菌的可食性或毒性。

## 安装

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

## 启动 API

```powershell
python -m uvicorn mushroom_ai.api.app:app --host 127.0.0.1 --port 8000
```

使用 `stub` 模式无需模型权重即可完成端到端验证。

## 本地视觉模型试跑

当前默认使用 Stub。安装 CPU 推理依赖并下载小型 SmolVLM 模型：

```powershell
py -3.11 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
py -3.11 -m pip install -e ".[vlm]"
py -3.11 scripts\download_model.py
$env:MUSHROOM_MODEL_MODE = "transformers"
$env:MUSHROOM_DEVICE = "cpu"
py -3.11 -m uvicorn mushroom_ai.api.app:app --host 127.0.0.1 --port 8000
```

用本机数据集中的图片试跑（本项目只读取图片，不改写数据集）：

```powershell
$datasetRoot = "D:\path\to\your\dataset"
$body = @{
  image_path = "$datasetRoot\raw\photos\927-016\DSC_7806.JPG"
  instruction = "描述图片中直接可见的形态特征，并说明缺少哪些关键观察信息。"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/recognize" `
  -ContentType "application/json" -Body $body
```

权重保存在项目 `models/` 目录并由 `.gitignore` 排除。`MUSHROOM_MODEL_PATH`、`MUSHROOM_MODEL_ID`、`MUSHROOM_DEVICE` 和显存/CPU 内存设置可按工作站环境调整。后续将模型 ID/目录改为 Qwen3-VL 即可复用同一推理接口。真实模型加载失败时会明确报错，不会静默回退到 Stub。当前只做推理验证，不执行训练。

若无法直连 Hugging Face，可在 PowerShell 当前会话中设置 `$env:HF_ENDPOINT = "https://hf-mirror.com"` 后下载公开模型；镜像只用于获取模型文件。

## 常用入口

```powershell
pytest
python scripts\prepare_dataset.py --help
python scripts\build_indexes.py --help
python scripts\precompute_retrieval.py --help
python scripts\build_sft.py --help
python scripts\train.py --help
python scripts\evaluate.py --help
```

## 安全边界

- 不输出可食、有毒、安全、无毒或可以吃等判定。
- 检索证据不足时拒绝下结论。
- 固定安全尾缀由后处理强制附加。
- 训练只读取离线预计算检索 JSON。
