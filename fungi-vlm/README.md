# 野生菌图文分类 · Qwen3-VL

输入一张实拍照片和统一中文分类指令，输出已知物种候选或“无法确认”。工程支持来源分组、两折评测、未知种拒识、QLoRA 微调、断点恢复与离线部署。**仅用于研究，不据此判断食用安全。**

| 想做的事 | 在哪里开始 |
|---|---|
| 在 VS Code 阅读和运行 | 打开 [野生菌分类.code-workspace](野生菌分类.code-workspace)。按 `Ctrl+Shift+P` 搜索“任务: 运行任务”，再搜索“野生菌”。按 `F5` 可从调试配置选择数据校验、基线或短测。 |
| 查看数据能否用于论文 | [数据集审计](docs/数据集审计.md) · [严格子集类别表](artifacts/audit/strict_classes.csv) · [单图归属复核](artifacts/audit/单图归属复核.html) · [跨组图片复核](artifacts/audit/跨组图片复核.html) |
| 在笔记本验证训练流程 | [笔记本验收](docs/笔记本验收.md) · [2B 配置](configs/laptop_2b.yaml) |
| 在双卡 Windows 工作站部署 | [部署与训练步骤](docs/工作站部署.md) · [8B 配置](configs/workstation_8b.yaml) |
| 查看三维标本 | [实拍与渲染对照](artifacts/audit/实拍与三维对照.html) · [三维标本库](artifacts/三维标本.html)。在 Edge 或 Chrome 打开网页，点“打开标本库”，选择 `artifacts/models3d`。也可运行 VS Code 任务 04。 |
| 核对来源 | [数据及软件来源](NOTICE.md) · [依赖锁](requirements-win-cu126.lock) |

## 快速运行

原项目的 `0.0/`、`1.0/`、`数据集/` 保持独立。下列命令在新工程根目录的 PowerShell 中执行。已有 `.venv` 时跳过安装。工作站若收到完整离线包，请先按[部署说明](docs/工作站部署.md)解压，安装脚本不自动启动正式训练。

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\setup.ps1
.\.venv\Scripts\python.exe -m fungi --help
.\.venv\Scripts\python.exe -m fungi verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m fungi baseline --profile strict
```

笔记本用 2B 和独立的 4 类调试样本。调试输出带有“仅供调试”标记。正式工作站离线包携带 8B，两个基座之间不共享适配器或分类层。

```powershell
.\.venv\Scripts\python.exe -m fungi doctor --config configs/laptop_2b.yaml
.\.venv\Scripts\python.exe -m fungi smoke --config configs/laptop_2b.yaml --steps 5 --verify-resume
```

工作站执行以下三步，完成 8B 的单卡和双卡短测。正式训练命令单独列在部署说明中。

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\workstation.ps1 -Action Check
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\workstation.ps1 -Action Single
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\workstation.ps1 -Action Dual
```

## 源代码导航

```text
fungi/
  __main__.py        命令行入口
  io.py              根目录、相对路径、原子写入与摘要
  data/              图片检查、来源分组、清单、采样、近重复复核
  models/            Qwen3-VL、视觉投影、LoRA、单图推理、模型校验
  training/          多进程启动、梯度更新、保存和恢复
  evaluation/        两折指标、拒识阈值、BioCLIP 与四角诊断
  ops/               环境预检、工作站、三维预览、ZIP64 与移植演练
configs/             笔记本和工作站的独立超参数
assets/              两个基座的锁定版本与官方文件摘要
scripts/             Windows / Linux 入口和可选集成验证
tests/               自动化测试
ui/                  本地三维查看器和图片比对页
docs/                验收、审计与部署说明
artifacts/data/      离线训练数据、向量、类别表和 SHA-256 索引
artifacts/audit/     标签、来源组、复核表和统计
runs/                每次运行的预测、指标、日志与检查点
```

在 VS Code 中用 `Ctrl+P` 输入 `engine.py` 找训练循环，输入 `qwen.py` 找模型，输入 `grouping.py` 找数据划分。工作区排除了虚拟环境、大型媒体和下载缓存的搜索与文件监听。代码仍可按模块查看，未修改全局 VS Code 设置。

## 从本机原始数据重建

只在有原始数据的笔记本执行。`prepare` 不向旧数据目录写文件。重新做完整图像解码可加 `--fresh`。必要时分别用 `--out` 和 `--audit` 指向新目录，对比版本后再替换使用的快照。

```powershell
.\.venv\Scripts\python.exe -m fungi prepare --data-root "..\数据集" --fresh
.\.venv\Scripts\python.exe -m fungi.evaluation.background
.\.venv\Scripts\python.exe -m fungi.ops.meshes --data-root "..\数据集"
.\.venv\Scripts\python.exe -m fungi.ops.preview --open
```

双击 `artifacts/三维标本.html` 默认展示 156 号标本。若浏览器在选择文件夹时提示“上传”，此页仅在本机按需读取并校验文件，不会发送模型。完整库有 679 份 GLB，另占约 2.46 GiB。工作站包内置一件样例；如需查看整库，另行复制 `artifacts/models3d` 并选中该目录即可，训练无需完整库。

若保留原工程的 `gltf-validator`，可以用 `node scripts/audit-glb.cjs "../数据集" artifacts/audit/repaired artifacts/models3d` 校验修正副本。VS Code 任务仅在本机回环地址提供浏览，按 `Ctrl+C` 关闭查看器。模型查看器专为本批标本布局实现，通用 GLB 请使用专业三维软件。

单图复核默认使用 [photo_holds.json](assets/photo_holds.json)。本版暂时隔离 221 号的 `DSC_7434`，保留其余实拍及原始标签。每条记录校验编号和文件哈希。只在独立输出目录对照隔离前的版本时，可向 `--review` 指定含 `{"photo_holds":[]}` 的 JSON 文件。复核时请保留鉴定依据和原始版本。更改数据后重新计算基线、生成训练记录，不能从旧的正式训练断点续跑。

人工复核文件还可以包含 `links` 同源标本号对、`exclude` 需排除的标本号、`confirmed` 以标本号为键的实际核验记录。省略 `photo_holds` 时沿用默认隔离清单。

```json
{"links": [], "exclude": [], "confirmed": {}}
```

```powershell
.\.venv\Scripts\python.exe -m fungi prepare --data-root "..\数据集" --review review.json --out artifacts/data-v2 --audit artifacts/audit-v2
```

严格子集排除有未解决名称冲突的来源组。若人工核准原标签，需在 `confirmed` 写明核准依据。该入口不会替换学名。新标签或重新分组会改变清单摘要，应开新实验目录。`FUNGI_DATA`、`FUNGI_RUNS`、`FUNGI_MODEL_2B`、`FUNGI_MODEL_8B` 可按需改用外部目录。配置中的相对路径从项目根解析，命令行传入的图片与运行目录以调用位置为准。

## 模型和评测协议

Qwen3-VL 的视觉编码器读取图像，语言主干把图像特征和固定指令融合，取最后一个有效位置的隐藏向量，经无仿射 LayerNorm 和线性分类层计算全部已知类的得分。类别和中文原名来自所选版本的清单。监督目标是交叉熵。低于折内验证阈值时隐藏候选并返回“无法确认”。分数未经概率校准。

- **B0** 用 BioCLIP 2 视觉向量做最近邻与类别原型检索。
- **B1** 冻结 Qwen 主干与视觉模块，仅训练分类层。
- **M1** 在 B1 上增加语言层 Q/K/V/O 四个投影的 LoRA，默认使用 4-bit NF4 与双重量化。
- **M2** 在 M1 的固定总更新量中分配至多 25% 给同一训练来源的渲染图。

三维网格本身不会输入图文模型。所有方法的留出评测只看实拍。先按同一来源平均类别分数再计算组级 Macro-F1，同时输出单图和组级 Top-1、Top-3、混淆矩阵、拒识指标。固定指令无法单独证明观察文字的增益。论文实验应保留弱于基线的结果。

离线权重丢失时，可在有网络的准备机执行 `python -m fungi.models.download --size 8`。下载模块支持中断续传和固定版本校验。正常训练及预测只读取本地权重，不需要登录模型服务。
