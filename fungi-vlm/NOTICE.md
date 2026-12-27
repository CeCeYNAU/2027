# 来源与使用范围

- 新工程读取用户工作区已有的真菌标本数据。元数据和源文件摘要见 [sources.json](artifacts/data/sources.json)。照片、三维模型、渲染图和已有向量的再分发授权尚未单独核实。当前离线包按用户本机与指定工作站之间的研究用途准备。
- 基座来自 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 和 [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。模型使用范围以随附模型卡及上游许可为准。[2B 清单](assets/qwen2b.json)和 [8B 清单](assets/qwen8b.json)固定修订号和内容校验值。部分大文件使用 ModelScope 同名仓库作下载源，按固定的原仓库哈希核对。
- B0 使用原数据包中的 [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) 图像向量，未把旧检索候选用作训练监督。
- [Python 3.11.9 x64](https://www.nuget.org/packages/python/3.11.9) 为 Python Software Foundation 发布的 Windows 运行时。离线包保留原始 NuGet 文件和依赖 wheel，包含上游许可信息。PyTorch 与 torchvision 使用 [CUDA 12.6 预编译发行版](https://download.pytorch.org/whl/cu126)，由官方文件摘要核验。各软件依赖的使用条件以其上游许可为准。
- 三维预览是针对本项目网格布局的本地 WebGL 2 查看器。GLB 语法验证复用了原项目安装的 glTF Validator，训练环境和推理不需要 Node.js。
- 预测分数未经过实地可靠性验证。模型只辅助研究，不能作为可食性、毒性或采食判断的依据。
