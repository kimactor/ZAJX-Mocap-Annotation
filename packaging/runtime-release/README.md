# ZAJX Mocap Annotation 基础运行时（Windows x64 / CUDA 12.8）

本仓库只存放 ZAJX Mocap Annotation MCRec 工作台所需的**基础 Python 运行环境**，不包含任何模型权重。模型权重直接从官方/大厂 ModelScope 仓库下载。

## 文件

- `labelpaw-runtime-py312-torch271-cu128-win64.zip`：可移植 Python 3.12 环境（约 3.59 GiB），解压后直接包含 `python.exe` 与全部依赖。
- `runtime_manifest.json`：版本、大小、SHA256、关键包版本。
- `requirements-lock.txt`：该环境的 `pip freeze` 清单。

## 环境内容

- Python 3.12.16
- torch 2.7.1+cu128 / torchvision 0.22.1+cu128
- transformers 4.57.6 / tokenizers / safetensors / peft 0.22.0
- ultralytics 8.4.193
- numpy 1.26.4 / opencv 4.10.0 / Pillow
- decord / lmdb（LocateAnything3B 远程代码所需）
- sapiens 2.0.0 包源码（内置，不依赖外部可编辑安装路径）

## 使用方式

ZAJX Mocap Annotation 首次使用模型时自动从本仓库下载、校验 SHA256、解压到 `data/runtime-base/py312-torch271-cu128/`，之后所有模型 bundle 复用该只读运行时。每个模型有自己的 `venv`/缓存目录，卸载模型只删除自己的 bundle 目录，不影响基础运行时和其他模型。

注意：为保持已有下载链接可用，托管在 ModelScope 的外部仓库 ID 与原运行时归档文件名保留历史的 `labelpaw` 命名，不属于本地应用标识。

解压后自检：

```powershell
python.exe -c "import torch, transformers, ultralytics, cv2, sapiens; print(torch.__version__, torch.cuda.is_available())"
```
