# MCRec 校对工作台打包

当前打包目标：`dist/LabelPaw-MCRec.exe`（单文件、无控制台窗口，带 LabelPaw logo 图标），包含本次开发的 MCRec 多视角校对、模型配置、AI 预标注、批量预标注、YOLO 导出与 DTW 动作识别界面。

## 构建

```powershell
C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\mcrec.spec --noconfirm
```

- 入口：`packaging/mcrec_launcher.py` → `labelpaw.mcrec.__main__`
- 配置：`packaging/mcrec.spec`
- 随 exe 打入的数据：`labelpaw/config/skeletons/*.json`、`labelpaw/mcrec/providers/*.py`（外部环境需要按真实路径执行这些 worker 脚本，因此作为数据文件复制，而不是编译进 PYZ）、`assets/logo.png`、`assets/logo-64.png`、`assets/logo.ico`；exe 图标使用 `assets/logo.ico`。
- 不打入 exe：`models/` 权重、torch/transformers/ultralytics/Sapiens2/LocateAnything3B 环境、训练数据。exe 只依赖 PySide6 + numpy（及标准库），实测约 59 MB。

## 运行与模型配置

- 运行：`dist\LabelPaw-MCRec.exe`，或 `dist\LabelPaw-MCRec.exe D:\data\MCRec_xxx` 直接打开会话。
- 主窗口右上角只保留一个「模型配置」按钮（原「模型下载」与「模型设置」已合并）；弹窗页面与下载管理器一致：
  - 共享运行环境卡片 + 每个模型一张卡片（Sapiens2 Pose 1B / LocateAnything3B / YOLO11s 检测 / YOLO11s 姿态）；
  - 每个模型卡片提供「下载并安装 / 重新下载校验」「卸载」，以及「本地权重… / 最近训练（YOLO）/ 清除本地」；
  - 不显示任何 Python 环境、venv 或依赖路径；环境由软件自动管理（优先使用已安装 bundle 的私有 venv，否则共享基础运行时；均未安装时使用本地权重会提示先下载共享运行环境）。
- 本地权重映射：Sapiens2 权重文件 → `sapiens2_checkpoint`，LocateAnything3B 模型目录 → `locateanything_model_dir`，YOLO 检测/姿态 `.pt` → `yolo_detect_weights` / `yolo_pose_weights`。本地权重若在 bundle 目录之外且存在，会在在线模型安装/卸载时保留，可点「清除本地」改用在线模型权重。
- 配置保存在 exe 同级 `runs\mcrec_models.json`；项目 overlay 保存在 exe 同级 `runs\mcrec_projects\`（说明 exe 目录需要可写，不要放在 Program Files 只读目录下）。
- 「最近训练」会扫描 exe 同级 `runs\` 下的 `best.pt` / `last.pt`。
- 模型权重和重型运行环境不随 exe 分发；运行时/模型安装在 exe 同级 `data\` 下。

## 基础运行时与模型下载（首次使用）

- 主窗口「模型配置」打开统一管理器：
  - 共享运行环境：从 ModelScope `Maxjin/labelpaw-runtime-base` 下载 `labelpaw-runtime-py312-torch271-cu128-win64.zip`（约 3.59 GiB），校验 SHA256，解压到 `<exe同级>/data/runtime-base/py312-torch271-cu128/`；共享只读，安装一次，下载任意模型时也会自动安装。
  - `Sapiens2 Pose 1B` / `LocateAnything3B` / `YOLO11s 检测` / `YOLO11s 姿态`：按 `bundles_manifest.json` 从 `facebook/sapiens2-pose-1b`、`nv-community/LocateAnything-3B`、`Ultralytics/YOLO11` 的固定 revision 下载所需文件并逐个校验 SHA256，在 `<exe同级>/data/bundles/<id>/` 创建私有 `venv`（继承基础运行时）、专属缓存目录并运行 worker 加载自检；通过后自动生效并保存到模型配置。
  - 卸载模型只删除对应 bundle 目录并清理其中路径（保留外部本地权重）；基础运行时在仍有模型依赖时禁止卸载。
- 运行时/模型目录位于 exe 同级 `data/` 或项目根目录 `data/`（不纳入 Git）。失败/取消安装会清理 `.staging-*` 临时目录，不影响已有模型和基础运行时。
- 运行时仓库固定 revision：`Maxjin/labelpaw-runtime-base@0b99360570b7cabafa3926a83af13087ba221e60`（`runtime_manifest.json`、`bundles_manifest.json`、`labelpaw-runtime-py312-torch271-cu128-win64.zip`，SHA256 `80905ee2...3ec73`）。模型 bundle 固定官方 revision：`facebook/sapiens2-pose-1b@0f1e776c...`、`nv-community/LocateAnything-3B@db12a1fe...`、`Ultralytics/YOLO11@e29ec1d8...`（yolo11s.pt / yolo11s-pose.pt）。修改清单/更新运行时后需要同步更新 `runtime_manager.py` 的 `RUNTIME_REVISION` 并重新打包 exe。
- 清单/锁文件备份见 `packaging/runtime-release/`（zip 与权重不入库，由 ModelScope 托管）。
- YOLO：可直接安装官方 `Ultralytics/YOLO11` 的 YOLO11s 检测/姿态 bundle（各自独立 venv/缓存）；训练权重仍可在「模型配置」中点「最近训练」或「选择本地权重…」覆盖，覆盖不影响已安装 bundle。YOLO 仓库与权重不由本软件上传。

## 验证记录

- 在 `label` 环境用 PyInstaller 6.22.2 构建成功，生成单文件 `dist/LabelPaw-MCRec.exe`（含 logo 图标、统一「模型配置」窗口、运行时管理器与有数据帧跳转，约 59 MB）。
- 实机启动 exe 并传入 `D:\data\MCRec_261216172510`：新项目自动跳到第一个有数据帧 `17 / cam 0`（全部相机判定），窗口标题 `MCRec 多视角校对 — MCRec_261216172510`；标题栏/窗口 logo 与唯一「模型配置」按钮渲染正常，点击后弹出「模型配置」弹窗（共享运行环境 + 4 个模型卡片 + 本地权重选择/最近训练/清除本地，无 Python 环境字段），PrintWindow 截图与 `ExtractAssociatedIcon` 图标检查通过；最新 exe 为 59,538,237 字节。
- 官方 Ultralytics YOLO11s 权重真实下载校验并推理：`yolo11s.pt` 下载 0.67 s、加载 4.9 s、第 1714 帧 cam 0 推理 4.0 s 返回 person 检测；`yolo11s-pose.pt` 下载 0.53 s、加载 3.0 s、推理 2.94 s 返回 person 及 17 个关键点。
- 真实 ModelScope 下载/安装冒烟（data 目录测试）：
  - 基础运行时从 `Maxjin/labelpaw-runtime-base@f1bdce99` 下载 3.59 GiB、解压并导入 torch 2.7.1+cu128（CUDA 可用），耗时约 156 秒；
  - `sapiens2-pose-1b` bundle 下载 5.66 GiB、校验、建 venv、加载 1B 自检通过约 167.6 秒；1B 推理对真实第 1240 帧 cam 0 的 2 人返回 17 点（单次请求约 62 秒，`max_batch=1` 防止 16 GB 显存溢出）；
  - `locateanything3b` bundle 下载 7.14 GiB、校验、建 venv、自检通过约 152.3 秒；加载后对真实第 1714 帧 cam 0 推理返回 `person` 框 `[487.68, 156.67, 639.36, 408.58]`（首次请求约 7.6 秒）。
- 单元测试 61 项通过（运行时安装/回滚/校验失败清理/卸载隔离、本地权重在 bundle 安装/卸载间保留、窗口自动跳转、统一模型配置弹窗本地权重/隐藏环境、品牌图标可用等）。
- 本 exe 不包含旧版 LabelPaw 单体主窗口与 TrainingPlatform 壳：本机 MonkeyQt 0.2.5 缺少它们依赖的 `MkMessageBox` 等组件，旧版主程序与完整打包仍需匹配版本的 MonkeyQt 环境。
