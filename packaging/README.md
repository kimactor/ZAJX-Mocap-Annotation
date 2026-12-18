# MCRec 校对工作台打包

当前打包目标：`dist/LabelPaw-MCRec.exe`（单文件、无控制台窗口），包含本次开发的 MCRec 多视角校对、模型设置、AI 预标注、批量预标注、YOLO 导出与 DTW 动作识别界面。

## 构建

```powershell
C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\mcrec.spec --noconfirm
```

- 入口：`packaging/mcrec_launcher.py` → `labelpaw.mcrec.__main__`
- 配置：`packaging/mcrec.spec`
- 随 exe 打入的数据：`labelpaw/config/skeletons/*.json`、`labelpaw/mcrec/providers/*.py`（外部环境需要按真实路径执行这些 worker 脚本，因此作为数据文件复制，而不是编译进 PYZ）。
- 不打入 exe：`models/` 权重、torch/transformers/ultralytics/Sapiens2/LocateAnything3B 环境、训练数据。exe 只依赖 PySide6 + numpy（及标准库），实测约 59 MB。

## 运行与模型配置

- 运行：`dist\LabelPaw-MCRec.exe`，或 `dist\LabelPaw-MCRec.exe D:\data\MCRec_xxx` 直接打开会话。
- 首次使用点击界面「模型设置」配置：
  - `models\sapiens2-pose-0.8b\sapiens2_0.8b_pose.safetensors` 与对应 Python 环境（当前为 `sapiens2` conda 环境，已装 torch、transformers、lmdb、decord、peft）；
  - `models\LocateAnything3B` 与对应 Python 环境；
  - 可选 YOLO 检测/姿态权重与含 ultralytics 的 Python 环境、置信度阈值。
- 配置保存在 exe 同级 `runs\mcrec_models.json`；项目 overlay 保存在 exe 同级 `runs\mcrec_projects\`（说明 exe 目录需要可写，不要放在 Program Files 只读目录下）。
- 「最近训练」会扫描 exe 同级 `runs\` 下的 `best.pt` / `last.pt`。
- 模型权重和重型运行环境不随 exe 分发；可整体拷贝 `models/` 目录到 exe 同级作为默认模型目录。

## 基础运行时与模型下载（首次使用）

- 主窗口「模型下载」打开管理器：
  - 基础运行时：从 ModelScope `Maxjin/labelpaw-runtime-base` 下载 `labelpaw-runtime-py312-torch271-cu128-win64.zip`（约 3.59 GiB），校验 SHA256，解压到 `<exe同级>/data/runtime-base/py312-torch271-cu128/`；共享只读，安装一次。
  - `Sapiens2 Pose 1B` / `LocateAnything3B` / `YOLO11s 检测` / `YOLO11s 姿态`：按 `bundles_manifest.json` 从 `facebook/sapiens2-pose-1b`、`nv-community/LocateAnything-3B`、`Ultralytics/YOLO11` 的固定 revision 下载所需文件并逐个校验 SHA256，在 `<exe同级>/data/bundles/<id>/` 创建私有 `venv`（继承基础运行时）、专属缓存目录并运行 worker 加载自检；通过后自动填入「模型设置」。
  - 卸载模型只删除对应 bundle 目录并清理相关路径；基础运行时在仍有模型依赖时禁止卸载。
- 运行时/模型目录位于 exe 同级 `data/` 或项目根目录 `data/`（不纳入 Git）。失败/取消安装会清理 `.staging-*` 临时目录，不影响已有模型和基础运行时。
- 运行时仓库固定 revision：`Maxjin/labelpaw-runtime-base@0b99360570b7cabafa3926a83af13087ba221e60`（`runtime_manifest.json`、`bundles_manifest.json`、`labelpaw-runtime-py312-torch271-cu128-win64.zip`，SHA256 `80905ee2...3ec73`）。模型 bundle 固定官方 revision：`facebook/sapiens2-pose-1b@0f1e776c...`、`nv-community/LocateAnything-3B@db12a1fe...`、`Ultralytics/YOLO11@e29ec1d8...`（yolo11s.pt / yolo11s-pose.pt）。修改清单/更新运行时后需要同步更新 `runtime_manager.py` 的 `RUNTIME_REVISION` 并重新打包 exe。
- 清单/锁文件备份见 `packaging/runtime-release/`（zip 与权重不入库，由 ModelScope 托管）。
- YOLO：可直接安装官方 `Ultralytics/YOLO11` 的 YOLO11s 检测/姿态 bundle（各自独立 venv/缓存）；训练权重仍可在「模型设置」用最近训练/浏览覆盖，覆盖不影响已安装 bundle。YOLO 仓库与权重不由本软件上传。

## 验证记录

- 在 `label` 环境用 PyInstaller 6.22.2 构建成功，生成单文件 `dist/LabelPaw-MCRec.exe`（含运行时管理器/有数据帧跳转的版本，约 59 MB）。
- 实机启动 exe 并传入 `D:\data\MCRec_261216172510`：新项目自动跳到第一个有数据帧 `17 / cam 0`（全部相机判定），窗口标题 `MCRec 多视角校对 — MCRec_261216172510`，界面与有数据帧跳转行正常渲染（PrintWindow 截图检查）；最新 exe 为 59,371,662 字节（含 YOLO11s 官方 bundle 下载项）。
- 官方 Ultralytics YOLO11s 权重真实下载校验并推理：`yolo11s.pt` 下载 0.67 s、加载 4.9 s、第 1714 帧 cam 0 推理 4.0 s 返回 person 检测；`yolo11s-pose.pt` 下载 0.53 s、加载 3.0 s、推理 2.94 s 返回 person 及 17 个关键点。
- 真实 ModelScope 下载/安装冒烟（data 目录测试）：
  - 基础运行时从 `Maxjin/labelpaw-runtime-base@f1bdce99` 下载 3.59 GiB、解压并导入 torch 2.7.1+cu128（CUDA 可用），耗时约 156 秒；
  - `sapiens2-pose-1b` bundle 下载 5.66 GiB、校验、建 venv、加载 1B 自检通过约 167.6 秒；1B 推理对真实第 1240 帧 cam 0 的 2 人返回 17 点（单次请求约 62 秒，`max_batch=1` 防止 16 GB 显存溢出）；
  - `locateanything3b` bundle 下载 7.14 GiB、校验、建 venv、自检通过约 152.3 秒；加载后对真实第 1714 帧 cam 0 推理返回 `person` 框 `[487.68, 156.67, 639.36, 408.58]`（首次请求约 7.6 秒）。
- 单元测试 58 项通过（运行时安装/回滚/校验失败清理/卸载隔离、有数据帧判定与窗口自动跳转等）。
- 本 exe 不包含旧版 LabelPaw 单体主窗口与 TrainingPlatform 壳：本机 MonkeyQt 0.2.5 缺少它们依赖的 `MkMessageBox` 等组件，旧版主程序与完整打包仍需匹配版本的 MonkeyQt 环境。
