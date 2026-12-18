# MCRec 校对工作台打包

当前打包目标：`dist/ZAJX-Mocap-Annotation.exe`（单文件、无控制台窗口，带像素龙 LOGO（`assets/logo.ico`）图标，产品名 ZAJX Mocap Annotation 动捕标注平台），包含本次开发的 MCRec 多视角校对、模型配置（Sapiens2 / LocateAnything3B / YOLO11s / RTMO / RTMPose / RTMW）、后台下载任务、来源着色与复选显隐、LocateAnything 粗标建议对话框、姿态/物体分组界面、显存保护、AI 预标注、批量预标注、YOLO 导出与 DTW 动作识别界面。

## 构建

```powershell
C:\Users\max\miniconda3\envs\label\python.exe packaging\build_rtm_addon.py   # 若 packaging\vendor\rtm-py312-win64.zip 缺失
C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\zajx_mocap_annotation.spec --noconfirm
```

- 入口：`packaging/zajx_mocap_annotation_launcher.py` → `zajx_mocap_annotation.mcrec.__main__`
- 配置：`packaging/zajx_mocap_annotation.spec`
- 随 exe 打入的数据：`zajx_mocap_annotation/config/skeletons/*.json`、`zajx_mocap_annotation/mcrec/providers/*.py`（含 `rtm_pose_worker.py`；外部环境需要按真实路径执行这些 worker 脚本，因此作为数据文件复制，而不是编译进 PYZ）、`assets/logo.png`、`assets/logo-64.png`、`assets/logo.ico`、`packaging/vendor/rtm-py312-win64.zip`（ONNX Runtime GPU/CPU 1.22.0 + rtmlib 0.0.16 + 依赖，约 215 MB，供 RTMO/RTMPose/RTMW 安装时解压到共享运行环境；该 zip 已 gitignore，不入库，由 `packaging/build_rtm_addon.py` 从官方 wheel 生成）；exe 图标使用 `assets/logo.ico`。
- 不打入 exe：`models/` 权重、torch/transformers/ultralytics/Sapiens2/LocateAnything3B 环境、RTMO/RTMPose/RTMW ONNX 权重、训练数据。exe 约 274 MB（其中约 202 MB 为内置 RTM 运行组件）。

## 运行与模型配置

- 运行：`dist\ZAJX-Mocap-Annotation.exe`，或 `dist\ZAJX-Mocap-Annotation.exe D:\data\MCRec_xxx` 直接打开会话。
- 主窗口右上角只保留一个「模型配置」按钮（原「模型下载」与「模型设置」已合并）；弹窗页面（可滚动）与下载管理器一致：
  - 共享运行环境卡片 + 模型卡片（Sapiens2 Pose 1B / LocateAnything3B / YOLO11s 检测 / YOLO11s 姿态）+ 姿态系列卡片（RTMO / RTMPose / RTMW，CUDA 优先/CPU 回退）；
  - 每个模型卡片提供「下载并安装 / 重新下载校验」「卸载」，以及「本地权重… / 最近训练（YOLO）/ 清除本地」；RTMO / RTMPose / RTMW 卡片通过“版本”下拉选择真实官方变体（RTMO s/m/l；RTMPose t/s/m/l-256/l-384/x；RTMW m/l-256/l-384/x），同系列安装新变体替换旧变体；
  - 不显示任何 Python 环境、venv 或依赖路径；环境由软件自动管理（优先使用已安装 bundle 的私有 venv，否则共享基础运行时；均未安装时使用本地权重会提示先下载共享运行环境）。
- 下载/安装/卸载运行在后台任务控制器（主窗口持有）：关闭「模型配置」弹窗不会中断任务，主界面「模型配置」按钮显示进度，重新打开弹窗可继续查看或点击「取消后台任务」；退出软件时若后台任务仍在运行会询问并取消清理。
- 显存保护：
  - 单帧 AI 推理完成后默认自动卸载模型释放显存（轨迹栏「单帧后释放显存」默认勾选，可取消并持久化）；「停止模型」按钮可随时停止外部模型进程并释放显存而不关闭软件；
  - 批量预标注结束/失败/取消都会停止模型进程并释放显存；
  - 单帧启动 Sapiens2 / LocateAnything / YOLO / RTMO / RTMPose / RTMW 前用 `nvidia-smi` 检查空闲显存，低于安全余量（Sapiens2 6.5 GB / LocateAnything 7.2 GB / YOLO 0.9 GB / RTMO、RTMPose 2 GB / RTMW 2.5 GB）时提示并拒绝启动；批量启动前按所选模型最高需求预检；CUDA OOM 错误附带处理提示；
  - RTMO / RTMPose / RTMW 优先 CUDAExecutionProvider（使用共享运行时 torch 自带的 CUDA/cuDNN DLL），无 GPU 或 CUDA 不可用时自动回退 CPU；同一时间只驻留一个模型进程，单帧/批量结束即卸载。
- 来源着色与可见性：
  - 原始 MCIS（骨架蓝 / 物体琥珀）、Sapiens2（粉）、RTMO（玫红）、RTMPose（青）、RTMW（蓝绿）、LocateAnything3B（紫）、YOLO 检测（黄）、YOLO 姿态（绿）、人工新增（橙）在画布、列表、标签与按钮/菜单色块中统一区分；AI 结果标签带来源前缀；
  - 轨迹栏「方案可见」打开内嵌 `QCheckBox` 面板（每项带颜色方块，含「全部显示/全部隐藏」），可逐来源显示/隐藏并持久化；隐藏某个 AI 方案时，被它重标过的原始骨架会回退显示原始 MCIS 蓝色骨架；「原始对比」默认开启，用加粗原始蓝色虚线显示修改前关键点；Sapiens2/RTM/RTMO 重标成功后自动确保原始 MCIS（蓝）与当前方案同时可见；
  - 主界面 AI 区按「姿态重标」（Sapiens2 重标本帧 / RTM 姿态 ▾ / YOLO 姿态本帧）与「物体粗标」（LocateAnything 粗标… / YOLO 检测本帧 / 查询）两个分组框区分，姿态与物体结果可叠加同时显示；
  - 点击「LocateAnything 粗标…」或查询框回车打开 `LocateAnythingDialog`：可编辑查询、常用组合预设（人物+随身物品、人物+场景物体、仅人物）、22 个建议类别复选框（勾选与查询框双向同步）；批量预标注对话框查询行也提供「建议类别…」。
- 本地权重映射：Sapiens2 权重文件 → `sapiens2_checkpoint`，LocateAnything3B 模型目录 → `locateanything_model_dir`，YOLO 检测/姿态 `.pt` → `yolo_detect_weights` / `yolo_pose_weights`，RTMO/RTMPose/RTMW `.onnx` → `rtmo_model_path` / `rtmpose_model_path` / `rtmw_model_path`（隐藏 `rtm_python` 自动解析）。本地权重若在 bundle 目录之外且存在，会在在线模型安装/卸载时保留，可点「清除本地」改用在线模型权重。
- 配置保存在 exe 同级 `runs\mcrec_models.json`；项目 overlay 保存在 exe 同级 `runs\mcrec_projects\`（说明 exe 目录需要可写，不要放在 Program Files 只读目录下）。
- 「最近训练」会扫描 exe 同级 `runs\` 下的 `best.pt` / `last.pt`。
- 模型权重和重型运行环境不随 exe 分发；运行时/模型安装在 exe 同级 `data\` 下。

## 基础运行时与模型下载（首次使用）

- 主窗口「模型配置」打开统一管理器：
  - 共享运行环境：从 ModelScope `Maxjin/labelpaw-runtime-base` 下载 `labelpaw-runtime-py312-torch271-cu128-win64.zip`（约 3.59 GiB），校验 SHA256，解压到 `<exe同级>/data/runtime-base/py312-torch271-cu128/`；共享只读，安装一次，下载任意模型时也会自动安装。
  - `Sapiens2 Pose 1B` / `LocateAnything3B` / `YOLO11s 检测` / `YOLO11s 姿态`：按 `bundles_manifest.json` 从 `facebook/sapiens2-pose-1b`、`nv-community/LocateAnything-3B`、`Ultralytics/YOLO11` 的固定 revision 下载所需文件并逐个校验 SHA256，在 `<exe同级>/data/bundles/<id>/` 创建私有 `venv`（继承基础运行时）、专属缓存目录并运行 worker 加载自检；通过后自动生效并保存到模型配置。
  - `RTMO-s/m/l`、`RTMPose-t/s/m/l-256/l-384/x`、`RTMW-m/l-256/l-384/x`：内置在 `zajx_mocap_annotation/mcrec/rtm_catalog.py`（与远程清单合并，无需重新上传模型仓库），权重从 OpenMMLab 官方直链下载（校验大小 + SHA256，解包 `end2end.onnx` 到 `model/<bundle>.onnx`），同样在独立 bundle 中建 venv 并用 `rtm_pose_worker.py` 自检（自检固定 CPU 避免占显存）；首次安装任意 RTM 模型时会把 exe 内置的 `rtm-py312-win64.zip`（约 215 MB）解压到共享运行环境 `Lib/site-packages`（marker `.zajx_mocap_annotation_addon_rtm.json` 含 sha256，旧版 addon 自动重装），全程无需额外上传或手工装环境。
  - 卸载模型只删除对应 bundle 目录并清理其中路径（保留外部本地权重）；基础运行时在仍有模型依赖时禁止卸载。
- 运行时/模型目录位于 exe 同级 `data/` 或项目根目录 `data/`（不纳入 Git）。失败/取消安装会清理 `.staging-*` 临时目录，不影响已有模型和基础运行时。
- 运行时仓库固定 revision：`Maxjin/labelpaw-runtime-base@0b99360570b7cabafa3926a83af13087ba221e60`（`runtime_manifest.json`、`bundles_manifest.json`、`labelpaw-runtime-py312-torch271-cu128-win64.zip`，SHA256 `80905ee2...3ec73`）。外部 ModelScope 仓库 ID 与归档名保留历史命名以兼容既有下载链接，不属于本地应用标识。模型 bundle 固定官方来源：`facebook/sapiens2-pose-1b@0f1e776c...`、`nv-community/LocateAnything-3B@db12a1fe...`、`Ultralytics/YOLO11@e29ec1d8...`（yolo11s.pt / yolo11s-pose.pt）、OpenMMLab 官方直链 RTMO/RTMPose/RTMW（SHA256 固定在 `rtm_catalog.py`）。修改清单/更新运行时后需要同步更新 `runtime_manager.py` 的 `RUNTIME_REVISION` 并重新打包 exe。
- 清单/锁文件备份见 `packaging/runtime-release/`（`runtime_manifest.json` 与 `bundles_manifest.json` 已包含 RTM 条目；运行组件 zip 由 `packaging/build_rtm_addon.py` 生成到 `packaging/vendor/rtm-py312-win64.zip`（gitignore 不入库）并随 exe 打包，未上传 ModelScope；基础运行时 zip 与模型权重不入库）。
- YOLO：可直接安装官方 `Ultralytics/YOLO11` 的 YOLO11s 检测/姿态 bundle（各自独立 venv/缓存）；训练权重仍可在「模型配置」中点「最近训练」或「选择本地权重…」覆盖，覆盖不影响已安装 bundle。YOLO 仓库与权重不由本软件上传。

## 验证记录

- 在 `label` 环境用 PyInstaller 6.22.2 构建成功，生成单文件 `dist/ZAJX-Mocap-Annotation.exe`（含 logo 图标、统一「模型配置」窗口、后台任务控制器、RTM GPU/CPU 组件、来源着色/复选显隐、Locate 粗标对话框、姿态/物体分组界面、显存保护与有数据帧跳转，274,500,922 字节，约 274 MB）。
- 实机启动 exe 并传入 `D:\data\MCRec_261216172510`：验证分组 AI 工具条（姿态重标：Sapiens2/RTM/YOLO 姿态；物体粗标：LocateAnything 粗标…/YOLO 检测/查询）、来源着色与色块、`方案可见` 复选面板、`停止模型`、`单帧后释放显存`、点击打开可滚动「模型配置」弹窗（共享运行环境 + Sapiens2/Locate/YOLO11s/RTMO/RTMPose/RTMW 卡片，无 Python 环境字段）与点击「LocateAnything 粗标…」弹出的建议类别对话框（22 个可勾选类别 + 常用组合预设），均经 PrintWindow 截图检查；未改动用户 exe 同级 `data/`，`dist/runs` 项目文件在冒烟后恢复。
- 真实 RTM 姿态安装与推理验证（独立 `build/rtm-gpu-test-data` 目录，复制共享运行环境，不触碰用户 `dist/data`）：`onnxruntime-gpu 1.22.0 + rtmlib 0.0.16` 组件 zip 215,200,995 字节，解压到共享运行环境后 `rtmo-s` 下载 36 MB + 校验 + 解压 + 建 venv + CPU 自检安装约 8.4 s；`onnxruntime-gpu` provider 列表包含 `CUDAExecutionProvider / TensorrtExecutionProvider / CPUExecutionProvider`，torch/lib 的 CUDA/cuDNN DLL 可被加载；通过 bundle venv 实测 CPU 推理（0.54s，检出 1 人）与 `CUDA_VISIBLE_DEVICES=-1` 模拟无 GPU 时 `--device cuda:0` 自动回退 CPU（ready 2.52s，检出 1 人）。真实帧 1714 cam 0：此前 `rtmo-s` 0.57s 返回 person 框 `[507.55, 172.25, 637.36, 396.52]`、`rtmpose-m` 0.14s 返回 17 关键点。注：测试期间本机训练进程占用约 14 GB 显存，为避免干扰未实际执行 CUDA EP 推理；显存保护预检会拒绝启动（空闲约 1.9 GB < 2.0 GB 阈值），建议训练结束后补一次 GPU 推理验证。
- 官方 Ultralytics YOLO11s 权重真实下载校验并推理：`yolo11s.pt` 下载 0.67 s、加载 4.9 s、第 1714 帧 cam 0 推理 4.0 s 返回 person 检测；`yolo11s-pose.pt` 下载 0.53 s、加载 3.0 s、推理 2.94 s 返回 person 及 17 个关键点。
- 真实 ModelScope 下载/安装冒烟（data 目录测试）：
  - 基础运行时从 `Maxjin/labelpaw-runtime-base@f1bdce99` 下载 3.59 GiB、解压并导入 torch 2.7.1+cu128（CUDA 可用），耗时约 156 秒；
  - `sapiens2-pose-1b` bundle 下载 5.66 GiB、校验、建 venv、加载 1B 自检通过约 167.6 秒；1B 推理对真实第 1240 帧 cam 0 的 2 人返回 17 点（单次请求约 62 秒，`max_batch=1` 防止 16 GB 显存溢出）；
  - `locateanything3b` bundle 下载 7.14 GiB、校验、建 venv、自检通过约 152.3 秒；加载后对真实第 1714 帧 cam 0 推理返回 `person` 框 `[487.68, 156.67, 639.36, 408.58]`（首次请求约 7.6 秒）。
- 单元测试 69 项通过（运行时安装/回滚/校验失败清理/卸载隔离、RTM addon 解压/自检/同系列替换/本地权重保留、本地权重在 bundle 安装/卸载间保留、后台安装关闭弹窗继续运行并在重开后显示已安装、RTM 单帧与批量流程、来源颜色/可见性/回退显示/重标自动显示原始+新方案、Locate 建议对话框同步与窗口集成、姿态/物体分组、GPU 预检与 RTM provider/设备参数、窗口自动跳转、品牌图标可用等）。
- 本 exe 不包含上游旧版 LabelPaw 单体主窗口与 TrainingPlatform 壳：本机 MonkeyQt 0.2.5 缺少它们依赖的 `MkMessageBox` 等组件，旧版主程序与完整打包仍需匹配版本的 MonkeyQt 环境。
