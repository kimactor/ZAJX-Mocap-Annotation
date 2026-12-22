<div align="center">
  <p>
    <a href="https://github.com/kimactor/ZAJX-Mocap-Annotation" target="_blank">
      <img alt="ZAJX Mocap Annotation" width="200" src="assets/logo.png">
    </a>
  </p>
  <h1>ZAJX Mocap Annotation</h1>
  <p><strong>MCIS ZAJX 动捕标注平台</strong></p>
  <p>多相机 MCRec 会话校对 · AI 姿态/物体预标注 · YOLO 导出 · DTW 动作识别</p>
</div>

## 简介

**ZAJX Mocap Annotation** 是为 **MCIS ZAJX** 制作的动作捕捉数据标注平台，基于 PySide6 构建，当前核心交付为 **MCRec 多视角校对/标注平台**。它可以只读打开多相机同步录制的 `MCRec_*` 会话，校对骨架关键点与物体框，调用多个姿态/物体模型生成预标注建议，导出 YOLO 检测/姿态数据集，并支持基于已确认骨架轨迹的 DTW 动作识别。

与上游 LabelPaw 的通用图像标注器不同，本项目的流程围绕动捕标注展开：多相机同步帧浏览、骨架关键点精细校对、原始 MCIS 结果与 AI 结果叠加对比、来源着色与显隐、模型下载/显存保护、批量预标注和 YOLO/DTW 导出。原始录制目录始终只读，所有人工修改与项目状态保存在独立 overlay 文件中。

## 主要功能

### 多相机 MCRec 会话校对

- 读取 `recording_meta.json`、多相机图像帧与 `skeleton/`、可选 `object/`、`skeletons_3d` 等结果；支持任意相机切换与同步帧浏览。
- 自动打开任一相机有数据的第一帧；提供「首个/上一/下一有数据」跳转与帧号、相机状态、项目保存状态显示。
- 内置 COCO-17 骨架定义，支持导入自定义骨架（`runs/skeletons/*.json`）；可拖动/缩放/移动对象、修改关键点、放置缺失关节。
- 「原始对比」默认开启：被 Sapiens2/RTM/RTMO 重标后的骨架会用蓝色较粗虚线叠加原始 MCIS 关键点，方便直接对比；隐藏当前 AI 方案时回退显示原始 MCIS 骨架。
- 全局人物 ID 只读显示（来自 `skeletons_3d.camera_links`），不写回源数据。

### 画布缩放与快捷标注

- 鼠标滚轮以光标为锚缩放（1x～24x），适合标注手指、脚部等小细节；按住中键拖动或 `Space + 左键` 拖动平移；底栏提供缩放百分比、`- / + / 适应` 按钮。
- 左侧快捷工具栏：选择、矩形、多边形、旋转框、四边形、保存、撤销、重做、删除、适应。按钮正文直接显示快捷键，悬停 tooltip 给出完整说明与快捷键。
- 多边形：左键依次加点（至少 3 点），点击起点、双击、回车或右键完成，`Backspace` 退点；旋转框：依次点击起点、终点确定一条边，再移动鼠标确定宽度后点击完成；四边形：依次点击 4 个顶点。
- 人工新增的矩形/多边形/旋转框/四边形写入 overlay `extras` 的 `shape`/`polygon` 与轴对齐 `bbox`，可移动、拖框角缩放、改类别或删除。
- 50 步撤销/重做覆盖人工新增、几何编辑、移动、缩放、删除、恢复原始、状态确认/弃用/重置/全部确认、改类别以及 AI 单帧/批量结果。

| 操作 | 快捷键 |
| --- | --- |
| 选择 / 退出当前工具 | `V` / `Esc` |
| 矩形 / 多边形 / 旋转框 / 四边形 | `R` / `P` / `O` / `Q` |
| 保存 | `Ctrl+S` |
| 撤销 / 重做 | `Ctrl+Z` / `Ctrl+Y` 或 `Ctrl+Shift+Z` |
| 删除选中的新增/AI 建议 | `Delete` |
| 确认 / 弃用 / 重置为待确认 | `C` / `X` / `U` |
| 上一帧 / 下一帧 | `A` / `D` |
| 首个 / 上一 / 下一有数据帧 | `Home` / `Shift+Left` / `Shift+Right` |
| 放大 / 缩小 / 适应窗口 | `Ctrl+=` / `Ctrl+-` / `Ctrl+0` |

### AI 预标注与统一模型配置

主界面 AI 区分为两个分组，姿态与物体结果可同时叠加显示：

- **姿态重标**
  - **Sapiens2 Pose 1B**：重标本帧当前相机中待确认骨架的关键点。
  - **RTM 姿态**：内置 13 个 OpenMMLab 官方变体（RTMO s/m/l、RTMPose t/s/m/l-256/l-384/x、RTMW m/l-256/l-384/x），同系列同时只保留一个生效版本。
  - **YOLO11s 姿态**：新增待确认骨架建议。
- **物体粗标**
  - **LocateAnything3B**：点击「LocateAnything 粗标…」或查询框回车打开建议类别对话框（可编辑查询、常用组合、22 个类别复选框，与查询框双向同步）；批量预标注对话框同样提供「建议类别…」。
  - **YOLO11s 检测**：添加待确认物体检测建议。
- **模型配置弹窗**：主界面仅保留一个「模型配置」按钮。共享运行环境与模型卡片支持「下载并安装/重新下载校验」「卸载」，并可为每个模型选择本地权重（YOLO 支持「最近训练」扫描 `runs/` 下的 `best.pt`/`last.pt`）；不向用户暴露 Python 环境或 venv 路径。
- **后台任务**：下载/安装/卸载由主窗口后台任务控制器管理，关闭「模型配置」弹窗不会中断任务；主界面按钮显示进度，重新打开可继续查看或取消，退出前会询问并清理。
- **显存保护**：单帧推理后默认自动释放模型显存（可关闭并持久化）；「停止模型」可随时停止模型进程而不关闭软件；批量预标注结束/失败/取消自动停止模型。启动推理前用 `nvidia-smi` 检查空闲显存，低于估算余量时提示并拒绝启动（Sapiens2 6.5GB / LocateAnything 7.2GB / YOLO 0.9GB / RTMO、RTMPose 2GB / RTMW 2.5GB）；批量启动前按最高需求预检；CUDA OOM 给出友好提示。RTMO/RTMPose/RTMW 优先 CUDAExecutionProvider，无 GPU 或 CUDA 不可用时回退 CPU。
- **批量预标注**：支持帧范围、帧步长、相机选择与断点续跑；后台按 provider 分组执行并定期保存，取消时保留已完成结果。
- **来源着色与可见性**：原始 MCIS（骨架蓝/物体琥珀）、Sapiens2（粉）、RTMO（玫红）、RTMPose（青）、RTMW（蓝绿）、LocateAnything3B（紫）、YOLO 检测（黄）、YOLO 姿态（绿）、人工新增（橙）在画布、列表、标签、按钮与菜单中一致区分；「方案可见」面板带颜色方块与勾选框（全部显示/全部隐藏），逐来源显隐并持久化。

### 校对、导出与 DTW

- 确认/弃用/重置/恢复原始/删除建议/改类别；人工与模型输出在确认前均视为建议，只有 `confirmed` 条目进入训练数据导出。
- **YOLO 检测导出**：合并类别显示名、按连续 class id 生成 YOLO 格式；非矩形人工形状导出时使用轴对齐 `bbox`；按帧号末尾留出验证集（比例可配置，按帧范围划分避免相邻帧泄漏）。
- **YOLO 姿态导出**：导出当前骨架定义下已确认的骨架观测，供训练平台使用。
- **最近导出注册表**：导出成功写入 `runs/mcrec_exports.json`；TrainingPlatform 导入对话框与训练任务创建对话框可读取（上游兼容功能）。
- **YOLO 训练与结果评估**：主窗口 AI 行「训练 YOLO…」基于当前检测权重与最近导出数据集微调；训练输出的逐项解读、固定基准集对比与判定门槛见 [`docs/yolo_training_eval.md`](docs/yolo_training_eval.md)。
- **DTW 动作识别**：动作片段管理、骨架序列导出、模板构建、留一评估/混淆矩阵、拒识阈值、JSON 模型包保存/加载与当前片段测试。

## 快速开始

### 使用打包后的 exe（Windows）

构建后的单文件程序位于 `dist/ZAJX-Mocap-Annotation.exe`（约 274 MB，含 RTM ONNX 运行组件，不带模型权重与训练环境）：

```powershell
dist\ZAJX-Mocap-Annotation.exe
dist\ZAJX-Mocap-Annotation.exe D:\data\MCRec_xxx   # 直接打开会话
```

请在 exe 同级使用可写目录（不要放在 `Program Files` 只读目录）。首次使用点右上角「模型配置」下载并安装共享运行环境和所需模型；运行数据保存在 exe 同级的 `data\` 与 `runs\` 中。详细操作见 `dist\使用说明.txt`。

### 从源码运行

```powershell
C:\Users\max\miniconda3\envs\label\python.exe -m zajx_mocap_annotation.mcrec [session_dir]
```

环境 `label` 已包含 PySide6、Numpy 等 MCRec 工作台运行依赖；完整 AI 模型通过模型配置自动下载到独立 bundle 中，不污染开发环境。

### 重新构建 exe

```powershell
# 如 packaging\vendor\rtm-py312-win64.zip 缺失，先生成（约 215 MB，不入库）
C:\Users\max\miniconda3\envs\label\python.exe packaging\build_rtm_addon.py
C:\Users\max\miniconda3\envs\label\python.exe -m PyInstaller packaging\zajx_mocap_annotation.spec --noconfirm
```

- 入口：`packaging/zajx_mocap_annotation_launcher.py` → `zajx_mocap_annotation.mcrec.__main__`
- 配置：`packaging/zajx_mocap_annotation.spec`
- exe 内包含骨架定义、`providers/*.py` worker 脚本、像素龙 LOGO 资源与 RTM 运行组件 zip（若本地存在）。

## 配置、目录与升级说明

应用根目录下的数据布局：

| 路径 | 用途 |
| --- | --- |
| `data/runtime-base/py312-torch271-cu128/` | 共享只读 Python/CUDA 基础运行时 |
| `data/bundles/<id>/` | 每个模型独立的权重/模型、venv、缓存与清单 |
| `runs/mcrec_models.json` | 模型路径与本地权重配置 |
| `runs/mcrec_projects/<session>_<hash>.zajx_mocap_annotation.json` | 每个 MCRec 会话的校对 overlay |
| `runs/mcrec_exports.json` | 最近 YOLO 导出记录 |
| `runs/skeletons/*.json` | 用户自定义骨架定义 |

- 原始 `MCRec_*` 录制目录只读，软件不会写回图像、`skeleton/`、`object/` 或源 JSON。
- 本项目已从 LabelPaw 完整更名为 ZAJX Mocap Annotation：Python 包为 `zajx_mocap_annotation`，overlay 扩展名为 `.zajx_mocap_annotation.json`，QSettings 组织/应用为 `ZAJX` / `MocapAnnotation`，环境变量为 `ZAJX_MOCAP_WEIGHTS_DIR` / `ZAJX_MOCAP_MODEL_CONFIG`。
- 从旧版升级：旧的 `*.labelpaw.json` overlay 可将后缀改为 `.zajx_mocap_annotation.json` 后复用；旧版 QSettings 配置不会自动迁移；运行时会因 marker 变化重新校验/安装。
- 外部托管说明：共享运行时托管在 ModelScope 的仓库 ID 仍沿用 `Maxjin/labelpaw-runtime-base`，宿主机上的运行时归档文件名保持原样，仅用于兼容既有下载链接，不属于本地应用标识。

## 开发与测试

```powershell
# 纯数据层与 UI 测试（该环境无 pytest，使用标准库 unittest）
C:\Users\max\miniconda3\envs\label\python.exe -m unittest zajx_mocap_annotation.tests.test_mcrec -v
```

UI 测试在无交互环境下可配合 `QT_QPA_PLATFORM=offscreen` 运行。当前 72 项测试覆盖会话读取、overlay 持久化、骨架 Schema、预标注结果合并、模型运行时管理、RTM/GPU 保护、来源显隐、画布缩放/平移与形状编辑、撤销/重做、快捷工具、批量任务、YOLO 导出与 DTW。

目录概览：

- `zajx_mocap_annotation/mcrec/`：MCRec 会话、骨架、overlay、校对 UI、模型配置、AI 预标注、批量任务、YOLO 导出与 DTW。
- `zajx_mocap_annotation/mcrec/providers/`：外部模型 worker、模型配置解析与进程客户端。
- `zajx_mocap_annotation/config/`：路径配置、骨架定义与关键点模板。
- `assets/`：像素龙 LOGO（`logo.png`、`logo-64.png`、`logo.ico`）。
- `packaging/`：PyInstaller 配置、启动器与 RTM 运行组件构建脚本。
- `main.py`、`TrainingPlatform/`、`ui/`：上游 LabelPaw 遗留模块，保留用于兼容参考，不是当前 exe 的入口。

## 许可证与致谢

本项目采用 GPL-3.0 License（见 `LICENSE`）。项目由原 LabelPaw 项目演进而来，感谢原作者 `luohuabuxiema` 以及 Sapiens2、LocateAnything3B、Ultralytics YOLO、OpenMMLab RTMO/RTMPose/RTMW、ModelScope 等开源项目与模型提供方。

GitHub 仓库：[https://github.com/kimactor/ZAJX-Mocap-Annotation](https://github.com/kimactor/ZAJX-Mocap-Annotation)
