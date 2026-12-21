# ZAJX Mocap Annotation Instructions

> 通用规则（沟通、工程纪律、Git Workflow、视觉/动捕领域规则、DEVLOG 机制）见全局 `~/.config/opencode/AGENTS.md`，此处只写本项目特有内容，不要重复通用规则。

## Project Shape

- ZAJX Mocap Annotation（MCIS ZAJX 动捕标注平台）是面向 MCIS ZAJX 动捕标注的 PySide6 桌面工具，当前核心交付为 MCRec 多视角校对/标注平台；仓库中仍在的 `main.py` 是上游旧版单体入口（图像矩形/多边形/点/OBB/关键点 + SAM2/SAM3 + YOLO 预标注），`zajx_mocap_annotation/` 放可复用核心（画布、形状、导出、模型客户端、路径配置、DTW），`TrainingPlatform/` 是上游 YOLO 训练/指标/导出平台。
- MCRec 会话数据（多相机同步图像帧 + 每帧 `skeleton/`、可选 `object/` 模型结果 JSON）是主要数据格式；原始录制目录只读，人工校对写入独立项目 overlay。

## Build / Run

- 开发运行：`C:\Users\max\miniconda3\envs\label\python.exe main.py`
- MCRec 校对工作台可独立启动：`C:\Users\max\miniconda3\envs\label\python.exe -m zajx_mocap_annotation.mcrec [session_dir]`
- 纯数据层测试（无需 Qt）：`C:\Users\max\miniconda3\envs\label\python.exe -m unittest zajx_mocap_annotation.tests.test_mcrec -v`
- 该环境没有 pytest；测试使用标准库 `unittest`。

## Layout

- `zajx_mocap_annotation/mcrec/`：MCRec 会话读取、骨架 Schema、overlay 项目存储、校对 UI（`window.py`、`canvas.py`）、统一模型配置窗口（`runtime_dialog.py`：下载/安装/卸载模型 + 每模型本地权重选择，不暴露 Python 环境）、LocateAnything3B 粗标查询/建议对话框（`locate_dialog.py`）、共享 AI 预标注逻辑（`prelabel.py`）、批量预标注（`batch_dialog.py`、`batch_job.py`）和 YOLO 导出（`export_yolo.py`，只导出 `confirmed`，按帧号末尾留出验证集）。
- `zajx_mocap_annotation/mcrec/providers/`：外部模型 worker（`sapiens2_worker.py`、`locateanything_worker.py`、`yolo_worker.py`）、JSONL 协议（`worker_common.py`）、QProcess 客户端（`process_client.py`）、路径配置（`model_config.py`）与 LocateAnything 答案解析（`locate_parsing.py`）。
- `zajx_mocap_annotation/mcrec/dtw.py`、`dtw_dataset.py`、`dtw_dialog.py`、`sequence_export.py`：DTW 后端（缺失点掩码、归一化、模板分类、拒识阈值、评估、JSON 模型包）、overlay 动作片段（`data["actions"]`）到 DTW 的桥接与留一评估、DTW 对话框（动作片段/序列导出/模板构建/模型包保存/加载模型包测试当前片段）以及已确认骨架轨迹序列导出（按 `camera_id + person_id`，不含无跨帧 ID 的 extras）。
- 画布“原始对比”开关（`chkRawGhost` / `canvas.set_show_raw_ghost`）：默认开启；仅当骨架 `keypoints_overridden` 时，用原始 MCIS 蓝色较粗虚线在后层绘制 `raw_keypoints`，重标成功后（Sapiens2/RTM/RTMO）会自动勾选并确保原始 MCIS 与当前方案可见，同时显示蓝色原骨架与当前结果；隐藏当前 AI 方案时若有原始关键点则回退绘制原始 MCIS 骨架。
- TrainingPlatform 训练创建对话框另有“最近 MCRec 导出”按钮，按当前任务（detect/pose）从导出注册表选择 YAML；`runtime_dialog.py` 的“最近训练”按钮扫描 `<app_root>/runs` 最近的 `best.pt`/`last.pt` 填入 YOLO 本地权重路径。
- `zajx_mocap_annotation/mcrec/export_registry.py`：导出成功时写 `runs/mcrec_exports.json`，供 TrainingPlatform 数据集导入对话框“最近 MCRec 导出”读取。
- `zajx_mocap_annotation/mcrec/runtime_manager.py`、`runtime_tasks.py`、`runtime_dialog.py`：基础运行时 + 模型 bundle 管理器、后台任务控制器与合并后的「模型配置」弹窗（主窗口仅保留一个「模型配置」按钮）。基础运行时从 ModelScope `Maxjin/labelpaw-runtime-base`（revision 固定为 `0b99360570b7cabafa3926a83af13087ba221e60`，含 `runtime_manifest.json`、`bundles_manifest.json`（Sapiens2-1B / LocateAnything3B / Ultralytics YOLO11s 检测与姿态）、约 3.59 GiB 运行时 zip）下载到 `<app_root>/data/runtime-base/py312-torch271-cu128/`；模型权重来自官方 `facebook/sapiens2-pose-1b`（仅 1B，固定 revision）、`nv-community/LocateAnything-3B`（固定 revision）和 `Ultralytics/YOLO11`，下载到 `<app_root>/data/bundles/<id>/`（私有 `venv`、`cache`、`manifest.json`）。安装事务：staging 下载校验 sha256 → 建 venv → worker 自检 → 原子替换；失败清理 staging；卸载只删 bundle 目录。基础运行时只在无 bundle 依赖时可卸载。模型卡片提供“下载并安装/卸载”，本地权重选择写入 `sapiens2_checkpoint` / `locateanything_model_dir` / `yolo_detect_weights` / `yolo_pose_weights`；本地权重（bundle 目录外且存在的文件/目录）在 bundle 安装/卸载时保留，Python 环境自动解析为已安装 bundle venv 或共享基础运行时，不向用户显示。`RuntimeTaskController` 归属于主窗口：关闭模型配置弹窗后下载/安装/卸载继续在后台运行，主界面按钮显示进度，重新打开弹窗可继续查看/取消；退出软件前询问并取消清理。
- RTMO/RTMPose/RTMW 姿态模型：`rtm_catalog.py` 内置 13 个官方变体（RTMO s/m/l、RTMPose t/s/m/l-256/l-384/x、RTMW m/l-256/l-384/x），权重从 OpenMMLab 官方直链下载（zip 内 `end2end.onnx` 解包到 `model/<bundle>.onnx`），与远程 `bundles_manifest.json` 合并；每类同时只保留一个生效变体（安装新变体会移除同系列旧 bundle）。运行组件为 `onnxruntime-gpu 1.22.0 + rtmlib 0.0.16` 及依赖（约 215 MB），zip 由 `packaging/build_rtm_addon.py` 生成到 `packaging/vendor/rtm-py312-win64.zip`（已 gitignore，不入库；缺失时重建 exe 前先运行脚本），spec 把它作为数据文件打入 exe。安装任意 RTM bundle 或选择本地 RTM 权重时解压到共享运行环境 `Lib/site-packages`（marker `.zajx_mocap_annotation_addon_rtm.json` 含 sha256，旧版本 addon 会自动重装）；`providers/rtm_pose_worker.py` 把 torch/lib 的 CUDA/cuDNN DLL 加入搜索路径，`--device cuda:*` 时优先 CUDAExecutionProvider，CUDA 不可用/无 GPU 自动回退 CPU，CUDA OOM 则报错退出不静默降级；安装自检固定用 CPU 避免安装时占显存。`apply_installed_to_settings` 映射 `rtmo_model_path`/`rtmpose_model_path`/`rtmw_model_path` 与隐藏的 `rtm_python`；远程仓库 pin 不需要变更。
- VLM 预审连接配置（`providers/model_config.py`、`runtime_dialog.py`）：`ModelSettings` 新增 `vlm_base_url` / `vlm_model` / `vlm_api_key`（仅内存）/ `vlm_concurrency`（1-64，默认 4）/ `vlm_timeout`（秒，默认 60）；模型配置弹窗新增「VLM 预审（局域网大模型，如 Qwen4-VL）」卡片（服务地址、模型名、密码模式 API Key 输入框+「清除密钥」+状态标签、并发、超时、**测试连通** 按钮+结果标签），编辑框失焦/关闭即保存清空输入框。API Key 仅用 Windows DPAPI（CryptProtectData，当前用户）加密，写 `runs/mcrec_models.json` 的 `vlm_api_key_enc`（`dpapi:base64`），明文 `vlm_api_key` 永不落盘；加载时 `unprotect_secret` 解密失败返回空串，不影响其余字段。「测试连通」按当前填写值（未保存的也可以）用 `_VlmTestWorker` 调 `GET {base}/models` 校验模型在列表中，结果标签显示绿色成功/红色失败；关闭弹窗前等待测试线程。
- VLM 预审（`providers/vlm_client.py`、`vlm_dialog.py`、`window.py` 的 `btnVlmReview`/`_open_vlm_review`/`_apply_vlm_status`）：主窗口 AI 行「VLM 预审…」弹出 `VlmReviewDialog`，范围=全部待确认物体框（所有帧相机）或当前帧当前相机，`collect_pending_objects` 只收 `KIND_OBJECT` 且 `STATUS_PENDING`。`classify_box` 把 bbox 外扩 1 倍上下文、短边放大到 ≥384（上限 896）、红框标出目标、JPEG data URL + 固定中文 prompt 发 `POST {base}/chat/completions`（本地模型 token 免费：`max_tokens` 取 `GET /models` 的 `context_length`/`max_model_len`/`meta.n_ctx`（缺省 262144），服务端若以 400/413/422 拒绝超大 `max_tokens` 则用 8192 重试；思考型模型的 reasoning 占 token；`parse_verdict` 解析 `lantern|not_lantern|uncertain + 0-100 confidence`）；`test_connection` 区分「服务在但无已加载模型」（服务端可能空闲卸载）与「模型不在列表中」。`decide_action`：`confidence >= 阈值`（对话框默认 80，可 50-100）时 `lantern→确认`（可关）、`not_lantern→弃用`（可关），其余/uncertain/失败保持待确认留人工连续校对。`VlmReviewWorker`（QThread + 线程池，并发/超时取设置）发 `decided/progress/completed/failed`；对话框每 25 项存盘、可取消（保留已完成）、结束/取消将有改动的整批记为一步撤销「VLM 预审」；`_apply_vlm_status` 在 overlay entry 附加 `vlm:{verdict,confidence,model,at}`。只审已有框、不找新框。
- `zajx_mocap_annotation/mcrec/sources.py`、`canvas.py`、`window.py`：来源（MCIS 原始蓝/物体琥珀、Sapiens2 粉、RTMO 玫红、RTMPose 青、RTMW 蓝绿、LocateAnything3B 紫、YOLO 检测黄、YOLO 姿态绿、人工新增橙）决定待确认项的画布/列表/标题颜色与按钮/菜单色块；状态配色优先于来源——已确认（`STATUS_CONFIRMED`）画布框/骨架/标题与列表统一绿色 `CONFIRMED_COLOR`（#22c55e，线宽 2.3），已弃用灰色虚线 `REJECTED_COLOR`（#6b7280），选中项一律白色描边 `#ffffff`；`raw ghost`/回退原始 MCIS 仍用原始蓝色。轨迹栏「方案可见」使用内嵌 `QCheckBox` 面板（带色块、勾选框、全部显示/全部隐藏）逐来源显隐并持久化；隐藏 AI 方案时若该骨架有 `raw_keypoints` 则用原始 MCIS 蓝色骨架回退显示；`原始对比` 默认开启，用原始 MCIS 颜色虚线显示修改前关键点。主界面 AI 区按「姿态重标」（Sapiens2 / RTM 姿态 / YOLO 姿态）与「物体粗标」（LocateAnything 粗标… / YOLO 检测 / 查询）两个分组框区分，结果可同时叠加显示。
- 画布交互与快捷工具（`canvas.py`/`window.py`）：滚轮以光标为锚缩放 1x～24x，中键拖动或 Space+左键拖动平移，底栏 `- / 缩放% / + / 适应` 与 `Ctrl+=`/`Ctrl+-`/`Ctrl+0`；缩放/平移只改视图变换，坐标换算/拖动/命中始终使用图像像素。左侧快捷栏提供 选择(V/Esc)、矩形(R)、多边形(P)、旋转框(O)、四边形(Q)、保存(Ctrl+S)、撤销(Ctrl+Z)、重做(Ctrl+Y / Ctrl+Shift+Z)、删除(Del)、适应(Ctrl+0)，按钮正文直接显示快捷键，长说明放 tooltip（含完整快捷键）。人工新增形状写入 overlay `extras`：`shape`（`box`/`polygon`/`rotated_box`/`quad`）与 `polygon`（图像像素顶点列表），`bbox` 恒为轴对齐外接框；移动/框角缩放同步更新 `polygon` 与 `bbox`，YOLO 检测导出仍用 `bbox`。`McrecReviewWindow` 维护 50 步 `project.data` 深拷贝快照撤销/重做，覆盖人工新增/编辑/移动/缩放/删除/恢复原始/确认/弃用/重置/确认全部/改类别及 AI 单帧/批量结果；打开新会话清空历史，任务运行/导出中禁止撤销重做。
- LocateAnything3B 粗标：点击「LocateAnything 粗标…」或查询框回车打开 `LocateAnythingDialog`（当前查询、常用组合预设、建议类别复选框、可编辑查询），确认后执行检测并保留紫色待确认建议；批量预标注对话框的查询行也提供「建议类别…」按钮复用该对话框。
- `zajx_mocap_annotation/mcrec/gpu.py`、`window.py`、`batch_job.py`：GPU 保护：单帧推理完成后默认自动卸载模型释放显存（`chkAutoRelease`，QSettings 持久化，默认开启）；「停止模型」按钮立即 `ModelService.stop` 并恢复 UI（不关闭软件、不终止训练）；批量预标注结束/失败/取消都会停止模型进程；单帧启动 Sapiens2/Locate/YOLO/RTMO/RTMPose/RTMW 前用 `nvidia-smi` 查询空闲显存，低于估算余量（Sapiens2 6.5GB / Locate 7.2GB / YOLO 0.9GB / RTMO/RTMPose 2GB / RTMW 2.5GB）则提示并拒绝启动；批量启动前按已选模型中最高需求做同样预检；RTM 无 GPU 或不可用时回退 CPU；CUDA OOM 错误附加友好提示。
- `zajx_mocap_annotation/mcrec/branding.py`、`assets/logo.png`、`assets/logo-64.png`、`assets/logo.ico`：像素龙卡通 LOGO、主窗口/对话框图标、标题栏 logo 与 exe 图标（`packaging/zajx_mocap_annotation.spec` 的 `icon=` 与 `assets` add-data）；主窗口标题为「ZAJX Mocap Annotation 动捕标注平台」，QSettings 使用 `"ZAJX"/"MocapAnnotation"`，AppUserModelID 为 `ZAJX.MocapAnnotation`。
- `zajx_mocap_annotation/mcrec/navigation.py`：任一相机有数据帧判定（原始骨架/物体检测或未弃用 extras）与首帧/上/下一有数据帧跳转（Home/Shift+Left/Shift+Right）；新项目自动打开首个有数据帧并切到有数据的相机。`find_first_pending_view` / `find_next_pending_view` 按「相机优先」顺序（同一相机帧号升序 → 下一相机 → 回绕）扫描有待确认项的视图，返回全量 confirmed/rejected/被筛选隐藏计数（仅在无待确认视图时填充）。
- 连续校对模式（`window.py` 复选框 `chkContinuous`，QSettings `mcrec/continuous_review` 默认开）：打开/切帧/切相机自动选中当前视图首个可见待确认项（`_visible_in_ui` 过滤）；按 C 确认 / X 弃用后先选本视图下一待确认项，本视图处理完自动按相机优先顺序跳到下一有待确认视图（跳过无框/已处理完视图；无待确认时提示完成计数）；手动 A/D、相机按钮、Home/Shift 跳转进入后也自动选中首个待确认项（不跳过目标视图）；开关关闭恢复原手动点选行为。`_set_selected_status(..., advance=False)` 与 `确认全部` 不自动前进。
- `models/`：旧的本地模型备份目录（不纳入 Git），当前只保留 `LocateAnything3B/` 手动备用；Sapiens2 0.4B/0.8B 已移除。新流程使用 `<app_root>/data/`：`runtime-base/py312-torch271-cu128/` 与 `bundles/<id>/{weights|model,venv,cache,manifest.json}`；见 `models/README.md`、`packaging/README.md`。
- `zajx_mocap_annotation/config/skeletons/`：内置骨架定义（当前 `coco17.json`）；用户自定义骨架放运行目录 `runs/skeletons/*.json`，格式见 `coco17.json` 与 `skeletons.py`。
- `zajx_mocap_annotation/config/config/person.json` 是旧标注器的关键点模板，不要与新 Schema 混用。
- MCRec 项目 overlay 默认保存在应用根目录 `runs/mcrec_projects/<session>_<pathhash>.zajx_mocap_annotation.json`；模型路径配置保存在 `runs/mcrec_models.json`。运行时/组件 marker 为 `.zajx_mocap_annotation_runtime.json` / `.zajx_mocap_annotation_addon_<id>.json`；环境变量为 `ZAJX_MOCAP_WEIGHTS_DIR` / `ZAJX_MOCAP_MODEL_CONFIG`。外部 ModelScope 托管仓库仍沿用 `Maxjin/labelpaw-runtime-base` 及原归档名以保持下载可用（历史兼容例外）；旧版 `.labelpaw.json` overlay 可手动改后缀为 `.zajx_mocap_annotation.json` 复用。
- `TODO.md`：后续优先级（P1/P2/P3/暂不做）与已知缺口；`DEVLOG.md`：已做改动与验证记录。
- `packaging/`：`zajx_mocap_annotation.spec` + `zajx_mocap_annotation_launcher.py` 用 PyInstaller 打单文件 `dist/ZAJX-Mocap-Annotation.exe`（MCRec 工作台，不含旧版 main.py/TrainingPlatform 壳）；`build_rtm_addon.py` 生成 `packaging/vendor/rtm-py312-win64.zip`（约 215MB，不入库）；构建命令与说明见 `packaging/README.md`。spec 的 `binaries` 显式打入 conda `envs/label/Library/bin` 下解析不到但扩展模块需要的 DLL（`ffi-8.dll`（`_ctypes`/DPAPI 必需）、`liblzma.dll`、`libbz2.dll`、`libexpat.dll`），否则冻结 exe 启动时报“DLL load failed while importing _ctypes”。`build/`、`dist/`、`models/` 不入库。

## Conventions

- MCRec 2D 关键点使用 COCO-17 顺序（nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle）；`topology=22` 是骨架拓扑编号，3D 关节数为 22，两者不要混淆。
- 源数据键：骨架观测 ID `sk:<frame>:<cam>:<person_id>:<idx>`，物体观测 ID `obj:<frame>:<cam>:<track_id>:<idx>`；overlay 只追加/更新自己的键，不改源 JSON。
- 坐标约定：2D 像素坐标，原点图像左上角；bbox 为 `[x1,y1,x2,y2]`；关键点 `[x,y,c]`，`c` 为置信度；缺失点用 `null`/缺省表示，不填 `(0,0)`。
- 模型输出未经人工确认不是真值；导出训练数据只取 overlay 中 `confirmed` 的观测。
- AI 预标注：Sapiens2 仅重标当前帧当前相机中 `pending` 的骨架关键点（bbox 沿用原框，写入 `items` 的 `keypoints` 和 `source="sapiens2"`，确认/弃用目标跳过）；LocateAnything3B 的新物体框写入 overlay `extras`（`extra:object:<frame>:<cam>:<seq>`，`label` 为类别下标、`label_name` 为英文类别、`score=None`），重跑时只替换同帧同相机未确认的 LocateAnything 建议。`重置(U)` 只改状态，`恢复原始/删除建议` 才清除几何修改或删除 extra。
- AI 推理在外部 Python 进程中通过 stdin/stdout JSONL 运行，同一时间只保留一个模型进程；worker 脚本需要能被外部解释器按真实文件路径执行（打包时用 add-data 复制，不能只打进 PYZ）。
- 批量预标注（`BatchPrelabelJob`）同一时间只允许 1 个在途请求，任务按 provider 分组（Sapiens2 → YOLO 姿态 → YOLO 检测 → LocateAnything3B）以避免反复加载模型；每 10 个任务/完成/失败时保存 overlay，取消时窗口静默停止 worker、保存已完成结果并刷新视图；成功响应后写 `batch_done[provider]` 用于断点续跑，`dataChanged(frame,cam)` 触达当前可见帧实时刷新。
- YOLO 预标注：`yolo_detect` 的框写入 `extras`（`source="yolo_detect"`，`score` 为检测置信度，类别名取权重 `names`）；`yolo_pose` 写入骨架 extras（`source="yolo_pose"`，`title` 默认 `person <seq>`）。两者重跑只替换同来源未确认建议；人工新增物体 `source="manual"`。
- 检测导出按**类别显示名**（`item.class_name`，缺省 `class_<raw_label>`）排序并分配连续 YOLO class id；YAML 中不安全的名称用 JSON 双引号包裹。类别显示名可由“改类别”写入 `label_name` 覆盖（原始对象存 `items`，extra 存 `extras`）。
- 全局人物 ID：仅从 `skeletons_3d.camera_links[cam_id]` 映射为只读 `ReviewItem.global_person_id` 显示，不写回源数据、不臆造 3D 额外关节名称。
- Overlay 有 `revision` / 条目 `rev`；Sapiens2 请求快照携带 `rev`，结果返回时若目标状态非 pending、extras 已删除或 `rev` 变化则跳过，防止覆盖加载期间的人工修改。
- 运行时数据目录 `<app_root>/data/` 不纳入 Git；模型 bundle 的 venv python 位于 `<bundle>/venv/Scripts/python.exe`。`process_client` 对 bundle venv 自动隔离 `TORCH_HOME/HF_HOME/HUGGINGFACE_HUB_CACHE/XDG_CACHE_HOME/YOLO_CONFIG_DIR/MODELSCOPE_CACHE/MPLCONFIGDIR` 到 `<bundle>/cache/*` 并移除 `PYTHONPATH/PYTHONHOME`。
- Sapiens2 1B/5B 在 `sapiens2_worker.py` 中强制 `max_batch=1`（16 GB 显存）；0.4B/0.8B 权重不再随项目默认提供。运行时上传仓库只放基础运行时，不上传模型权重。

## Forbidden

- 不写回或覆盖 `MCRec_*` 录制目录中的图像、`skeleton/`、`object/` 或配置文件。
- 不将 3D `skeletons_3d` 的 22 个关节默认映射成 COCO-17 名称；其额外 5 点命名未定义前只保留原始索引。
- 不在 UI 线程加载重型深度学习模型；不把模型权重或训练环境静态写死到代码路径。
