# TODO / 后续路线

> 更新于 2026-12-18。只记录尚未完成或暂缓事项；已完成改动与验证见 `DEVLOG.md`。

## 已完成（当前基线）

- MCRec 多视角帧校对、overlay 版本字段、自定义骨架、Sapiens2-1B / LocateAnything3B / YOLO 检测与姿态预标注（单帧 + 批量 + 帧步长 + 断点续跑 + 实时刷新）。
- 人工新增物体框、修改类别；检测导出按类别名合并；全局人物 ID 只读显示；原始对比开关。
- YOLO 置信度阈值与导出验证集比例可配置；TrainingPlatform 最近 MCRec 导出（数据集导入 + 训练 YAML 预填）与“最近训练”权重选择（UI 编译验证）。
- **DTW 平台 v1**：动作片段管理、骨架序列 JSON 导出、模板构建、留一评估/混淆矩阵、拒识阈值、模型包保存与加载模型包测试当前片段。
- **基础运行时与模型下载**：`Maxjin/labelpaw-runtime-base@0b993605`（基础运行时环境 zip 3.59 GiB + 清单）已上传 ModelScope；模型管理器从 `facebook/sapiens2-pose-1b`、`nv-community/LocateAnything-3B`、`Ultralytics/YOLO11`（yolo11s 检测/姿态）下载权重，bundle 独立 venv/缓存/事务安装/自检/卸载；真实下载安装与 1B/Locate/YOLO 推理已验证（基础 156s，Sapiens2-1B 167.6s + 29s 加载 + 2 人推理 62.2s；Locate 152.3s + 21s 加载 + 7.6s 请求；YOLO11s 检测/姿态秒级下载并推理成功）。只保留 Sapiens2 1B，0.4B/0.8B 已移除。
- **有数据帧跳转**：任一相机判定，新项目自动跳到第一个有数据帧并切到有数据的相机；新增首个/上一/下一有数据按钮、Home/Shift+Right 快捷键、当前帧有数据状态显示。
- **单文件 exe**：`dist/ZAJX-Mocap-Annotation.exe`（含 ZAJX Mocap Annotation logo 图标与内置 RTM 运行组件，约 274 MB，PyInstaller）包含上述 MCRec 功能，实机启动与弹窗截图检查通过。
- **统一「模型配置」弹窗**：原「模型下载」与「模型设置」合并为单个「模型配置」按钮；页面保留共享运行环境 + 模型卡片（下载并安装/卸载），并增加每模型本地权重选择与 YOLO「最近训练」/「清除本地」；Python 环境/venv 不再向用户显示。本地权重在模型安装/卸载时保留；环境自动解析（bundle venv > 共享基础运行时），本地权重无运行环境时提示安装共享运行环境。
- **后台下载/安装**：`RuntimeTaskController` 归属主窗口，关闭「模型配置」弹窗不会中断下载/安装；主界面按钮显示进度，重新打开弹窗可继续查看/取消；退出软件前确认并取消清理。安装完成自动应用/保存模型配置。
- **RTMO / RTMPose / RTMW 姿态模型（CUDA 优先，无 GPU 回退 CPU）**：13 个官方变体（RTMO s/m/l、RTMPose t/s/m/l-256/l-384/x、RTMW m/l-256/l-384/x），模型配置中按系列选版本下载/卸载或选本地 `.onnx`；同系列同时只保留一个生效版本；`onnxruntime-gpu 1.22.0 + rtmlib` 组件随 exe 打包（`packaging/build_rtm_addon.py` 生成，不入库），真实安装与推理（CPU/无 GPU 回退）验证通过。单帧「RTM 姿态」菜单与批量预标注均已接入。
- **来源颜色与可见性**：原始 MCIS（蓝/物体琥珀）、Sapiens2（粉）、RTMO（玫红）、RTMPose（青）、RTMW（蓝绿）、LocateAnything3B（紫）、YOLO 检测（黄）、YOLO 姿态（绿）、人工新增（橙）独立着色；按钮/菜单带颜色方块；轨迹栏「方案可见」改为带勾选框与色块的复选框面板（全部显示/全部隐藏）并持久化；隐藏 AI 方案时回退显示原始 MCIS 骨架；`原始对比` 默认开启并加粗蓝色虚线，重标后自动保证原始与当前方案同时显示。
- **LocateAnything3B 粗标对话框与界面分组**：点击「LocateAnything 粗标…」或查询框回车打开建议类别对话框（当前查询、常用组合、22 个建议类别复选框、可自由编辑）；批量预标注查询行同样提供「建议类别…」。主界面 AI 区分成「姿态重标」（Sapiens2 / RTM 姿态 / YOLO 姿态）与「物体粗标」（LocateAnything 粗标… / YOLO 检测 / 查询）两个分组框，姿态与物体结果可同时显示。
- **显存保护**：「停止模型」按钮随时卸载当前模型而不关闭软件；单帧推理后默认自动释放显存（可勾选关闭并持久化）；批量预标注结束/失败/取消自动卸载模型；Sapiens2/Locate/YOLO/RTMO/RTMPose/RTMW 启动前检查空闲显存（Sapiens2 6.5GB / Locate 7.2GB / YOLO 0.9GB / RTMO、RTMPose 2GB / RTMW 2.5GB），不足时提示并拒绝启动；批量前按最高需求预检；OOM 错误友好提示；RTM 优先 CUDA、无 GPU 或不可用时回退 CPU。
- **精细标注缩放、快捷工具与撤销重做**：滚轮以光标为锚缩放（1x～24x）、中键/Space+左键平移、`Ctrl+0`/适应窗口；左侧快捷栏（选择 V/Esc、矩形 R、多边形 P、旋转框 O、四边形 Q、保存 Ctrl+S、撤销 Ctrl+Z、重做 Ctrl+Y、删除 Del、适应 Ctrl+0），按钮直接显示快捷键、悬停 tooltip 含完整说明与快捷键；多边形/旋转框/四边形写入 extras 的 `shape`/`polygon` 并保持轴对齐 `bbox`（YOLO 检测导出仍用 `bbox`）；50 步撤销/重做覆盖人工几何/状态/类别/删除/恢复及 AI 单帧/批量结果。
- **项目更名 ZAJX Mocap Annotation 与像素龙 LOGO**：Python 包更名为 `zajx_mocap_annotation`，overlay 扩展名改为 `.zajx_mocap_annotation.json`，QSettings 改为 `ZAJX/MocapAnnotation`，环境变量改为 `ZAJX_MOCAP_*`，运行组件 marker 更名，exe 更名 `dist/ZAJX-Mocap-Annotation.exe`；新像素风卡通龙图标替换 `assets/logo.png` / `logo-64.png` / `logo.ico`；GitHub 独立仓库 `kimactor/ZAJX-Mocap-Annotation` 与 README/说明重写为 MCIS ZAJX 动捕标注定位。

## P1 优先（收尾与交付）

1. **旧版上游 LabelPaw 主窗口 / TrainingPlatform 运行验证与打包（阻塞）**
   - `label` 环境与 GitHub main 归档的 `monkeyqt` 都是 0.2.5，缺少 TrainingPlatform 需要的 `MkMessageBox`、`MkSkeleton`、chart 组件等，`main.py` 无法导入，旧版主窗口及 TrainingPlatform 改动（最近 MCRec 导出/最近训练）未运行验证；需要匹配版本的 MonkeyQt 或兼容层。
   - 若需要单个 exe 同时包含旧版标注器，还需解决旧版对 torch/PIL/ultralytics 的运行依赖。
2. **在打包后的 exe 中实际点击验证运行时/模型下载**
   - 核心管理器已用真实 ModelScope 数据验证，但 exe 内通过对话框点击完成下载→自检→自动填入设置→单帧预标注仍建议实机走一遍（UI 使用同一代码路径）。
3. **自定义/训练后 YOLO 权重**
   - 当前官方 YOLO11s 检测/姿态可一键安装；自训练 best.pt 在「模型配置」中用「最近训练」或「选择本地权重…」覆盖，不生成独立 bundle（“清除本地”可恢复在线权重）。若需多权重并行 profile 管理再增加“注册本地权重 bundle”。
4. **实机长时间批量测试与显存阈值校准**
   - 已用真实帧验证 RTMO/RTMPose 推理与单帧/批量代码路径，以及无 GPU 时 CUDA→CPU 回退；训练占用 14GB 显存期间未主动执行 CUDA 推理实测（预检应拒绝启动）。建议训练结束后实测 RTM CUDA 推理，并按需调整 `gpu.py` 阈值（Sapiens2 6.5GB / Locate 7.2GB / RTMO/RTMPose 2GB / RTMW 2.5GB）。

## P2 第二阶段 / 规模化

- **多会话数据集管理**：多会话合并导出、数据集版本、按会话/人物分组划分（当前单会话导出，验证集比例可配置）。
- **多相机同屏视图**：相机缩略图条或同步多视图（当前单相机大图 + 相机切换，已可叠加原始关键点对比）。
- **Sapiens2 308 点扩展与 3D 命名**：利用面部/手部点映射到自定义骨架（当前 tracker 取前 17 COCO）；3D 22 关节额外 5 点需要 MCIS 拓扑命名规范后才能标注显示。
- **OBB 旋转框导出**：当前数据 `angle_rad=0`；人工可用旋转框/多边形/四边形标注，几何保存在 overlay `shape`/`polygon`，但 YOLO 检测导出仍取轴对齐 `bbox`；如后续有旋转框训练需求再实现 OBB 格式导出。
- **批量吞吐优化**：采样步长与断点续跑已支持；Sapiens2-1B 单请求约 30 秒/人、Locate 约 1~2 秒，如实际批量耗时成为痛点再考虑更深的推理加速。

## P3 暂缓（有实际使用问题再优化）

- 同时常驻两个/多个模型（当前单模型进程，切换约 10~25 秒加载；16 GB 显存同时容纳多个大模型有 OOM 风险）。
- 批量断点续跑的更细粒度失效（模型权重/查询类别变更后需手动取消“断点续跑”，当前按 provider+帧+相机 记录，UI 已提示）。
- 单帧 YOLO/Locate 预标注与人工编辑的版本保护（Sapiens2 已做 revision 校验；其它来源目前靠覆盖规则，实际遇到竞态再补）。
- Overlay 大文件压缩、JSON 解析缓存、进度提示美化等性能细节。

## 暂不做（除非目标变化）

- 帧级随机划分数据集：相邻帧高度相似会造成验证集泄漏，坚持按帧范围/会话/人物划分。
- 自动把高置信度 AI 预标注直接算作真值：只允许显式人工“确认/全部确认”，保持真值可追溯。
- 把 torch/CUDA/基础运行时或大模型权重塞进单个 exe：继续“基础运行时 + 模型目录外部管理”；exe 仅内置精简的 RTM ONNX 运行组件（约 215MB，可重建）。
- 视频时间轴/视频解码：当前数据是同步多相机图像帧序列，不做视频播放器类功能。
