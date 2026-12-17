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

## 验证记录

- 在 `label` 环境用 PyInstaller 6.22.2 构建成功，生成单文件 `dist/LabelPaw-MCRec.exe`（59,334,045 字节）。
- 实机启动 exe 并传入 `D:\data\MCRec_261216172510`：窗口标题 `MCRec 多视角校对 — MCRec_261216172510`，6 相机、2396 帧界面正常渲染（PrintWindow 截图检查），关闭后 overlay 自动写入 exe 同级 `runs/mcrec_projects/`。
- 本 exe 不包含旧版 LabelPaw 单体主窗口与 TrainingPlatform 壳：本机 MonkeyQt 0.2.5 缺少它们依赖的 `MkMessageBox` 等组件，旧版主程序与完整打包仍需匹配版本的 MonkeyQt 环境。
