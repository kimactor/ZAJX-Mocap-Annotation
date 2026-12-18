# packaging/vendor

构建 `dist/ZAJX-Mocap-Annotation.exe` 前需要在本目录放置 `rtm-py312-win64.zip`（约 215 MB）：

- 内容：RTMO / RTMPose / RTMW 的 CPU/GPU ONNX 运行组件（`onnxruntime-gpu==1.22.0` + `rtmlib==0.0.16` + 少量纯 Python 依赖，zip 内路径为 `Lib/site-packages/...`）。
- 来源：由 `python packaging\build_rtm_addon.py` 从 PyPI 官方 wheel（固定版本与 onnxruntime-gpu wheel SHA256）生成，并在安装 RTM 模型时解压到共享运行环境。
- 该 zip 体积超过常规 Git 托管范围，已加入 `.gitignore` 不入库；请在本地保留该文件，重新构建 exe 前如缺失先运行生成脚本。
