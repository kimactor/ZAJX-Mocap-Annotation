# YOLO 训练结果查看与评估指南（灯笼检测）

本文说明每次用主窗口「训练 YOLO…」微调完成后，如何查看 `dist\runs\yolo_train\<训练名称>\` 里的输出，并按固定流程判断这次训练是否合理、新模型是否应该替换线上权重。

> 适用模型：单类 `lantern` 检测（yolo26n 架构，640 输入），起点权重默认是当前 YOLO 检测本地权重（如 `detect_v3_field\weights\best.pt`），数据集默认是最近一次「导出 YOLO 检测」生成的 `data.yaml`。

---

## 0. 总览：先表格、后曲线、再固定基准对比

```
① args.yaml 核对（权重/数据集/参数对不对）
② results.csv 表格（best epoch 位置、loss 趋势、指标组合）
③ results.png 扫一眼确认趋势
④ 阈值曲线 + 混淆矩阵 + val_batch 图（找错误类型）
⑤ 固定基准集对比（旧域 val + 新域 val，决定是否"提升"）
⑥ 部署侧抽查（设为本地权重，在没参与训练的一天预标注抽查）
⑦ 记录一行结果
```

前 4 步只看训练目录本身（约 5 分钟），第 5 步是决定"是否提升"的关键（约 5 分钟），第 6 步防止"验证集好看、现场不行"。

---

## 1. 训练输出目录里有什么

以 `dist\runs\yolo_train\detect_20261221_1950\` 为例：

| 文件/目录 | 含义 | 优先级 |
|---|---|---|
| `args.yaml` | 本次实际使用的全部参数（起点权重 `model`、`data`、`epochs`、`batch`、`imgsz`、`lr0`、`patience`、`seed`、`save_dir` 等） | 必看（先看） |
| `weights/best.pt` | 训练中 fitness 最高的权重，**推理/部署用它** | 必看 |
| `weights/last.pt` | 最后一轮（本次第 60 轮）的权重 | 备查 |
| `results.csv` | 每轮一行指标数据：loss、P、R、mAP50、mAP50-95、学习率 | 必看 |
| `results.png` | `results.csv` 各列的曲线拼图（10 张子图） | 必看 |
| `BoxF1_curve.png` | F1 随置信度变化，峰值横坐标 ≈ 推荐置信度阈值 | 部署前看 |
| `BoxP_curve.png` / `BoxR_curve.png` | Precision / Recall 随置信度变化，用于选阈值 | 部署前看 |
| `BoxPR_curve.png` | Precision-Recall 曲线，曲线下面积对应 AP | 选看 |
| `confusion_matrix.png` / `confusion_matrix_normalized.png` | 混淆矩阵（行=Predicted，列=True）；注意统计口径见 §4 | 看错误比例 |
| `labels.jpg` | 训练集标签分布（类别、框大小、位置直方图 + 样例图） | 数据 sanity |
| `train_batch*.jpg` | 训练时 Mosaic 等增强后的批次图 | 抽看 |
| `val_batch*_labels.jpg` | 验证集真值框 | 对比着看 |
| `val_batch*_pred.jpg` | 验证集预测框（最直观找漏检/误检） | 对比着看 |

注意：
- `best.pt` 按 **fitness = 0.1×mAP50 + 0.9×mAP50-95** 选取，不是 mAP50 最高的那一轮。例如本次 mAP50 最高是第 16 轮（0.939），但 fitness 最高是第 54 轮（mAP50 0.915 / mAP50-95 0.527），所以 `best.pt` 是第 54 轮。
- `results.csv` 的行数 = 实际完成的轮数；比设定 `epochs` 少说明提前停止或中断。

---

## 2. Step 1：核对 `args.yaml`

逐项确认（`Select-String -Path args.yaml -Pattern '^(model|data|epochs|batch|imgsz|lr0|lrf|patience|seed|device):'`）：

- `model`：微调起点，必须是计划的权重（如 `...detect_v3_field\weights\best.pt` 或上次训练 `best.pt`）；如果这里变成了 `yolo26n.pt` 说明起点选错。
- `data`：数据集 YAML 路径是否对应本次要训的数据；YAML 里 `nc` 与类别名是否为单类 `lantern`（历史上出现过手动框拼错类别名导致 `nc: 3` 的问题）。
- `epochs / batch / imgsz / lr0 / lrf / patience / seed`：与计划一致（本平台训练弹窗默认 epochs 60、batch 16、imgsz 640、patience 20、lr0/lrf 0.001）。
- `pretrained: true`、`mosaic`、`close_mosaic`、`max_det` 等沿用 v3 超参。
- `save_dir`：确实是本训练目录。

---

## 3. Step 2：读 `results.csv`（表格优先）

### 列含义

| 列 | 含义 | 怎么读 |
|---|---|---|
| `epoch` | 轮次（从 1 开始） | |
| `time` | 从开始累计的秒数 | 看总耗时，如 574s ≈ 9.6 分钟 |
| `train/box_loss`、`val/box_loss` | 框回归损失（定位） | 两者一起下降 = 定位越来越准；val 抬头 = 过拟合/数据不足 |
| `train/cls_loss`、`val/cls_loss` | 分类损失（是灯笼/背景） | val/cls_loss 上升而 train 下降 = 分类过拟合 |
| `train/l1_loss`、`val/l1_loss` | DFL 分布损失（新版 Ultralytics 叫 l1_loss） | 与 box_loss 趋势一致即可 |
| `metrics/precision(B)` | 精确率（预测为灯笼中对的占比） | 越高误检越少 |
| `metrics/recall(B)` | 召回率（真灯笼被检出的占比） | 越高漏检越少 |
| `metrics/mAP50(B)` | IoU=0.5 下平均精度（宽松匹配） | 看“有没有检出” |
| `metrics/mAP50-95(B)` | IoU=0.5~0.95 平均（更严） | 看“框准不准 + 整体质量”，核心指标 |
| `lr/pg0`~`pg2` | 各参数组学习率 | 训练末应衰减到接近 0 |

### 看三点

1. **best epoch 位置**：自己按 `0.1×mAP50 + 0.9×mAP50-95` 找最大轮次。
   - 出现在最后 20% 且仍在涨 → 欠训，可加 epochs 继续训；
   - 很早见顶、之后长期回落 → 过拟合（小数据或 lr 偏大），应混更多数据、降 lr0 或减轮数；
   - 中段平台、末段基本持平 → 正常。
2. **loss 趋势**：train/val 同向下降 = 健康；`val/cls_loss` 抬头 = 分类分支开始过拟合（本次 0.55→0.84 即如此）。
3. **指标组合**：mAP50-95 涨而 mAP50 平 = 框变贴合；mAP50 涨而 mAP50-95 平 = 只多检出、框不精确；precision/recall 一升一降按业务取舍（灯笼标注更在意少漏，少弃真灯笼）。

### 实例：本次 `detect_20261221_1950`

总耗时 574 秒、60 轮未触发早停（patience 20）；best epoch = 54（fitness 0.5658）。

| epoch | P | R | mAP50 | mAP50-95 | train box/cls | val box/cls |
|---|---|---|---|---|---|---|
| 1 | 0.916 | 0.916 | 0.915 | 0.469 | 1.54 / 0.557 | 1.526 / 0.543 |
| 16（mAP50 最高） | 0.928 | 0.918 | 0.939 | 0.507 | — | — |
| 54（best） | 0.900 | 0.917 | 0.915 | 0.527 | 1.314 / 0.643 | 1.333 / 0.839 |
| 60（last） | 0.901 | 0.923 | 0.915 | 0.519 | 1.298 / 0.651 | 1.366 / 0.842 |

解读：box_loss 一路下降、mAP50-95 从 0.469 涨到 0.527 → **定位越训越准**；但 val/cls_loss 从 0.54 涨到 0.84、mAP50 在第 16 轮见顶后回落到 0.915、precision 0.93→0.90 → **分类分支在一天的小数据上过拟合**。这解释了后面“新域定位提升、精度略降、旧域遗忘”。

`results.png` 是上述各列的曲线图：重点扫 `val/box_loss`、`val/cls_loss`、`metrics/mAP50(B)`、`metrics/mAP50-95(B)` 四栏确认趋势。

---

## 4. Step 3：阈值曲线与错误类型

- **`BoxF1_curve.png`**：F1 随置信度变化，峰值横坐标就是推荐部署阈值（平台里「YOLO 检测」/批量预标注的置信度可取它附近）。
- **`BoxP_curve.png` / `BoxR_curve.png`**：不同置信度下的 precision/recall。要求少误检选更高阈值，要求高召回选更低阈值。
- **`BoxPR_curve.png`**：PR 曲线形状，高召回区的 precision 跌落点说明“硬要召回会多出多少误检”。
- **`confusion_matrix.png` / `_normalized.png`**：
  - 纵轴 Predicted、横轴 True；对角线（lantern×lantern）是预测对的真灯笼；`background` 行 × `lantern` 列 = **漏检**（真灯笼判成背景）；`lantern` 行 × `background` 列 = **误检候选**（背景判成灯笼）。
  - **重要口径**：训练时验证用的置信度阈值很低（约 0.001，为了算 mAP），所以 background 列候选框数量会非常大（本次：预测对 514、真灯笼漏 9、低分候选框 3936），归一化里真灯笼列 0.98 召回 / 0.02 漏（与 R=0.917 不同的原因也是阈值口径不同）。**不要把这里的误检数当部署误检率**；选阈值看 F1/P/R 曲线，或实际抽查。
- **`val_batch*_labels.jpg` 与 `val_batch*_pred.jpg`**：真值 vs 预测逐张对比，最直观找“暗/未点亮灯笼漏检”“光晕/吸顶灯误检”。
- **`labels.jpg`**：看训练标签分布（框大小/位置）是否正常；**`train_batch*.jpg`**：看 Mosaic 增强是否把灯笼拼没了或重复过度。

---

## 5. Step 4：固定基准集对比（决定是否“提升”的关键）

训练内部验证集（数据 YAML 里的 val，按帧号末尾 20% 切分）会随每次导出的数据变化，不能跨版本比。要固定两个基准集：

| 基准集 | 路径 | 用途 |
|---|---|---|
| 旧域基准 | `D:\work\LableObjectDetection\outputs\lantern\dataset_lantern_detect_v3\data.yaml` 的 val（731 图） | 防遗忘旧场景 |
| 新域基准 | `D:\data\snapshots_mcrec\SNAP_20261106\SNAP_20261106_yolo_detect\data.yaml` 的 val（348 图 / 523 框） | 衡量新现场数据 |

已记录的基线（统一 `imgsz=640`、`workers=0`、Ultralytics 默认评估口径）：

| 模型 | 新域 val mAP50 / mAP50-95 / P / R | 旧域 val mAP50 / mAP50-95 / P / R |
|---|---|---|
| v3 = `detect_v3_field\weights\best.pt` | 0.9208 / 0.4656 / 0.9218 / 0.9011 | 0.9835 / 0.8258 / 0.9823 / 0.9726 |
| v4 = `dist\runs\yolo_train\detect_20261221_1950\weights\best.pt` | 0.9156 / 0.5271 / 0.9004 / 0.9165 | 0.9661 / 0.7758 / 0.9623 / 0.9705 |

统一评测命令（把 `<候选best.pt>` 换成待评估权重；`data` 换成上表任一 yaml）：

```powershell
D:\work\ZAJX-Mocap-Annotation\dist\data\runtime-base\py312-torch271-cu128\python.exe -c "from ultralytics import YOLO; r=YOLO(r'<候选best.pt>').val(data=r'<data.yaml>', imgsz=640, device=0, workers=0, plots=False); print('mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f' % (r.box.map50, r.box.map, r.box.mp, r.box.mr))"
```

> 如果把评测写成 `.py` 脚本文件：Windows 上 DataLoader 子进程会重新执行主模块，**必须**把逻辑放进 `if __name__ == "__main__":`，否则会卡住/反复启动；或者设置 `workers=0`。

判定门槛（建议）：

| 检查项 | 通过标准 | 本次 v4 |
|---|---|---|
| 新域 val mAP50-95 | ≥ 当前线上模型（要有提升） | 0.466 → 0.527（+6.2 点）✅ |
| 新域 val mAP50 | ≥ 当前线上 × 0.99（噪声内持平） | 0.921 → 0.916（−0.5 点）✅ |
| 新域 val recall | 不大幅下降 | 0.901 → 0.917 ✅（precision −2.1 点轻微退） |
| 旧域 val mAP50 / mAP50-95 | ≥ 当前线上 × 0.97 / 0.95 | 0.966 / 0.776 vs 0.984 / 0.826 ❌（遗忘超线） |
| 部署侧抽查 | 新一天预标注误检/漏检可接受 | 待做 |

注意：
- 同一份数据的 val 分数会偏高（尤其 v4 的训练帧和 val 帧来自同一天），**跨版本对比必须用同一固定基准集**；最终泛化能力用“完全没参与训练的一整天”人工抽查衡量。
- 样本量小时 mAP 波动 ±1~2 点是噪声，别为 0.5 点差异反复调参。
- 导出验证集按帧号切分（非随机按图），避免同帧相邻相机/相邻帧泄漏；不要手工把训练帧混进 val。

---

## 6. Step 5：部署侧确认

1. 将候选 `best.pt` 设为 YOLO 检测本地权重：训练弹窗成功后点「设为 YOLO 检测权重」，或「模型配置 → YOLO11s 检测 → 选择本地权重…」。
2. 打开一个**未参与训练**的会话（如 `SNAP_20261107`），对少量帧运行「YOLO 检测」/批量预标注，人工核对：
   - 误检：光晕、吸顶灯、反光是否还被报成灯笼；
   - 漏检：暗的环境/遮挡/未点亮灯笼是否能检出；
   - 框贴合度：框是否比旧模型更贴。
3. 按 §4 的 F1/PR 曲线选好 YOLO 置信度阈值（模型配置里的 YOLO 置信度阈值）。

---

## 7. Step 6：记录模板

每次训练在记录表追加一行（可另开 Markdown/Excel；建议同时记训练目录以溯源）：

| 版本 | 日期 | 训练目录 | 起点权重 | 数据集 | epochs/实际 | best epoch | 新域 mAP50 / mAP50-95 | 旧域 mAP50 / mAP50-95 | 上线 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| v3 | — | `models/.../detect_v3_field` | v2 best | dataset_v3 | 60 | — | 0.9208 / 0.4656 | 0.9835 / 0.8258 | 曾上线 | 基线 |
| v4 | 2026-12-21 | `dist\runs\yolo_train\detect_20261221_1950` | v3 best | SNAP_20261106 (1672/348) | 60 / 60 | 54 | 0.9156 / 0.5271 | 0.9661 / 0.7758 | 备选 | 新域定位 +6.2 点；旧域遗忘超线，下版需混旧数据回放 + 降 lr0 |

**通过判定口诀**：

```
args.yaml 对 → results.csv 里 best epoch/loss 趋势正常 → 新域基准不降反升
→ 旧域基准无超线遗忘 → 新一天抽查漏检/误检可接受 → 才设为线上权重
```

---

## 8. 常见误判 / 坑

1. **只看 mAP50**：mAP50 高不代表框准；看 mAP50-95，并注意 `best.pt` 是 fitness（mAP50-95 权重 0.9）选出来的。
2. **用训练时的混淆矩阵当部署误检率**：它是在极低置信度下统计的（为了 mAP），background 列数字会失真。
3. **拿自己的 val 跟自己比**：每次导出数据集变化后 val 图不同，必须固定用 §5 的两个基准集跨版本对比。
4. **val 泄漏**：验证集要按帧/按天切分，且不能把训练用过的帧再当新域基准。
5. **只看新域、忘了旧域**：小数据微调极易把旧场景能力训丢（本次 v4 旧域 −5 点 mAP50-95）。下一版训练建议把 `dataset_lantern_detect_v3` 混入回放，并把 lr0 降到 ~0.0005、epochs 30~40。
6. **val/cls_loss 抬头但 mAP 还行就不管**：这是过拟合前兆，后续继续训只会精度更低。
7. **训练半路中断**：`results.csv` 行数少于 `epochs`、`weights/best.pt` 时间过旧，说明没跑完；看弹窗日志/结果文件确认。
8. **数据类别/路径坑**：YAML 里类别名拼写（`lantern` 不是 `latern`/`0`）、`nc` 与标签一致；手动新增框的类别名写错会导出成多类，把单类模型训坏。
9. **Windows 脚本评测卡住**：`val()` 默认 `workers=8`，未加 `if __name__ == "__main__":` 的脚本会被子进程重复执行而卡死；用 `-c` 内联命令或 `workers=0`。
10. **只看训练目录不设权重**：评估通过后记得在「模型配置」里真正切换本地权重，否则平台预标注/预审仍在用旧模型。
