# 骨架定义（Skeleton Schema）

MCRec 的 2D 骨架默认使用 COCO-17 顺序（`coco17.json`）。校对工作台和后续导出都通过这里的 JSON 定义读取关节名称、颜色和连线，不把 17 点写死在代码里。

## 添加自定义骨架

1. 复制 `coco17.json` 为模板，修改 `id`、`name`、`keypoints` 和 `edges`。
2. 在「MCRec 校对」窗口点击「导入骨架」，选择该 JSON；也可以直接放到 `runs/skeletons/<任意文件名>.json` 后重启。
3. 在窗口顶部「骨架」下拉框选择新定义。若新定义的关节数多于原始检测点数，多出的关节显示为「缺失」，选中目标后可在右下角选择关节并点击「在图中放置」补点。

用户目录中与内置定义同 `id` 的文件会覆盖内置定义；`MCRec` 原始数据始终只读。

## 字段

```json
{
  "schema_version": 1,
  "id": "coco17_plus_hands",
  "name": "COCO-17 + 双手",
  "description": "可选说明",
  "keypoints": [
    {"name": "nose", "display_name": "鼻", "color": "#FF4D4F"}
  ],
  "edges": [[0, 1]]
}
```

- `id`：唯一标识，只用字母、数字、下划线、点和短横线。
- `name`：界面显示名称。
- `keypoints`：按顺序定义关节，索引即关键点下标；`name` 建议使用英文标识，`display_name` 可写中文，`color` 为 `#RRGGBB`。
- `edges`：连线两端的关节下标；越界或自连的边会被忽略。
- 关节数由 `keypoints` 长度决定，可大于或小于 17。多于原始检测的关节需要人工补点，少于原始检测时多余点仍会保留显示，名称为「关节 N」。
- 3D 骨架 `skeletons_3d` 使用 22 关节，额外 5 个关节的名称尚未定义，当前不映射到该 2D 骨架定义。
