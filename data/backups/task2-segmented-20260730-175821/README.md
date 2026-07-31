# Jetson Nano 拼图装置

这是根据 2026 年全国大学生电子设计竞赛江苏赛区 E 题与
`JETSON_NANO_PUZZLE_SYSTEM_DESIGN.md` 实现的 Jetson Nano 本机工程。

工程提供：

- 三种任务模式：固定四片、未知纯白几何、扑克牌纹理。
- USB/V4L2 摄像头单采集源与浏览器 MJPEG 实时预览。
- 横向黑色 A4 工作区检测、左侧源区/右侧目标区、多边形轮廓、抓取点和路径叠加。
- 动态 1–4 片几何搜索与固定四片模板匹配。
- 120 秒状态机、计划步骤、运行记录和安全停止。
- 串口 V2 帧与仿真执行后端。当前默认仿真，未连接 STM32 时不会驱动机械。
- Jetson systemd 服务与 GNOME 桌面快捷方式。

## 运行

部署后服务地址：

```text
http://127.0.0.1:8080
```

桌面双击“拼图装置”即可打开控制界面。
服务默认仅监听 Jetson 本机回环地址，避免控制接口暴露到局域网。

## 安全边界

默认 `motion.mode: simulation`。连接并验证 STM32、限位、急停、坐标标定和
CRC 协议后，才可将其改成 `serial`。没有有效标定时，程序不会向真实机构发送
可执行动作。

正式下位机接口固定为 Jetson Nano J41：物理 Pin 8（TX）接下位机 RX，
物理 Pin 10（RX）接下位机 TX，物理 Pin 6 接公共地；Linux 设备为
`/dev/ttyTHS1`，电平必须为 3.3 V TTL。当前仍保持仿真模式。

摄像头通过 `camera.flip_horizontal` 在采集入口纠正水平镜像。翻转会同时作用于
网页预览和视觉坐标；更改此选项后必须重新采集空背景并重新完成机械标定。

## 视觉识别参数

- 摄像头保持 `1280 × 720` 采集，视觉分析缩放为 `560 × 315`。该尺寸在当前
  视场下可稳定保留四块碎片轮廓，同时明显降低 Jetson Nano 的处理负载。
- 黑色 A4 使用暗区、A4 宽高比、矩形度和中心位置联合筛选；连续 5 帧确认后
  锁定四角。外围黑色线缆或支架出现时继续使用已验证的纸框，连续验证失败后才
  重新搜索。
- 固定四片和纯白几何模式参考 K230 方案，使用灰度高亮阈值
  `piece_white_min: 155`，仅执行一次 `3 × 3` 开运算，不做大核闭运算，避免
  相邻碎片粘连。
- 横屏布局中 SOURCE 外边距为 2 mm，距离中间红线 1.5 mm；TARGET 距离红线
  1.5 mm。任务 01 的 `100 × 60 mm` 模板整体顺时针旋转 90°，最终在右侧显示
  为竖向 `60 × 100 mm`。
- 调试接口 `/api/v1/debug/raw.jpg`、`/api/v1/debug/mask.jpg` 和
  `/api/v1/snapshot.jpg` 分别输出分析原图、白片掩膜和标注结果；接口仅可从
  Jetson 本机访问。

## 工程结构

```text
jetson_puzzle/
├── main.py
├── config.yaml
├── puzzle/
│   ├── camera.py
│   ├── config.py
│   ├── controller.py
│   ├── geometry.py
│   ├── motion.py
│   ├── vision.py
│   └── web.py
├── web/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── scripts/
├── deploy/
└── tests/
```

## 快捷键

- `1`：固定四片
- `2`：未知纯白
- `3`：扑克牌纹理
- `Space`：开始
- `Esc`：安全停止
