# Jetson Nano 拼图装置

这是根据 2026 年全国大学生电子设计竞赛赛区赛（TI 杯）E 题与
`JETSON_NANO_PUZZLE_SYSTEM_DESIGN.md` 实现的 Jetson Nano 本机工程。

项目介绍网站：<https://ling99ll.github.io/2026TI_CUP_E/>

## 项目效果

![Jetson Nano 拼图装置运行效果](docs/images/puzzle-system-demo.png)

上图展示了不同碎片数量与形状下的视觉识别、抓取点、旋转角度和搬运路径规划效果。

## 赛题资料

- [E 题：拼图装置（PDF）](docs/E题_拼图装置.pdf)

工程提供：

- 三种任务模式：固定四片、未知纯白几何、扑克牌纹理。
- USB/V4L2 摄像头单采集源与浏览器 MJPEG 实时预览。
- 横向黑色 A4 手动四角标定、左侧源区/右侧目标区、多边形轮廓、抓取点和路径叠加。
- 动态 1–4 片几何搜索与固定四片模板匹配。
- 120 秒计时与超时告警、计划步骤、运行记录和安全停止。
- 串口 PZ2 v3 原子动作协议与仿真执行后端。
- Jetson systemd 服务与 GNOME 桌面快捷方式。

## 运行

部署后服务地址：

```text
http://127.0.0.1:8080
```

桌面双击“拼图装置”即可打开控制界面。
服务默认仅监听 Jetson 本机回环地址，避免控制接口暴露到局域网。

## 安全边界

没有有效标定时，程序不会向真实机构发送可执行动作。仓库配置当前使用外置
CH340 USB 串口，Linux 设备为 `/dev/ttyUSB0`，不使用 Jetson J41，也不使用
STM32 的 USART3 调试文本串口。脱机调试时应通过独立配置覆盖将
`motion.mode` 改为 `simulation`，不要拔掉串口后直接启动真实执行。

摄像头通过 `camera.flip_horizontal` 在采集入口纠正水平镜像。翻转会同时作用于
网页预览和视觉坐标；更改此选项后必须重新采集空背景并重新完成机械标定。

## 机械坐标与 PZ2 v3 协议

视觉规划和实时叠加继续使用纸框左上角为原点的 `(U, V)`：U 沿 A4 长边向右，
V 沿 A4 短边向下。只在 `MotionLink` 边界转换为下位机坐标：蓝色标定框右上角
为 `(X=0, Y=0)`，X 沿短边向下，Y 沿长边向左。A4 长边为 297 mm，因此：

```text
X = V
Y = 297 - U
```

机械回零后的当前位置是 `(X=23.5 mm, Y=60.0 mm)`。这是当前位置和任务结束后的
回程目标，不是坐标偏置；源点和目标点均直接发送上述绝对坐标，绝不再加
`(23.5, 60.0)`。现有 X 机构的实测有效行程约 177.5 mm；按绝对纸面坐标并保留
0.5 mm 安全余量后，配置软限位为 `X_MAX=179.0 mm`、`Y_MAX=297.0 mm`。
网页动作序列优先显示 `source_board_mm` / `target_board_mm`，同时保留原始
`source_mm` / `target_mm` 给视觉规划和渲染使用。

所有串口帧格式均为 `$PZ2,TYPE,field...*CRC16\r\n`，CRC 使用
CRC-16/CCITT-FALSE。连接时必须完成 `HELLO,3` / `ACK,HELLO,3` 严格握手，
随后发送 `CAPS` 并严格核对 `ACK,CAPS,ACTUATION`，最后还必须在配置的握手时限内
（当前为 30 秒，以容纳下位机上电回零）
收到新鲜的 `HEARTBEAT,uptime_ms,READY,...`。当前配置要求控制器能力为
`ACTUATION`；返回其他能力、能力应答超时、版本或状态不匹配、心跳过期
都会令 `protocol_ready=false`、`ready=false`，禁止上传计划和执行运动。控制器
返回的实际能力同时公开在状态接口的 `controller_capability` 字段。一次任务先
完整上传，再由下位机连续执行；不再发送旧的 `STEP` 或 `END`：

```text
上位机 -> ORIGIN,home_x,home_y,x_max,y_max
下位机 -> ACK,ORIGIN,home_x,home_y

上位机 -> PLAN,plan_id,mode,piece_count,action_count
下位机 -> ACK,PLAN,plan_id

上位机 -> ACTION,plan_id,seq,piece_id,op,value
下位机 -> ACK,ACTION,plan_id,seq
          # 每条 ACTION 上传后都必须收到匹配 ACK 才上传下一条

上位机 -> COMMIT,plan_id,action_count
下位机 -> ACK,COMMIT,plan_id,action_count

上位机 -> KEEPALIVE,plan_id             # COMMIT 后每 400 ms
下位机 -> ACK,KEEPALIVE,plan_id          # 专用路由，不进入命令 ACK 队列

下位机 -> ACTION_DONE,plan_id,seq,piece_id,op
          # 上位机严格按 seq、piece_id、op 核对
```

每块碎片固定为 8 个原子动作，X 和 Y 始终分开执行：

```text
MOVE_X_ABS(source_x)
MOVE_Y_ABS(source_y)
PICK(-)
ROTATE_REL(rotation_degrees)
MOVE_X_ABS(target_x)
MOVE_Y_ABS(target_y)
PLACE(-)
ROTATE_ABS(0)
```

`PICK` 和 `PLACE` 没有数值参数，协议 `value` 字段固定发送 `-`。`PLACE` 已经
释放碎片，因此紧随其后的 `ROTATE_ABS(0)` 使用保留的 `piece_id=0`，但仍保留
所属 step 供上位机显示进度。全部碎片之后追加 `MOVE_X_ABS(23.5)`、
`MOVE_Y_ABS(60.0)` 两个回程动作，这两个 HOME 轴移动同样使用 `piece_id=0`。
除此以外，碎片搬运原子动作必须使用真实碎片编号。
每个 `PLACE` 的 `ACTION_DONE` 之后，下位机再发送
`PLACE_DONE,plan_id,seq,piece_id` 并暂停。当前最终配置关闭逐片视觉复检，
上位机收到匹配事件后发送 `CONTINUE,plan_id,seq`，且必须收到
`ACK,CONTINUE,plan_id,seq`；代码仍保留可选的复检与超差停止能力。所有原子动作完成后，下位机发送
`DONE,plan_id,piece_count`。`KEEPALIVE` 只在 COMMIT 成功后至 DONE、失败或 STOP
之间发送；1.2 秒未收到匹配 ACK 会安全停止，发送间隔被强制限制为不超过
500 ms，以配合下位机 1.5 秒通信看门狗。DONE 后收到新的 READY 心跳即可开始
下一轮。心跳不会满足普通命令等待，KEEPALIVE ACK 也不会进入普通命令队列；
字段不匹配的执行事件、下位机 `ERROR` 或限位事件都会触发协议错误和安全停止。

所有串口 `write + flush` 共用独立 TX 锁，因此 KEEPALIVE、STOP 与动作上传帧不会
发生字节交错。服务关闭时只有计划处于上传或执行阶段才发送 STOP；空闲 READY
或已完成 DONE 状态下的正常服务重启只关闭串口，不会把下位机锁进 ESTOP。

## 视觉识别参数

- 摄像头保持 `1280 × 720` 采集，视觉分析缩放为 `560 × 315`。该尺寸在当前
  视场下可稳定保留四块碎片轮廓，同时明显降低 Jetson Nano 的处理负载。
- 运行前通过本机控制台按左上、右上、右下、左下顺序手动标定 A4 四角；程序校验
  A4 比例、方向、凸性、面积和黑色覆盖率，并将标定结果持久化。这样可避免外围
  黑色线缆或支架干扰纸框定位。
- 当前黑色 A4 使用 `non_paper_color` 分割：以灰度 105 为黑纸阈值，反相提取
  非黑碎片，并各执行一次 `3 × 3` 开、闭运算；随后按 SOURCE 区域、面积、
  顶点数和边界接触情况过滤连通域。
- 稳定检测继续要求连续 10 帧、质心变化不超过 1 mm、角度变化不超过 2° 且
  顶点数一致；抓取点允许 3 mm 的距离变换等价点跳动，轮廓面积允许 6.5%
  的阈值噪声，避免静止碎片被误判为移动。
- 规划不再直接使用稳定计数到达时的最后一帧，而是对最近 10 帧执行时域中值
  融合，再重新提取纸框、碎片顶点和抓取点，最后只生成一次全局搬运方案。
- 代码保留逐片与最终视觉复检能力；当前比赛最终配置中 `step_enabled` 与
  `final_enabled` 均为 `false`，完成判定以严格匹配的串口执行事件为准。
- 横屏布局中 SOURCE 外边距为 2 mm，距离中间红线 1.5 mm；TARGET 距离红线
  1.5 mm。当前任务 01 的目标旋转配置为 270°，任务 02/03 为 90°；任务 01 的
  `100 × 60 mm` 模板最终在右侧显示为竖向 `60 × 100 mm`，未知矩形也保持
  长边竖向。
- 任务 02/03 的未知矩形搜索固定面积最大碎片作为锚点，使用接缝端点角度和
  矩形约束安排搜索顺序；支持一条长接缝被最多 3 块其余碎片分段拼接。缺口
  超过 8% 或综合分数不合格的方案不会执行，而是返回稳定检测阶段重新采样。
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
