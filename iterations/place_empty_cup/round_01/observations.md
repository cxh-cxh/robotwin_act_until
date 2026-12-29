# Round 01：抓取通过，放置下降被中止

- 运行：`iter01_coarse_head_seed1`，RoboTwin seed `200000`，右臂；头相机、200 ms 仿真延迟。
- 结果：`task_success=false`，`error=null`，7 个阶段，仿真用时 **9.08 s**。墙钟起止时间含 READY 等待，不能当人工试验耗时。[运行元数据](meta.json) · [原始遥测](telemetry.json)
- 运行前核对的远端策略和本地冻结快照 SHA-256 一致，见 [round.json](round.json)。

| 阶段 | 实际结果 | 证据 |
|---|---|---|
| 粗定位 | 头相机 `cup` 0.686 / `coaster` 0.584，框与画面一致；杯垫锚点 XY 约 `(0.0433, 0.0229)` m。 | [杯子检测](perception/001_head_camera.png) · [杯垫检测](perception/002_head_camera.png) |
| 抓取与抬升 | 下降收到 Complete，随后抓取；`verify_lift` 也收到 Complete，画面可见杯子离桌。抓取送达后的制动过冲为 0.107 mm。 | [抓取下降](keyframes/phase_02_descend_to_grasp.png) · [抬升检查](keyframes/phase_05_verify_lift.png) |
| 搬运 | `carry_to_destination` 返回 `complete`；实际末端 XY 约 `(0.0792, 0.0243)` m，距程序请求的杯垫锚点 **36.0 mm**。搬运结束时，头相机已可见杯子偏在杯垫右侧。 | [搬运结束画面](keyframes/phase_06_carry_to_destination.png) · 遥测第 6 段 `summary.final_pose` |
| 放置下降 | 8.840 s 采样得到 Abort，9.040 s 送达、9.080 s 停稳；采样到送达的末端位移约 0.31 mm，送达后的制动过冲 **0.051 mm**。停稳时末端 XY 仍偏 **34.2 mm**；程序未执行释放。 | [放置下降](keyframes/phase_07_descend_to_place.png) · 遥测第 7 段 |

**下一轮优先验证搬运到位。** 同 seed、同感知与 monitor 下，保留已通过的抓取/抬升；在下降前用 `ctx.get_ee_pose()` 核对请求与实际 XY 是否一致，验证一次有限的对齐修正是否缩小误差。用修正后的 EE 偏差和画面中杯子相对杯垫的位置共同判断，避免把粗锚点、末端参考点或杯子相对夹爪偏移混为一谈。

**证据边界。** 本轮足够支持这项局部改动。Abort 发生前已经有厘米级横向偏差，实测延迟期间位移和刹车过冲是亚毫米级。原始 [human_feedback.md](human_feedback.md) 未填写，不能归因到具体键意图、滑脱或接触；单视角也不能确认接触。两次动作有独立的触发采样、送达与停稳帧；检查或开环搬运中的 `fallback frame` 不作为触发证据。遥测记录了动作和判定，未记录 GUI 实时时钟刷新率与人工等待时长。这轮不能用于证明“迭代更快”。
