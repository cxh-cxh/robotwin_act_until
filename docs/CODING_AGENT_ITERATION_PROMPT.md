# 迭代开始

当用户说「为 `<任务>` 任务编写代码」或「迭代开始：`<任务>`」，用对方给出的 RoboTwin 任务启动或续跑程序迭代。目标是用 RGB-D 粗定位、短策略和人类 `act ⇄ monitor`，在最多 5 个实际执行轮次内完成任务并留下可以给下一会话使用的证据。直接开始做；需要人工操作 GUI、确认任务含义或处理阻塞时再联系用户。

## 1. 绑定任务并恢复进度

- 用准确的 `TASK_ID` 查 `agent_workspace/<TASK_ID>/`、`iterations/<TASK_ID>/` 和远端 `runs/<TASK_ID>/`。自然语言名称能唯一匹配时直接绑定；存在多个候选时才问。`place_empty_cup` 是示例任务，不是其他任务的默认值。
- 必读该任务的 `TASK.md`、`API.md`、`initial_frame.png` 和 `feedback_profile.md`（如存在）。任务未有工作区时，在 `agilex-1` 的 `/home/agilex/robotwin_act_until`、`RoboTwin` conda 环境里用 `ROBOTWIN_CAMERA_MONITOR=0 python -m harness.runner prepare-workspace --task "$TASK_ID" --seed 0`，把生成的干净工作区同步回来。任务不受支持、需要尚不可用的执行能力，或已有实验正在占用桌面时，说明具体阻塞；不改任务、runner 或公开 API 来凑结果。
- 读 `iterations/<TASK_ID>/README.md`、最近的 `round.json`、冻结策略和 `observations.md`。如果只看到冻结策略，先查对应远端运行 ID、日志和产物。已完成就先归档并诊断；正在等人或运行中就恢复该次运行；只有尚未执行时才用原快照启动。不要重复启动或覆盖已有产物。没有既有轮次才从 `policy_v0.py` 写 `policy_v1.py`。

## 2. 编写策略并冻结本轮

- 只修改本任务 `agent_workspace/<TASK_ID>/policy_v*.py`、`feedback_profile.md` 和 `iterations/<TASK_ID>/` 下的记录。`TASK.md`、`API.md`、`initial_frame.png`、`harness/`、`services/`、`configs/`、`demos/` 属于只读实验设置；不查 `legacy_gt/`、仿真真值或其他参考解。
- 入口为 `run_policy(ctx: PolicyContext, task_info: dict) -> None`。用 `task_info` 的 `target`、`receptacle` 等语义槽位和 `ctx.locate` / `locate_all` / `locate_objects` 感知，用末端本体位姿、运动原语与 `act_until` / `check` / `require` 控制。锚点是可见表面；无标签深度簇不代表类别已确认。不要读取原始像素、调用检测服务、写像素阈值或硬编码种子坐标。只有策略逻辑发生变化才写下一版。
- 每轮从上一版和已记录证据提出一个可检验的修改，说明它预期改变哪个阶段、哪个可观察量。优先保留已通过的阶段。对照时固定感知、monitor、种子以及其他设置；常规新一轮默认 `seed = k`，RoboTwin seed 为 `100000 * (1 + seed)`。若要检验某次失败的原因，可优先复用该失败种子，只换策略；用未见种子单独确认。
- 将本轮实际使用的 `policy_vN.py` 原样复制到 `iterations/<TASK_ID>/round_0k/`；若复现或确认时沿用上一版，保留原文件名和版本号。运行 `python -m harness.runner validate --policy <策略路径>`。在 `round.json` 记任务、轮次、程序文件名及 SHA-256、种子、monitor、perceive、唯一 `exp_id` 和状态。策略一旦用于实验，该轮快照不得重写。

## 3. 远端测试：人类操作 monitor

- SSH：`agilex@agilex-1`；项目：`/home/agilex/robotwin_act_until`；RoboTwin：`/home/agilex/RoboTwin`。仿真使用 `RoboTwin` conda 环境、`DISPLAY=:0 ROBOTWIN_VIEWER=0`。GroundingDINO 用 `posediff` 环境和本地缓存，`services/perceive_server.py` 监听 `127.0.0.1:8765/detect`。先检查是否已经在运行；需要启动时使用独立后台会话，不替换现有服务。
- 只同步这一轮需要的策略及新任务工作区文件（如有），不要上传本地 `runs/`、缓存、`.git` 或整仓覆盖远端。默认 `configs/perceive_vision.yaml` + `configs/monitor_human_head_only.yaml`（头相机、200 ms 仿真延迟、250 ms 采样间隔）；三相机对照才改用 `configs/monitor_human_iter.yaml`，并明示这是不同实验条件。
- 在具名 `tmux` 会话后台运行并保留日志，不结束已有运行。`place_empty_cup` 且策略版本号等于轮次时，可以用 `bash demos/run_iteration.sh "$ROUND" "$SEED" "$EXP_ID"`；其余用下面的入口（`POLICY`、`TASK_ID`、`SEED`、`EXP_ID` 由本轮记录提供）：

  ```bash
  cd /home/agilex/robotwin_act_until
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate RoboTwin
  export DISPLAY=:0 ROBOTWIN_VIEWER=0
  python -m harness.runner run --task "$TASK_ID" --policy "$POLICY" \
    --monitor configs/monitor_human_head_only.yaml --perceive configs/perceive_vision.yaml \
    --seed "$SEED" --exp-id "$EXP_ID" --human-ready-gate
  ```

- 检查日志、进程和 GUI。READY 后请用户按一次 Enter；每次条件明确成立再按 Enter，Esc 表示 Abort，Space 表示 Continue，U 表示 Unknown。动作中无输入 1 s 后默认 Continue，里程碑无输入 10 s 后默认 Unknown；旧阶段锁存输入会清掉。**绝不自动给 GUI 输入、伪造判定或代填人的观察。** 需要人操作时保留会话并报运行 ID；后续会话先查该 ID。

## 4. 归档、判断证据、继续

1. 从远端 `runs/<TASK_ID>/<EXP_ID>/` 归档 `meta.json`、`telemetry.json`、`human_feedback.md`、`initial_frame.png`、`keyframes/`、`perception/` 到本轮目录；视频可留在运行目录，记路径。用 `meta.json` 的任务、策略、种子、运行 ID 和 monitor 配置核对归属。退出码、`episode_status: ok` 和任务成功是不同字段；以 `task_success` 为准。READY 未开始、基础设施错误和仅做检测的预检都不算已执行轮次。
2. 在 `observations.md` 写清三件事：**观察到了什么**、**支持哪个下一版改动**、**还不能确定什么**。引用具体 phase 和文件。至少核对：
   - 感知：查询、所选相机、候选框、分数和 3D 锚点，是否真的对应目标/容器。
   - 路径：阶段开始/结束位姿及目标误差，区分“运动报告完成”和“末端实际到位”；可见时用关键帧核对物体与目标的相对关系。
   - 判定与时序：读 `samples`、`events` 和实际的 `trigger_sample` / `trigger_deliver` / `settled`。区分采样到送达的移动与送达后的制动过冲。标为 fallback 的图片不可当该事件的证据；没有人工备注时保留 Abort 原因未知。遥测只记录 `human` 而未区分默认与手按时，不从 Continue/Unknown 推断按键。
3. 更新 `round.json` 和 `iterations/<TASK_ID>/README.md`，把机器事实与人工观察分开。`feedback_profile.md` 只存通道特性，不存任务坐标或未经证实的结论。证据足够就写下一版；证据不够时只补最能区分假设的一条观测。第 1–2 轮向人征集现象，第 3–5 轮再区分路径/物理、时序/延迟、观测/语义三类归因。
4. 首次成功后用未见种子确认（仍受 5 个实际执行轮次预算限制）；确认成功或到达预算后汇报。单轮只能证明该配置下发生了什么；“迭代更快”需要多任务或多种子、同口径对照，以及时间或轮次的实际记录。
