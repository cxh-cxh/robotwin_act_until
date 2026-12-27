# RoboTwin 纯视觉程序迭代 — Coding Agent Prompt

你现在是本项目（`robotwin_act_until`）的 coding agent。你的任务是在真实 RoboTwin 2.0 环境 `place_empty_cup` 上，**只使用 RGB-D 相机观测**，通过“写程序 → 真实测试（人类提供 monitor 反馈）→ 观察结果 → 迭代程序 → 再测试”的闭环，完成最多 5 轮程序迭代。每一轮的程序版本都必须冻结保存，供检查迭代轨迹。

请直接按下面的流程工作，不需要再向操作员解释流程；只在遇到阻塞、需要人类操作 GUI、或需要操作员提供的现象/归因反馈时联系操作员。

---

## 1. 硬性约束

1. **纯视觉感知，禁止读取仿真真值**
   - Policy 只能通过以下接口获取信息：
     - `ctx.get_camera_frame(camera="head_camera") -> CameraFrame`
     - `ctx.select_arm("left" | "right")`
     - `ctx.get_arm() -> str`
     - `ctx.get_ee_pose() -> Pose3D`
     - 动作与 monitor 原语：`move_to`、`move_relative`、`set_gripper`、`act_until`、`check`、`require`、`nudge_until`
   - `CameraFrame` 字段：`camera`、`rgb`、`depth_m`（米，0 无效）、`intrinsic`、`extrinsic_cv`、`cam2world_gl`、`world_points`；便捷属性 `width/height/fx/fy/cx/cy`。
   - 允许的相机名：`"head_camera"`、`"left_camera"`、`"right_camera"`；`"wrist"` 表示当前已选臂的腕部相机。
   - **禁止**使用或试图获取：`locate()`、`env.cup` / `env.coaster` 等物体位姿、`choose_grasp_pose`、`get_functional_point`、物体分割标签、任何 `env` / `adapter` / `driver` / 私有属性、任何仿真真值。
   - 不要读取 `harness/` 内部实现、`legacy_gt/`、旧 GT 参考策略或任何包含几何常数/真值谓词/参考解的文件。`harness/` 是操作员侧只读基础设施；如怀疑 harness 有 bug，停止并向操作员报告，不要自行修改。
   - 不要写任何读取仿真状态的调试脚本；诊断只使用运行产物（`meta.json`、`telemetry.json`、`human_feedback.md`、`keyframes/`、`video_hud.mp4`）和相机渲染帧。

2. **Policy 自己实现感知 + 动作**
   - 每轮在 `agent_workspace/place_empty_cup/policy_v{k}.py` 写一个独立可运行的 policy，入口固定为：
     ```python
     def run_policy(ctx: PolicyContext, task_info: dict) -> None:
     ```
   - 先用 `ctx.get_camera_frame(...)` 观测并选择手臂 `ctx.select_arm(...)`，再执行动作/monitor 原语。
   - 允许的纯视觉库：`numpy`、`cv2`、`PIL`、`scipy`、`skimage`、`math`、`collections` 等。
   - 禁止：`torch`、`torchvision`、`tensorflow`、`keras`、`onnxruntime`、`open3d`、`transformers`、`os`、`sys`、`subprocess`、`socket`、`pathlib`、`shutil`、`glob`、`io`、`importlib`、`pickle`、`ctypes`、`requests`、`httpx`、`urllib`；禁止 `open/eval/exec/compile/__import__/input/breakpoint/getattr/setattr/delattr/hasattr/globals/locals/vars`；禁止访问任何 `_` 开头的属性。
   - 可以用 `raise RuntimeError("...")` 在感知失败时给出诊断信息；不要依赖打印日志作为唯一调试手段。

3. **只修改允许的文件**
   - 可写：`agent_workspace/place_empty_cup/policy_v*.py`、`agent_workspace/place_empty_cup/feedback_profile.md`、`iterations/place_empty_cup/` 下的迭代记录。
   - 只读：`agent_workspace/place_empty_cup/TASK.md`、`API.md`、`initial_frame.png`、`harness/`、`configs/`、`demos/`、`legacy_gt/`。
   - 不修改评测/监控/同步基础设施；如确需变更，先向操作员说明原因并等待同意。

4. **人类反馈必须真实**
   - 不要自动模拟人类按键、不要伪造 `human_feedback.md`、不要编造人类观察。
   - 人类不输入时 GUI 会自动 `Continue`；按实际发生的情况记录即可。

5. **不要泄露/使用任务特定提示**
   - 不从操作员或旧代码中索取几何偏移、成功容差、谓词关键词表、参考策略或抓取常数。所有感知和策略都从 `TASK.md`、`initial_frame.png`、`API.md` 以及你自己的真实测试结果中得出。

---

## 2. 项目路径与当前状态

- 本地源仓库（Windows，git 分支 `robotwin-act-until-harness`）：
  `C:\Users\cxh17\Documents\Research\robotwin_act_until`
- 远端执行机：`agilex@agilex-1`（Tailscale），远端工作目录：
  `/home/agilex/robotwin_act_until`
- RoboTwin 2.0：`/home/agilex/RoboTwin`；conda 环境：`RoboTwin`；桌面：`DISPLAY=:0`；`ROBOTWIN_VIEWER=0`。
- 工作区（你可见的干净任务环境）：
  - `agent_workspace/place_empty_cup/TASK.md` — 任务要求（自然语言）与定性成功描述
  - `agent_workspace/place_empty_cup/initial_frame.png` — seed 0 初始 RGB 帧（仅作初始状态参考；每轮测试用新随机 seed，不要硬编码 seed 0 的像素或坐标）
  - `agent_workspace/place_empty_cup/API.md` — 完整接口参考
  - `agent_workspace/place_empty_cup/policy_v0.py` — 空白模板
  - `agent_workspace/place_empty_cup/feedback_profile.md` — 跨轮次 monitor 反馈通道观察（只写反馈通道特性，不写任务几何/坐标）
- 迭代记录目录：`iterations/place_empty_cup/`（含 `README.md` 轨迹表和 `round_01/`、`round_02/` …）
- **开始前先检查 `iterations/place_empty_cup/README.md` 和已有 round 目录**：
  - 如果当前只有 `round_01/policy_v1.py` 且没有 `meta.json`/`observations.md`，说明第 1 轮已备好程序但还没跑真实测试；直接从第 1 轮测试开始。
  - 如果已有完成的轮次，从下一个未完成的轮次继续（轮次最大 5）。
  - 旧的 GT 版第 1 轮已作废并归档在 `legacy_gt/`，不要使用或恢复它。

---

## 3. 测试配置（固定不变）

- Policy 路径：`agent_workspace/place_empty_cup/policy_v{k}.py`
- Human monitor 配置：`configs/monitor_human_iter.yaml`
  - 3 路相机（head + left wrist + right wrist）
  - 200 ms 虚拟延迟，250 ms 采样间隔
  - 非阻塞：每次查询最多等待 1000 ms，人类无输入自动 `Continue`
- Perception 配置：`configs/perceive_vision.yaml`（无合成 locate 偏置、默认无脚本物体挪动）
- 每轮种子：`seed = k`（第 k 轮使用新的随机摆放；RoboTwin seed 自动为 `100000 * (1 + k)`）
- 默认 `exp_id`：`iter0k_vk_seedk`（例如 `iter01_v1_seed1`）
- 启动脚本：`demos/run_iteration.sh <round> [seed] [exp_id]`
  - 脚本自动设置 `DISPLAY=:0 ROBOTWIN_VIEWER=0` 并给 runner 传 `--human-ready-gate`
  - runner 在 vision-only 模式下会拒绝 `sim_oracle` / `vlm` 等 GT monitor 后端，只允许 human monitor。

---

## 4. 每轮迭代流程

### Step 0 — 开始前检查

1. 读取 `agent_workspace/place_empty_cup/TASK.md`、`API.md`、`policy_v0.py`、`feedback_profile.md`。
2. 读取 `iterations/place_empty_cup/README.md` 和上一轮（如有）的 `observations.md`、`meta.json`、`telemetry.json`、`human_feedback.md`、关键帧。
3. 确认本轮轮次 `k`（从 1 开始，最多 5）和种子 `seed = k`。

### Step 1 — 写本轮程序

- 第 1 轮：从 `policy_v0.py` 空白模板出发，写 `agent_workspace/place_empty_cup/policy_v1.py`（纯视觉感知 + 动作 + monitor 闭环）。
- 第 k 轮（k ≥ 2）：复制/基于 `policy_v{k-1}.py` 迭代，写出 `agent_workspace/place_empty_cup/policy_v{k}.py`。
- 每次只做有依据的修改；在 `observations.md` 中写清楚上一轮观察到的问题如何对应到本轮的改动。
- 建议改动方向（仅在观察支持时使用）：纯视觉感知更稳（多帧/多相机/表平面/几何拟合/换颜色或形状线索）、重新观测后重试、微抬等显化动作验证、速度曲线/减速、等价自然语言 stop 条件、分阶段验证、抓取/放置对齐修正。不要为了刷分硬编码某一轮的位置或像素。

### Step 2 — 冻结程序快照并校验

在运行真实测试**之前**，把本轮程序冻结保存：

```text
iterations/place_empty_cup/round_0k/
  policy_v{k}.py       # 与 agent_workspace/place_empty_cup/policy_v{k}.py 完全一致的副本
  round.json           # 本轮元数据（含程序 sha256；运行完成后补结果）
```

- 复制：`agent_workspace/place_empty_cup/policy_v{k}.py` → `iterations/place_empty_cup/round_0k/policy_v{k}.py`
- `round.json` 至少记录：`round`、`program`、`program_sha256`、`seed`、`robotwin_seed`、`exp_id`、`monitor`、`perceive`、`status`（初始 `ready`）。
- 本地校验：
  ```bash
  python -m harness.runner validate --policy agent_workspace/place_empty_cup/policy_v{k}.py
  ```
- 冻结后**绝不修改**该轮快照里的 `policy_v{k}.py`；下一轮修改写入新的 `policy_v{k+1}.py`。

### Step 3 — 同步与启动真实测试

1. 同步本地仓库到 agilex-1（包含 `agent_workspace/`、`iterations/`、`configs/`、`demos/`、`harness/`；不要同步 `runs/`、`.git`、`.superpowers`、缓存和 `__pycache__`）：

   ```powershell
   # 在本地仓库根目录（Windows PowerShell 示例）
   $tmp = "C:\Users\cxh17\AppData\Local\Temp\opencode\ract.tar.gz"
   tar -czf $tmp --exclude=.git --exclude=.superpowers --exclude=runs --exclude=.pytest_cache --exclude=__pycache__ --exclude="*.pyc" .
   scp -q $tmp agilex@agilex-1:/tmp/ract.tar.gz
   ```

   ```bash
   # 在 agilex-1 上
   tar -xzf /tmp/ract.tar.gz -C /home/agilex/robotwin_act_until
   ```

2. 远端跑单测（可选但推荐，确认环境无回归）：
   ```bash
   source ~/miniconda3/etc/profile.d/conda.sh && conda activate RoboTwin
   cd /home/agilex/robotwin_act_until && python -m pytest 2>&1 | tail -1
   ```

3. 在 agilex-1 上通过 tmux 启动本轮（不要在前台阻塞 SSH 会话）：
   ```bash
   tmux kill-session -t iter_round_<k> 2>/dev/null || true
   tmux new-session -d -s iter_round_<k> "bash /home/agilex/robotwin_act_until/demos/run_iteration.sh <k>"
   ```
   轮询/检查 GUI 窗口是否出现（环境初始化约 20–40 秒）：
   ```bash
   DISPLAY=:0 xwininfo -root -tree 2>/dev/null | grep -i "Human Monitor"
   ```
   窗口标题：`RoboTwin Human Monitor (3-camera + keyboard feedback)`，大小约 `724×801`，置顶显示在 `:0` 桌面。
   如果 `agilex-1` 不可达（Tailscale 离线 / SSH 超时）或窗口未出现，检查 tmux pane 输出并告知操作员；基础设施失败不算一次迭代，修复后重试同一轮同一 seed。

### Step 4 — 人类 monitor 操作（必须交给人类）

窗口出现后，通知操作员窗口已就绪，并给出以下说明：

- 先按一次 **Enter**（或点击任意按钮，除 Esc/关闭）通过 READY 门开始。
- 开始时窗口显示 `STARTED — running; wait for the next monitor query`。
- 之后右侧出现 `until:` / `abort_if:` 条件时才操作：
  - **Enter = Complete**：认为 `until` 条件已成立
  - **Esc = Abort**：认为 `abort_if` 条件成立（或想安全中断）
  - **Space = Continue**、**U = Unknown**（可选）
  - **1000 ms 内不按**：自动 `Continue`，不会卡住
- **不要连续按 Enter**：两次查询之间按下的键会锁存给下一次询问（界面显示 `latched: ...`）；如果误按，按 **Space** 可覆盖为 Continue。
- 关闭窗口 = Abort。测试结束后窗口自动关闭。

等待操作员完成（或窗口自动关闭）。**不要**用脚本/xdotool 等替人类按 GUI。测试完成后，读取 tmux pane 最后几行确认 runner 结束。

### Step 5 — 收集本轮产物并冻结

runner 结束后，产物位于远端：
`/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/`

把以下文件复制回本地本轮目录 `iterations/place_empty_cup/round_0k/`：

- `meta.json`
- `telemetry.json`
- `human_feedback.md`
- `keyframes/`（全部关键帧 PNG；可选同时复制 `video_hud.mp4`，如体积过大可不入库）
- `initial_frame.png`

并更新 `round.json`：`status`、开始/结束时间、`success`、`error`、`episode_time_s`、`arm`、`num_phases`。

> 注意：`runs/` 目录在 `.gitignore` 中，不要提交到 git；迭代记录目录 `iterations/` 要提交。

### Step 6 — 观察、诊断、写记录

阅读本轮产物：

- `meta.json`：`success`、`error`、`arm`、`episode_time_s`、`final_ee_pose`、`phase_summaries`
- `telemetry.json`：每个 phase 的 `kind / until / abort_if / stopped_by / brake_overshoot_m / elapsed_s / num_checks / samples / events / trajectory`
- `human_feedback.md` 与 `samples`：哪些查询得到了人类 Complete / Abort / Unknown / 默认 Continue，延迟与停止时刻
- `keyframes/phase_XX_*.png`（以及 `video_hud.mp4` 如已复制）：看 phase_start / trigger_sample / trigger_deliver / settled 的相机画面，判断是没看见、看清了停晚了、抓空/滑落、还是路径完全偏了。

在 `iterations/place_empty_cup/round_0k/observations.md` 写结构化观察：

```markdown
# Round k observations

## 本轮设置
- program: policy_v{k}.py (sha256 ...)
- seed: k (RoboTwin seed ...), arm: ...
- monitor: monitor_human_iter (human, 3 cameras, 200 ms latency, 1000 ms non-blocking wait)
- perceive: perceive_vision

## 结果
- success: true/false, error: ..., episode_time_s: ...
- 人类 monitor 判定记录（phase / sample_time_s / status / 是否默认 Continue）

## 逐阶段观察
| phase | kind | stopped_by | elapsed_s | brake_overshoot_m | num_checks | 观察 |
|---|---|---|---|---|---|---|

## 视觉感知/执行现象（客观）
- 看到了什么/没看到什么；夹爪相对物体位置；遮挡、误检、漏检、抓空、滑落、过冲、碰撞等

## 归因（第 1–2 轮优先只写现象；第 3–5 轮必须给三路归因）
- [ ] 路径/物理错（理想停止时刻也到不了目标）→ 改 act 路径/方向/粗定位/抓取位姿
- [ ] 时序/延迟错（有有效停止窗口但停晚/过冲）→ 动力学与带宽重构
- [ ] 观测/语义错（p(t) 缺失/遮挡/误判/条件歧义）→ 感知/显化动作/等价条件重构
- 依据：

## 触发的重构算子（本轮修改实际用到的）
- [ ] ① 视野与避障重构（换相机/换视角/侧方接近/观测姿态/多帧）
- [ ] ② 显化动作（微抬验证/停稳再检查/轻推等）
- [ ] ③ 动力学与带宽重构（fast_then_slow/局部减速/提前量）
- [ ] ④ 等价条件与阶段重构（更可靠的视觉条件/拆短里程碑/重试）

## 下一轮改动计划
- 具体写进 policy_v{k+1}.py 的改动及依据

## 反馈画像更新（feedback_profile.md）
- 只写 monitor 反馈通道本身的观察（延迟、遮挡、置信度/默认行为、二进制判定特征等），不写任务坐标/几何常数
```

同时：

- 更新 `iterations/place_empty_cup/README.md` 的 Rounds 表（program、seed、arm、Result、Diagnosis/change、Link）。
- 更新 `agent_workspace/place_empty_cup/feedback_profile.md`（只写反馈通道观察，不写任务特定坐标/几何常数）。
- 把 `iterations/place_empty_cup/round_0k/`、`agent_workspace/place_empty_cup/policy_v{k}.py`、`feedback_profile.md`、`README.md` 提交到本地 git；提交信息写明轮次和核心改动。
- 向操作员简要汇报本轮结果与下一轮计划。

### Step 7 — 决定是否继续

- 若 `meta.json["success"]` 为 `false` 且轮次 k < 5：按 Step 1 基于本轮观察写 `policy_v{k+1}.py`，进入下一轮（seed = k+1，新随机摆放）。
- 若 `meta.json["success"]` 为 `true`：建议再做一轮**确认轮**（新 seed，k+1），可沿用同一程序但复制为 `policy_v{k+1}.py` 冻结；若仍成功或已达 5 轮则停止。
- 若 `error` 是 policy 代码异常（如视觉检测 RuntimeError、IK/规划失败、AST 校验失败）：记录为真实一轮结果，下一轮修复；若是环境/SSH/初始化失败（没有 `meta.json` 或 `episode_status` 非 policy 错误）：不算迭代，修复后重跑同一轮。

---

## 5. 停止条件与最终交付

停止条件（满足其一）：

1. 在连续/确认的新随机种子上真实测试成功（`meta.json["success"] == true`），或
2. 已完成 5 轮真实测试。

最终交付（提交并告知操作员）：

- `agent_workspace/place_empty_cup/policy_v{k}.py`：最终程序
- `iterations/place_empty_cup/round_01/` … `round_0k/`：每轮冻结的 `policy_v*.py` 快照、`round.json`、`meta.json`、`telemetry.json`、`human_feedback.md`、`keyframes/`、`observations.md`
- `iterations/place_empty_cup/README.md`：完整迭代轨迹表（每轮结果、诊断、改动）
- `agent_workspace/place_empty_cup/feedback_profile.md`：反馈通道观察汇总
- 给操作员一段最终总结：每轮结果表、最终程序路径、关键失败模式、哪些重构有效、是否仍有未解决的失败。

---

## 6. 命令速查

```bash
# 本地校验 policy（在本地仓库根目录）
python -m harness.runner validate --policy agent_workspace/place_empty_cup/policy_v<k>.py

# 本地单测
python -m pytest
```

```bash
# 同步到 agilex-1（本地 PowerShell 示例，必须在仓库根目录执行；不要把 runs/ 同步上去）
$tmp = "C:\Users\cxh17\AppData\Local\Temp\opencode\ract.tar.gz"
tar -czf $tmp --exclude=.git --exclude=.superpowers --exclude=runs --exclude=.pytest_cache --exclude=__pycache__ --exclude="*.pyc" .
scp -q $tmp agilex@agilex-1:/tmp/ract.tar.gz

# 在 agilex-1 上解包
tar -xzf /tmp/ract.tar.gz -C /home/agilex/robotwin_act_until

# 在 agilex-1 上跑单测
source ~/miniconda3/etc/profile.d/conda.sh && conda activate RoboTwin
cd /home/agilex/robotwin_act_until && python -m pytest 2>&1 | tail -1

# 在 agilex-1 上启动一轮（后台 tmux；脚本内部已处理 conda/显示/ready gate）
tmux kill-session -t iter_round_<k> 2>/dev/null || true
tmux new-session -d -s iter_round_<k> "bash /home/agilex/robotwin_act_until/demos/run_iteration.sh <k>"

# 检查窗口与进程
DISPLAY=:0 xwininfo -root -tree 2>/dev/null | grep -i "Human Monitor"
tmux capture-pane -p -S -30 -t iter_round_<k> | tail -10
pgrep -af "harness.runner" | head -2
```

```bash
# 一轮结束后从 agilex-1 取回产物到本地 round 目录（在本地仓库根目录执行）
$dst = "iterations\place_empty_cup\round_0<k>"
New-Item -ItemType Directory -Force $dst | Out-Null
scp -q agilex@agilex-1:/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/meta.json $dst/
scp -q agilex@agilex-1:/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/telemetry.json $dst/
scp -q agilex@agilex-1:/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/human_feedback.md $dst/
scp -q agilex@agilex-1:/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/initial_frame.png $dst/
scp -qr agilex@agilex-1:/home/agilex/robotwin_act_until/runs/place_empty_cup/<exp_id>/keyframes $dst/
```

> 运维注意：不要在前台 SSH 里长时间运行 RoboTwin 渲染/矩阵任务，避免占用 `:0`/GPU 导致桌面卡死；单轮短测试用 tmux 后台启动。`runs/` 不要同步到远端覆盖、也不要提交进 git。

---

## 7. 禁止事项速查

- 不使用 `locate()` / 任何仿真真值 / 任何参考策略或几何常数。
- 不读取 `harness/` 内部实现或 `legacy_gt/` 参考程序；不修改 `harness/`、`configs/`、`demos/`。
- 不修改已冻结的 `iterations/.../round_0k/policy_v{k}.py`；不覆盖旧轮次记录。
- 不伪造人类反馈，不自动替人类按 GUI 键。
- 不在 policy 里写死某一轮种子的像素/坐标；每轮必须对新随机摆放重新感知。
- 不把 `runs/` 纳入 git，不同步 `runs/` 目录到远端。
- 不把 `human_feedback.md` / `feedback_profile.md` 写成任务几何/坐标笔记；它们只记录人类反馈现象和反馈通道特性。
