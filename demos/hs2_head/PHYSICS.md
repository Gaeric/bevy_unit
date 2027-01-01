# HS2 · 角色物理实验记录

**本阶段探索已收束。** 初次使用请看[运行示例、视觉对照与方法选择](README.md)。本文保留原始判据、失败案例、复验命令和测量结果。各节的结论限于当时的输入和路径；早期的轨迹回放与 H4 的在线求解要分开看。

研究目标是保住 [Realtime 的静态外观](REALTIME.md)，让毛发和裙摆在受控转身中运动可信。真实骨骼动作、完整服装交互和目标设备性能属于验证边界，不是本项目的待办。

## 结果与证据索引

- **R6 直接下降的查询与在线回归 PASS，实机耗时 BLOCKED。** `--skirt-direct-bvh` 可选，默认不变。`r6b-live-a` 急停左右各 121 帧 RGB 与 R4 相同；`r6b-motion-a`、`r6b-portrait-a` 平滑动作各 242 帧 RGB 和视频字节均与 H4 相同。R6c 组合提示仅在隔离探针中验证，未接入运行时；真实子步、多碰撞体和缓存失效场景未验证。
- **H4 平滑转身自动检查 PASS，用户评价「看上去还可以」，纳入认可基线。** `output/hs2_physics/h4-motion-a/smooth.mp4` 看马尾与裙摆，`h4-portrait-a/smooth.mp4` 看脸侧。左刚性、右全动态，均先原速再 1/3 速。下方交互命令加 `--smooth-turn`。默认仍为急停。
- **R5b/c：软件 Vulkan 数值和在线回归 PASS，不重复视觉验收。** 尾色融合仅加 `--skirt-tail64` 启用，刚体常量批自动复用。实机成本 BLOCKED，需同配置交错 A/B；C3 仍缺骨骼资产。
- **用户认可基线**：`output/hs2_physics/h3d-b/fringe.mp4` 左 H2+H3b，右再加 H3d 刘海/鬓发；均含 R4 在线裙子 GS 24×4。`cargo run --locked -p hs2_head --features bevy_cloth -- --orbit --view portrait --play-turn --live-skirt --dynamic-curls --dynamic-fringe`，P 暂停/恢复，空格重建并重新预热；整人用 `--view motion`。两项毛发开关默认关闭。
- **H3e 遮挡 MEASURED。** `h3e-a`：`python3 -B demos/hs2_head/tools/verify_contact_map.py --binary "$T/hs2_head" --input "$D/h3c-d" --baseline "$D/h3d-b" --output "$D/h3e-new"`（debug）。31/32/61/62 原图逐像素复现，34 点半径 3 纹素局部减遮挡的灰度差峰值 3/3/4/5，均无 ≥8 像素；整图关闭阳性对照通过。仅测当前机位敏感度，不是 AO 真值。保留原图。
- `output/hs2_physics/x1b-d`：`verify_contact.py` 现包含躯干向马尾移动 55 mm 后返回的对照。关闭响应 46 帧相交，测试用胶囊开启后 0 帧，最小间距 7.579 mm；原转身零修正。只验证该动作，未启用运行时碰撞。
- `output/hs2_physics/c1-a`：[裙子探针](tools/verify_skirt.py) 生成 1,135 → 1,113 映射，42 腰点，62 裙摆点；解析弯曲下 22 对接缝闭合。非求解结果。
- **P0 资产证据：** `54bae2f` 工作树，Python 3.14.8，当时 8 项测试通过；`output/hs2_physics/p0-{a,b}/report.json` 除命令中的输出路径外一致，含实际探针与资产的完整哈希。裙腰候选高度 1.397–1.412 m，马尾中心线弧长 0.303–0.492 m。P0 本身未验证运动、GPU、画面或性能。

**复验说明：** `54bae2f` 是实验工作树的基点，单独检出该提交不包含后续物理实现。报告、轨迹与视频保存在仓库根 `output/hs2_physics/<run-id>/`（Git 忽略）。复验时请用新目录，分清命令中的参考输入和本次输出。没有历史报告也可独立运行 H4 的两个 `verify_smooth_view.py` 图像对照；几何对照 `verify_smooth.py` 另依赖 R2 参考数据。布料组件和限制见 [bevy_cloth 使用说明](../../bevy_cloth/readme.org)。

## P0 · 先让资产事实可复现

在仓库根执行。现有输入可用以下命令核对；数据来自 `54bae2f` 时的本地调查，**不是自动测试已通过**。

```sh
git rev-parse --short HEAD
sha256sum assets/materials/hs2_{body_greybox_mini_2.glb,realtime.bin,groom.bin}
```

| 输入（SHA-256 前 12 位） | 应独立读出的事实 |
|---|---|
| `hs2_body_greybox_mini_2.glb`（`cbdeb37c4e32`） | 7 个节点、0 skin、0 animation。不能用整体刚体运动声称已验收行走。 |
| `o_bot_skirt_tsk3_a` | 1,135 顶点、2,122 三角形、3 个连通分量。按局部位置精确去重后 1,113 点、1 个分量、边界环 42 / 62 点；较高的 42 点是腰部候选。 |
| `o_top_nsknit_a` | 3,103 顶点、4,622 三角形、116 个分量。相同去重后 2,354 点、1 个分量、3 个边界环。 |
| `hs2_realtime.bin`（`2cd872ff1b90`） | `HS2R0001`，15,589 顶点、23,856 三角形；马尾为 13 个各 29 环的发束及 13 条碎发。不要把环数当物理点数。 |
| `hs2_groom.bin`（`660cfa4f0ba3`） | 离线拟合来源；记录版本即可，首批不重烘焙。 |

**复验**：[命令行](tools/verify_physics.py)、[几何检查](tools/physics_assets.py)、[反例测试](tools/test_physics_assets.py)。Python 3.10+ 标准库，无窗口、Rust、NumPy 或 GPU 依赖。每次指定**新目录**，已有目录拒绝覆盖。只需复验时跑第三条，包含两次临时目录中的独立进程对照。

静态发帽有 25 条同向共享边（见报告 `cap_winding_edges`；[生成器](tools/realtime_cap.py) 按法线逐面调整绕序）。只在当前完整哈希和数量同时匹配时接受此基线；其余部位出现绕序冲突直接失败。发帽不是物理网格。Groom 仅校验文件版本。

```sh
python3 -B demos/hs2_head/tools/verify_physics.py assets --output output/hs2_physics/p0-a
python3 -B demos/hs2_head/tools/verify_physics.py assets --output output/hs2_physics/p0-b
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test_physics*.py'
```

1. 按节点名、accessor、索引和节点变换读 GLB；按 [解码约定](src/realtime.rs) 和 [生成布局](tools/realtime_locks.py) 识别发束与碎发。检查长度、有限值、索引、绕序、退化面、非流形边和边界闭合；报告首个异常的部件及元素编号。不要直接输出表中常数。
2. 输出完整输入哈希、原始与去重拓扑、边界高度范围和发束截面统计。保持原始渲染索引；精确去重只做候选拓扑，不代表重合的两层必然应焊接。GLB 应用节点变换后按米计；已放大十倍的实时毛发坐标除以 10 得米，不能重复缩放。
3. 两次独立运行的输入和数值结果须一致（排除时间、路径等元数据）。用内存或临时副本制造截断、越界索引、错误接缝等反例；测试须确认**对应检查**报错，不能把任意崩溃算通过。输入换版时先报差异，不自动刷新预期。

## P1 · 离线运动采样 PASS

[运动输入 v1](src/motion.rs) 用累计时间计算完整 60 Hz tick，每 tick 测 4 子步。三个 600 tick 用例：静置；tick 30–60 绕模型原点 +Y 匀速转 60°；同区间沿 +Y 匀速升 50 mm。区间前后保持。按 120 Hz 的 1、2、4 及循环 1/2/11/1/5 个时间单位生成帧时间戳。

复验：`python3 -B demos/hs2_head/tools/verify_physics.py motion --output output/hs2_physics/p1-b`（新目录，需 Rust 2024）。`output/hs2_physics/p1-a/report.json`：12 组各 2,400 子步，跨帧率逐步相等，挂点与代理点两端对解析解逐轴误差 ≤ 1e-12 m（仅 CPU f64）。故意复用帧末姿态在样本 121 被检出；瞬移后重新计时与新建一致。仅独立 `rustc --test`，未接入 Bevy 或求解器。

## H1 / H2a · CPU 几何与自由运动基线 PASS

从工作区根运行，使用新目录；需能构建本仓库的 `hs2_head`。报告记录资产、探针版本、测试日志及数值；`tail` 和 `swing` 也可用 `cargo test --locked -p hs2_head` 一起回归。H2b 起按开关接入运行时。

```sh
python3 -B demos/hs2_head/tools/verify_physics.py tail --output output/hs2_physics/h1-c
python3 -B demos/hs2_head/tools/verify_physics.py swing --output output/hs2_physics/h2a-b
```

- **H1**（`h1-b`）：[绑定](src/realtime/tail.rs) 从现有 Mesh 恢复每束 29 个截面中心，去掉重复缝点，按生成器非均匀参数绑定 13 束及其前段/后段碎发；16 点版保留未选截面的局部偏移。沿链传播相对旋转，插值后同时变形位置、法线和发流方向。[逐顶点对照](src/realtime/tail/tests.rs) 覆盖静止、刚体、13 次单束铰弯和复位。两档最大位置误差 < 0.10 µm，方向向量差 < 5e-8，索引、两套 UV 和切线 W 保留。两档铰点不同，不能据此断言动态画面等价或提速。
- **H2a**（`h2a-a`）：[16 点自由运动](src/realtime/tail/dynamics.rs) 固定每束前两点，以角色空间目标、速度阻尼和逐段长度投影作基线。P1 Turn，重力平衡预热后再跑 600 tick × 4。无预载时最大静止梢偏移 24.85 mm。试用随头部转动的反向重力预载，直立时抵消重力，固定倾斜时仍有侧向响应。预载版相对刚性平衡姿态的 13 束平均切向位移，转身期间滞后峰值 23.40 mm，急停后 1 秒内正向峰值 18.44 mm。两组最大相对段长误差 < 1.3e-14，末秒最大梢偏移 < 0.001 mm。仅 f64 自由空间实验，不是材料校准；尚未测接触、体积、局部曲率保持、动态高光、运行成本或 GPU。

## H2b · 马尾回放与图像回归

`cargo run -p hs2_head -- --orbit --view tail --play-turn` 播放一次，空格重播。仅 `realtime` 可用；不指定回放开关则不创建物理状态。`--turn-tick 64` 固定在指定时刻，可加 `--rigid-tail` 对照；`--turn-end 120 --samples 1 --output <目录>` 连续拍到第 120 tick（含）。整人绕 Y 轴转动，不是骨骼动画。每帧复用模拟状态，变形后转回局部空间；仅连续路径保留主世界 Mesh，当前整网格上传是验证路径，不是最终性能方案。

[回归脚本](tools/verify_turn.py) 需 Pillow，视频另需 PyAV 和 libx264。`--check-only` 不重拍，不覆盖原报告。以下从工作区根执行，重拍需替换二进制路径，输出目录与视频名要未占用：

```sh
python3 -B demos/hs2_head/tools/verify_turn.py --binary /path/to/hs2_head --output output/hs2_physics/h2b-new
python3 -B demos/hs2_head/tools/verify_turn.py --check-only --output output/hs2_physics/h2b-b --preview output/hs2_physics/turn-review.mp4
```

`h2b-b`，Vulkan llvmpipe，384×448 单采样：刚性和物理各 121 帧、4 张控制图。tick 0 与无回放静帧、tick 64 与独立采样逐像素相同；该 tick 关闭毛发投影仍有 26,512 个变化像素，另有 143 个像素仅在开启投影时出现显著变化。后者是投影响应检查，不等于阴影精度。故意冻结、错帧、去除投影响应均被拒绝。Rust 测试核对逐帧 Mesh 包围盒、跳转和重置。未验证所有视锥边界、交互窗口、碰撞或实机性能；`h2b-b/turn.mp4` 为左刚性右物理的原速与 1/3 倍速预览。

## X1a · 最终马尾与人体表面间距

`python3 -B demos/hs2_head/tools/verify_contact.py --output output/hs2_physics/x1-new`（新目录）。[准备脚本](tools/verify_contact.py) 取节点变换后的 `Head_`、`Torso_`。独立运行 [CPU 探针](src/realtime/tail/contact.rs) 的解析反例和默认跳过的实模测试。BVH 剪枝后计算双向边面及边边距离，含碎发与透明部分。距离 ≤ 1e-9 m 计接触；不是有符号深度，也不覆盖子步间穿越、衣服或完全包裹。

`output/hs2_physics/x1-b/ticks.csv`：H2b 原动作 0–120 tick，每帧 4,784 个马尾三角形对头部 24,100 面、躯干 30,304 面。无接触；头部最小间距 29.134 mm（发根），躯干 20.488 mm（tick 69，第 12 号束，网格面 18927 / 躯干面 1184，编号从零开始）。首次误判冻结：固定发根可始终最近，改用最终马尾相对静止网格的最大点位移检查运动。缺帧、冻结数据被拒绝，两个真实表面上的人为穿越均被检出。仅离线诊断，未引入运行时碰撞响应。

## C1b / C2a · 裙子 GPU 读回与转身代理球

从工作区根运行，需计算设备、Python 标准库、新输出目录。[探针](tools/verify_skirt_gpu.py) 复验 C1a 并生成 `fixture.bin`；[示例](../../bevy_cloth/examples/hs2-skirt.rs) 用生产 `ClothPlugin` 和现有无窗口测试工具，暂停初始化，随后每帧推进一个固定 tick，从 GPU Mesh 读 POSITION，不做 CPU 求解。

```sh
cargo build --locked -p bevy_cloth --example hs2-skirt
python3 -B demos/hs2_head/tools/verify_skirt_gpu.py --binary "${CARGO_TARGET_DIR:-target}/debug/examples/hs2-skirt" --output output/hs2_physics/c1b-new
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test_physics*.py'
```

**回放 v1**：`output/hs2_physics/c1b-b/{gs,jacobi}-{zero,still,turn,contact}.f32`，无头小端 f32 `[tick][1113][xyz]`，每帧 13,356 字节，世界米、+Y 向上、60 Hz，包含 tick 0；末 tick 依次 8、600、120、120。可用 `verify_skirt_gpu.frames(path, ticks)`。`map.json` 的 `particle_triangles` 直接索引粒子；原 GLB 顶点 i 取 `xyz[render_to_particle[i]]`，保留原索引与 UV，重新计算动态法线。勿重复应用节点变换或转身。`turn` / `contact` 的人物按同名 CSV 的 `yaw_rad` 绕原点 +Y 转动（P1，30–60 tick 转 60°）。`report.json` 含代理球局部 XYZ、半径、哈希及峰值；同名日志含设备、调度与计时。

**功能 PASS**：`54bae2f` 工作树，llvmpipe Vulkan，12 子步 × 4 轮，`c1b-a` 与 `c1b-b` 八份坐标逐文件哈希相同，每次 1,696 个整 tick 计时样本。19 项测试含[反例](tools/test_physics_skirt_gpu.py)。零重力漂移 < 0.08 µm；42 腰点最大误差 < 0.06 µm，按映射展开的 22 对缝点逐帧相等，所有边长、面积有限且为正。下表按 GS / Jacobi 排列：

- `still`：固定腰线，62 裙摆点平均下落首步 1.286 / 1.478 mm，末步 5.392 / 20.420 mm；全程最大绝对相对边长变化 20.58% / 40.73%。末秒仍有运动，不是平衡解。
- `turn` / `contact`：动态腰线每 tick 采一次终点，不在子步内插值。后者同挂点带动骨盆和双腿三颗测试用 `MeshCollider` 三角球。逐粒子对理想球复查，关闭响应三球均有穿入，开启后最小间距 1.054 / 1.285 mm，未全程保持 3 mm margin。未测真实人体、点面穿插、自碰撞或画面。
- **质量与成本 MEASURED**：`contact` 峰值边应变 15.56% / 47.18%，最大绝对相对面积变化 21.36% / 96.30%；Jacobi tick 72 面 2077 仅剩静止面积的 3.70%（短边 918–995 原长 2.07 mm）。最高价点 910 为 10 度。按准备日志与调度代码，内部每轮 GS 10+21 色、Jacobi 4 次 dispatch；本次整 tick 均值 37.33 / 17.73 ms，不含碰撞体更新或 Mesh 输出。含首步且逐帧同步读回，不能据此选型或推断实机性能。

## C2b · 裙摆回放与真实躯干复查

从根目录运行，需 rustc（2024）、NumPy、Pillow、PyAV/libx264。`54bae2f` 工作树，`output/hs2_physics/c2b-b/report.json` 记录输入和工具哈希；[回放](tools/verify_skirt_replay.py) 复核 GLB 映射、轨迹、姿态与峰值。19 项原测试及 4 项[反例](tools/test_skirt_replay.py) 通过。

```sh
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test_skirt_replay.py'
python3 -B demos/hs2_head/tools/verify_skirt_replay.py --input output/hs2_physics/c1b-b --output output/hs2_physics/c2b-new
```

- `skirt.mp4`：同一固定正交机位、原三角面、动态法线、诊断配色。原速橙色躯干参与深度遮挡；随后 1/4 速将该画面以 18% 混入纯裙面，便于看清裙摆。解码核对 605 帧、60 fps、1280×800。另存首穿与极值附近的同机位 PNG 和差图。不是 Bevy 材质或性能验收。
- [逐帧几何](tools/skirt_geometry.py)：逆转裙面到人体局部，2,122 面对 `Torso_` 30,304 面，网格剪枝后用分离轴检查（1e-9 m），`*-pairs.csv` 列出零起算面号，`cuts` 仅计横穿。两者 tick 0–2 均无，3–120 连续 118 帧有穿插。GS / Jacobi 首帧分别 186 / 282 对，峰值 612 对 @33 / 660 对 @93。另用双向边面检查确认首穿、峰值及 Jacobi @72 共 2,177 对。球外不代表人体外；不测深度、全包裹、帧间穿越或自碰撞。
- GS 最差边 922–1099 @37 压缩 15.56%，最小面积比 78.64%（2061 @31）。Jacobi 边 947–949 @13 拉伸 47.18%；面 2077 @72 面积 15.386 → 0.569 mm²（3.70%），短边仍有 1.527 mm，但最小高 2.055 → 0.071 mm，三点近共线；@74 面积已回到 16.632 mm²。@72 该面自身无躯干横穿，不能据此判定成因。

## C2c–e · 真实躯干、实际材质和姿态采样

从根目录运行，沿用 C2b 环境和 C1b 捕获。以下输出名须未占用。`--substeps` 是每个 60 Hz 区间总数，`--rate` 是等分的求解 tick 数，`--pose hold` 在每个区间重复终点，`sample` 逐 tick 采样。

```sh
cargo build --locked -p bevy_cloth --example hs2-skirt
cargo build --locked -p hs2_head
T=${CARGO_TARGET_DIR:-target}/debug
D=output/hs2_physics
python3 -B demos/hs2_head/tools/verify_skirt_body.py --binary "$T/examples/hs2-skirt" --input "$D/c1b-b" --output "$D/c2e-new" --substeps 24 --rate 24 --pose sample
python3 -B demos/hs2_head/tools/verify_skirt_view.py --binary "$T/hs2_head" --input "$D/c2e-new" --output "$D/c2e-view-new"
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test*.py'
```

- **C2c 定位**：[对照脚本](tools/verify_skirt_body.py) 复核 `turn/contact`，前 4 帧逐点相同。GS / Jacobi 首穿面 800/29 对躯干 2365/2380，所有交叉面都不含腰点，相关粒子距最近球面至少 10.289/5.227 mm，超过 3 mm margin。首次轨迹差异在 tick 5/6，三球没有覆盖首穿。Jacobi 面 2077 @72 无球/三球/真实躯干（12×4）面积为 14.673/0.569/21.677 mm²。塌缩对接触场敏感，不证明该面直接碰撞；换躯干后同一短边 918–995 反而拉伸 71.11%。
- **C2c 筛选**：[示例](../../bevy_cloth/examples/hs2-skirt.rs) 使用 `Torso_` 全部 30,304 面，保持原绕序，作为一个随关节运动的 `MeshCollider`，无摩擦、无自接触响应。`c2c-b` 12×4 两者 0 穿插，峰值应变 15.42/71.11%；`c2c-m2` 仅改 2 mm 出现 2/35 帧穿插，`c2c-n6` 仅改 6 子步 Jacobi 5 帧穿插。弯曲柔度 500/50000 均未同时改善两者。12×8 峰值 11.31/29.87%，24×2 为 13.77/33.73%，24×4 为 9.49/20.41%。`c2c-n24s4` 与 `c2c-layers` 两份轨迹各自哈希相同；后者追加静态上衣 4,622 面和无共享粒子的裙面自交检查。预算只按内部约束计，24×4 为 GS 2,976 / Jacobi 384 dispatch 每 60 Hz 区间，尚未优化。
- **C2e 同预算姿态对照**：`c2e-hold` 和 `c2e-sample` 均 `--substeps 24 --rate 4`，每组 480 个求解 tick，前 31 帧相同。从 tick 31 起峰值应变 GS 9.43→8.38%，Jacobi 19.88→17.22%；末 15 步 62 裙摆点局部位移 RMS 分别 0.627→0.661、2.676→2.595 mm，非全面改善。`c2e-every` 用每子步一次 app 更新作参考，各 2,880 个求解 tick；稳定化次数也增加，不是纯插值提速。GS / Jacobi 全程峰值应变 8.75/20.41%，最小面积比 90.89/86.20%，腰线误差 <0.06 µm。GS 末步平均下落 1.66 mm，峰值局部步长 9.59 mm。三组 121 个输出时刻均未检出三类相交，**不覆盖相邻面折叠、全包裹、采样之间的接触或穿透深度**。
- **C2d 实际回放**：[播放器](src/realtime/skirt.rs) 用 `--skirt-trace <gs-turn.f32>` 配合 `--view skirt --turn-tick 64` 或 `--orbit --play-turn`。实例单独复制 GLB Mesh，逆转偏航和节点变换，原索引、UV、分裂法线细节和切线 W 保留。`--skirt-dump` 诊断序列保存每帧 `<u32 tick, 1135×3 f32>`，在层级变换传播后独立核对。不是实时 GPU 求解、无交互窗口实测。`c2d-b` 为 60 Hz 端点版，`c2e-view` 为逐子步采样版；[回归脚本](tools/verify_skirt_view.py) 确认两版均有 243 张原材质截图，左右同马尾，tick 0 左右、64 连拍与单拍 RGB 精确相等。后者转身/急停差异峰值 6,982/10,214 像素，视频 484 帧解码时间戳正确。最终网格各帧所有顶点世界误差 <0.37 µm，22 对接缝闭合，三类相交复查通过。冻结、错误静帧、错 seek、截断、错 tick、开缝、错坐标反例均拒绝。
- **回归与限制**：25 项 Python、25 项 Rust 通过，默认忽略的马尾接触另跑 `x1b-after-skirt` 通过。`54bae2f` 工作树，llvmpipe Vulkan，只测功能；尚无实机成本或帕累托结论。C2e 的计时单位为细分后的单次求解 tick，不是整帧，也不含碰撞体重建、回读、Mesh 上传和绘制。

## C2f · 抑制开场和急停余振

`c2e-view` 用户反馈抖动过大。`c2f-pilot` 先在每帧 4 次姿态采样下对照 0/12/30/55 s⁻¹ 线性空气阻力，均在动作前以重力预跑 45 帧。仅预跑的末半秒逐帧裙摆位移 RMS 仍为 0.766 mm；55 s⁻¹ 时转动期间平均切向拖尾接近 4 mm，故选 30 复测。世界空间速度衰减也影响整体运动，不是面料内阻尼或实测材料参数。仅 XPBD 显式添加 `ClothAirDrag` 时生效，旧 GS 关闭后复现 `c2e-every` 字节不变。

按 C2c–e 重建两个程序，保留旧轨迹及截图作对照。`python3 -B demos/hs2_head/tools/verify_skirt_settle.py --solver "$T/examples/hs2-skirt" --binary "$T/hs2_head" --input "$D/c2e-every" --previous "$D/c2e-view" --output "$D/c2f-new"`。`--skirt-trace "$D/c2f-b/gs-turn.f32" --skirt-warmup 45` 播放时跳过预热，文件仍含原始静止帧和完整预热。预热非视频滤波；接触检查覆盖可见的 121 帧，不含预热过程。

`c2f-b`：同 P1、每帧 24 次采样，含预热 3,960 个求解 tick。开场/末半秒 62 点局部逐帧位移 RMS 从 1.199/0.754 降为 0.0040/0.0043 mm。急停后前半秒位置二阶差分 RMS 2.620→1.091 mm，平均切向滞后和回摆峰值 4.78/2.08 mm。可见段峰值应变 4.74%，最小面积比 92.22%。最终网格三类交叉及接缝复验通过；刚性对照逐帧 RGB 相同，动态开场/末半秒相邻帧灰度差 ≥8 的像素均值 670/580→4.2/1.5。`skirt.mp4` 484 帧，左旧右新。26 项 Python、25 项 hs2_head、190 项 bevy_cloth 库测试通过，Rust 默认忽略 1+3 项。尚未标定自然度或实机成本。

## H2 + C2f · 同机位整体验证

`output/hs2_physics/combined-a/motion.mp4` 左刚性、右 H2 马尾 + C2f 裙子，原速与 1/3 速。复验用 `python3 -B demos/hs2_head/tools/verify_skirt_view.py --combined --binary "$T/hs2_head" --input "$D/c2f-b" --output "$D/combined-new"`。`--view motion` 只增加机位，默认视图不变。243 张截图、484 帧视频时间戳、tick 64 独立 seek 通过。121 帧裙子渲染坐标与 C2f 完全相同。上、下区域均有动态响应，不代表毛发和衣物已有相互碰撞。马尾实时求解，裙子为 GPU 轨迹回放。

## R1 · 保持 C2f 的双动作预算筛选

用户认可 C2f 右侧。保持其 45 帧预热、30 s⁻¹、3 mm、GS 和每子步同步姿态。`sample` 为原急停，`smooth` 在同时间区间把偏航进度 u 换为 3u²−2u³，端点速度为零。复验沿用 C2c 的 T、D，先重建示例；[筛选器](tools/verify_skirt_budget.py) 可省略 `--view-binary` 只跑几何：

```sh
python3 -B demos/hs2_head/tools/verify_skirt_budget.py --binary "$T/examples/hs2-skirt" --input "$D/c2f-b" --output "$D/r1-new" --view-binary "$T/hs2_head"
```

`r1-a`：24×4 急停轨迹哈希与 C2f 相同。平滑转身滞后 3.86 mm，回摆 0.48 mm，末半秒步长 RMS 0.0044 mm；没有用急停的回摆下限要求平滑停车。10 条轨迹各 121 个输出时刻未检出三类交叉。按两动作裙摆相对各自参考的 RMS ≤0.6 mm、P95 ≤1.2 mm、应变 ≤9%、面积损失 ≤10%、起止静止步长 RMS ≤0.05 mm 预筛，仅 24×3 降预算候选通过。24×2、12×4、24×1 均偏离轨迹。27 项 Python 测试通过，含错姿态和冻结反例。

24×3 急停/平滑误差 RMS 0.515/0.495 mm，急停峰值应变 4.74%→5.39%，内部约束调度 2976→2232 次/60 Hz 区间。`r1-view` 和 `r1-view-b` 急停实际渲染网格、同机位刚性对照和单帧 seek 复核一致，末半秒每帧变化像素均值 1.50→1.83。平滑动作仅几何验证。减少 25% **内部调度**不代表整帧提速或帕累托改进；未替换视觉基线。

## R2 · 刚体批处理与在线裙子

沿用 R1 的 T/D。验证脚本每次选新目录。构建默认版与可选特性版会切换 Bevy 动态库，运行前最后构建对应版本（`live-b` 混用导致 symbol lookup error，重建后 `live-c` PASS）。

```sh
cargo build --locked -p bevy_cloth --example hs2-skirt
python3 -B demos/hs2_head/tools/verify_skirt_budget.py --binary "$T/examples/hs2-skirt" --input "$D/c2f-b" --reference "$D/r1-a" --output "$D/r2-new"
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_live_skirt.py --binary "$T/hs2_head" --input "$D/combined-a" --output "$D/live-new"
```

- `r2-b`：每 60 Hz 区间一次 app 更新、24 个同姿态挂点/接触子步，保持 GS 4 轮。急停/平滑对 R1 最大粒子误差 0.026/0.033 mm，阈值 0.1 mm。各 121 帧躯干、上衣和非邻接裙面无采样交叉。这是示例 GPU 读回，不是在线角色 GPU 网格读回。
- `live-c`：[在线实现](src/realtime/live_skirt.rs) 从 GLB 构建焊接网格，复用固色材质，GPU 直接写 Mesh，45 帧预热后同步马尾。`--live-skirt --turn-tick 0 --turn-end 120 --samples 1 --view motion` 仅连续离屏，运行不读轨迹；[验证](tools/verify_live_skirt.py) 另读 H2+C2f 截图作对照。384×448，单帧灰度差 ≥8 最多 254 像素 @31，顶部 200 行无显著差，末 30 步下部平均 2.07 变化像素。视频 484 帧。在线网格为 1113 点，尚非原 1135 点的法线/UV 拆分。
- `bevy_cloth --lib` 190 通过，hs2_head 默认和可选版各 25 通过，Python 27 通过。仅 llvmpipe 功能验证，不等于实时帧率；无跨帧丢包恢复、交互、重置、蒙皮或实机结论。

## R3 · 记录回执与交互时钟

[在线入口](src/realtime/live_skirt.rs)与[交互时钟](src/realtime/live_skirt/playback.rs)共用刚体采样。`ClothRigidSync` 只确认 Render World 已记录完整求解命令，**不是硬件完成、显示或截图回执**。未就绪保留同一批输入，重复序号不再求解。主世界确认后才发布 `TurnTick` 并同步角色、马尾；渲染先写已发布的 Mesh，再求解下一批，避免裙子先走。离屏仅对已发布 tick 请求截图。未开启 `--live-skirt` 的静态、轨迹及原播放时钟不变。

- 先静止预热 45 次，不积累启动时间。之后按 60 Hz 计时，最多积压 4 tick，每次 Update 最多发一批，超额墙钟时间丢弃，动作减速但不跳号。到 120 停留。P 清积压并暂停/恢复；在途命令可记录，恢复前不发布。空格从 CPU 静止 Mesh、原腰点和零速重建求解实体及独立回执，角色和马尾回零，自动重新预热播放。不是在旧速度上回正；复用静止躯干与网格分配，不承诺 GPU 逐位复现，未比较重置前后全部粒子。
- `r3-new`：llvmpipe Vulkan，`verify_live_skirt.py` 核对 1–165 记录、0–120 展示与截图请求。121 张 PNG 与 `live-c` 逐字节相同，视频 484 帧且哈希相同；对 `combined-a` 峰值 254 像素 @31，末 30 步平均 2.07。另测同机位单采样静态、旧 C2f 轨迹 tick 64，分别与 `combined-a/rigid/0000.png`、`combined-a/frozen.png` 字节相同。
- 库 191 通过（忽略 3），demo 默认 25 / 可选 28 通过（忽略 1 / 2），Python 27 通过。另显式运行下列两个 GPU 专项通过：[延迟碰撞体与发布、重复及跳号](../../bevy_cloth/tests/rigid_sync.rs)读回自由落体 2.5 / 7.5 mm（容差 0.01 mm）；[交互探针](src/realtime/live_skirt/probe.rs)无窗口、真实 GLB 和马尾，90 ms 模拟帧间隔，在 tick 42 注入 P，恢复后空格重建，检查新实体、重新预热及同 tick 姿态直到 120。无 `/dev/dri`，不代表实机帧率或实际键鼠、窗口和视觉验收。仍为焊接网格，未恢复分缝。

复验沿用 T/D 和 `combined-a`，输出选新目录，动态库最后构建对应版本：

```sh
cargo test --locked -p bevy_cloth --lib
cargo test --locked -p bevy_cloth --test rigid_sync -- --ignored
cargo test --locked -p hs2_head
cargo test --locked -p hs2_head --features bevy_cloth
cargo test --locked -p hs2_head --features bevy_cloth interactive_reset -- --ignored
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_live_skirt.py --binary "$T/hs2_head" --input "$D/combined-a" --output "$D/r3-repeat"
```

## R4 · 原 GLB 分缝输出

[在线裙子](src/realtime/live_skirt.rs)仍按局部精确重合焊接，节点变换后以米求解，1,113 粒子、3,235 拉伸、3,131 弯曲、42 腰点、45 帧预热和 GS 24×4 不变。`ClothRenderMap` 将已发布的粒子写入原图元独占的 1,135 顶点 Mesh 副本，保留原材质和层级。输出矩阵为 `inverse(目标 GlobalTransform) × scale(10)`；角色偏航、GLB 节点和展示尺度不重复施加。沿用 R3 先发布后求解，空格重建时复用映射，不复用回执。沿用[回放](src/realtime/skirt.rs)的局部面积法线最短弧旋转，不推断绕法线的扭转，未测法线贴图。

- [GPU 专项](src/realtime/live_skirt/probe/readback.rs)：无窗口、关闭流水渲染，同场另跑无映射的焊接布料。静止输入及 121 个发布时刻直接复制 GPU 顶点和索引分配。世界位置对焊接输出最大差 0.359 µm，腰点对解析偏航最大差 0.360 µm（限 1 µm）。22 对缝点相等，其中 14 对原法线不同；索引、UV、切线 W 与未修改的 GLB 图元逐字节一致。按读回位置独立重算法线旋转，法线/切线 XYZ 最大向量差 0.000823/0.000677（限 0.001，近零角分支约 0.00069 rad），法线最大变化 0.247。错数量、越界、错误焊接/绕序、缺切线及 tick 64 注入开缝、合并法线、错切线、错 W 和 UV 均被对应检查拒绝。
- `54bae2f` 工作树，P0 输入，llvmpipe Vulkan。`r4-pre` 复现 R3 视频哈希；`r4-a`、`r4-b` 两次原材质 `motion` 384×448 单采样，165 回执、121 张 PNG、484 帧视频，PNG 和视频两次字节相同。灰度差 ≥8 对 `combined-a` 峰值 R3 254 @31 → R4 5 @15；R4 对 `r3-new` 峰值 254 @31。两组对照顶部 200 行无显著差，末 30 步下部平均变化 2.07 → 1.40 像素。`r4-b/report.json` 含逐帧结果与哈希。库 192、demo 默认/可选 25/28、Python 27 项通过；另跑 `rigid_sync`、`interactive_reset`、`split_output_gpu` 均通过。仅验证当前动作和软件设备，不代表实机帧率或视觉验收。

复验沿用 R3 测试和 T/D，`--r3` 指向保留的 R3 报告与截图，缺失时省略只能验证对 C2f 回归。输出用新目录：

```sh
cargo test --locked -p hs2_head --features bevy_cloth split_output_gpu -- --ignored --nocapture
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_live_skirt.py --binary "$T/hs2_head" --input "$D/combined-a" --r3 "$D/r3-new" --output "$D/r4-repeat"
```

## H3a/b · 耳前卷发与转身近景

`54bae2f` 工作树，P0 资产。以下在工作区根执行（沿用 R2 的 T/D，新目录）。[几何探针](tools/verify_curls.py) 需 NumPy，写入 `7.f32`、`91.f32`，小端 `[121,2,1571,9]`，头部局部展示单位 XYZ、法线、发流；对应 CSV 为最终面间距（米）。[拍摄](tools/verify_curl_view.py) 另需 Pillow、PyAV/libx264。默认版测试会切换动态库，拍摄前最后构建带布料特性的程序。

```sh
python3 -B demos/hs2_head/tools/verify_curls.py --output "$D/h3a-new"
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test*.py'
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_curl_view.py --binary "$T/hs2_head" --output "$D/h3b-new"
```

- [绑定](src/realtime/tail/curls.rs)：两侧各 91×9 顶点（每环 8 点加缝），8 条碎发各从 76 点 Groom 的 0、0、16、16、50、50、50、50 起，不能把碎发重置的 UV 当作主束长度。保留静态卷形和碎发相对骨架的局部偏移、法线、切线、标志和 UV。`--dynamic-curls` 仅在转身时可用，和 H2 共用 240 Hz 子步、角色姿态和重置。无预录轨迹。
- [动力学](src/realtime/tail/dynamics.rs)：两组都固定参数前 1/6、速度衰减率 11 s⁻¹、形状驱动 720+4200(1−u)² s⁻²、预载重力与逐段长度投影。`h3a-a` 直接 91 点中心线 FTL 保住弧长，但最大弯角变化 52.46°、发流帧差 46.30°；不是完整弹性杆。7 点弦骨架也超过 10° 门槛（10.52°）。`h3a-b` 逐段混合目标方向导致长链失稳，已撤回。最终只在 7 点骨架用预测梢位移的横向分量驱动一阶弯曲模态：各段斜率随离根距离线性增加，按原段长重建位置，再重算速度。不是帧间滤波。
- `h3a-c/d` 两轮 7 点写回字节一致。左右发梢最大切向滞后 5.18/5.24 mm，急停回摆 3.79/3.82 mm，结束残差均 <0.022 mm。主卷 25–70 环 XZ 有向扫掠面积比 0.9980–1.0008，弯角最大变化 0.608°、弧长变化 ≤0.044%、局部段长变化 ≤1.58%，法线和发流逐帧最大转角 <2.37°。每个展示 tick，4,352 面含碎发对头/躯干及耳区 1,470 面离散复查，0 接触，最小间隙 1.884/30.260/4.264 mm。耳区面号按筛选后编号。未测连续穿越、发束间碰撞、真实材料扭转、其他动作或动态皮肤接触遮挡；无运行时碰撞响应。
- `h3b-a` 近景 tick 64 连拍与单拍有 73 像素灰度差 ≥3。`h3-seek`、`h3-isolate`、`h3-history` 排除裙子和卷发：关闭卷发后差值逐通道相同，差异集中于眼部。睫毛和眼影透明网格中心相距 0.102 展示单位，转身中深度次序反转；[转身材质](src/portrait.rs) 对睫毛设置 0.11 浮点排序偏移（当前 Bevy 光栅整数偏移仍为零）。`h3-sort` 复测整图差异 0，未改静态路径。
- `h3b-b/curls.mp4`：原材质近景 `curl-turn`，左右均为实时 H2 + R4，左卷发刚性、右动态。两轮各 165 回执，121 帧，原速和 1/3 速共 484 帧。静止 RGB 一致；灰度差 ≥8 峰值 4,014 像素 @64，末帧 35；@64 关闭投影仍有 1,877 像素响应，另有 2,228 个仅投影显著变化的像素，不等于光照物理标定。`h3-final` 两侧独立 seek 与连拍 RGB 一致，故意错帧被拒绝。`h3-pre`、`r4-after-curls` 旧机位视频与 R4 字节一致，后者 121 张 PNG 也完全一致。H1/H2a/X1b、交互重建专项、默认/可选 27/30 项 Rust 与 31 项 Python 通过。仍是 CPU f64 与整发 Mesh 上传，llvmpipe 仅验证功能，不推断实机成本或帕累托改进。

## H3c/d · 刘海与两侧鬓发

用户认可 `h3b-b/curls.mp4` 右侧。`54bae2f` 工作树和 P0 输入，仓库根目录，沿用 R2 的 T/D 和 H3a/b 的依赖，新输出目录：

```sh
python3 -B demos/hs2_head/tools/verify_fringe.py --output "$D/h3c-new"
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_curl_view.py --fringe --binary "$T/hs2_head" --output "$D/h3d-new"
```

- [生成器](tools/realtime_bangs.py)的三片外层 22 行、73/14/14 列，内层末 6/12/12 行，每片 8 条 9×2 碎发。`h3c-rest` 实际面复查：头部与发根前两段原有接合 157/26/28 对；其余最小间距 1.424/0.549/0.896 mm。按原资产保留接合，不把贴头发片当自由落体。[实现](src/realtime/tail/fringe.rs)沿用 240 Hz，头部角速度差驱动相对偏航弹簧，频率参数 68/44/44 rad/s，世界米换回头部局部坐标。按高度平滑加权，外层、内层及碎发共用同一变形场，切线按雅可比、法线按逆转置更新。仅试验绕竖轴转身的受限自由度，不支持任意骨骼或主动接触响应。
- `h3c-a` 速度衰减率为频率参数的 0.48 倍，负 X 鬓发停车后第二次反向摆动 1.24 mm；仅改为 0.86 倍后为 0.47 mm。`h3c-c/d` [几何复验](tools/verify_fringe.py)两轮 `fringe.f32` 字节相同，小端 `[121,3428,9]`，局部展示位置/法线/切线 XYZ。发梢末行中心转身滞后 1.18/2.24/2.14 mm、急停回摆 1.18/2.24/2.14 mm；外层纵向段长及内外厚度变化均 <1.34%，碎发锚点仍距第 13 行约 0.4 mm。各帧根部接合数不变，非根部对头最小间距 1.290/0.518/0.871 mm，对耳区及动态卷发分别 ≥40.57/27.60 mm。无采样新增穿插，不覆盖发片彼此、全包裹或 CCD。
- **静态遮挡 MEASURED**：`h3c-d/occlusion.csv`。在 9,272 个正面头部顶点中，816 个离发片顶点 <5 mm，34 个在 31/32/61/62 至少一帧距离增加 >1 mm。对这 34 点每点 96 条余弦半球射线，45 mm 衰减，保持其他毛发相同、仅替换刘海和鬓发。@32 顶点 9314 遮挡估计 0.478→0.263，原贴图最近纹素 0.475。非原烘焙采样/滤波，非屏幕误差；未改皮肤着色。下一步先查该点可见性和实际像素残差。
- `h3d-a/b` 原材质 portrait，左右都在线求解并开卷发，右侧加 `--dynamic-fringe`，各侧 165 回执、121 张图，两个 484 帧视频字节相同。静止 RGB 一致；灰度差 ≥8 急停峰值 5,026 像素 @61，末帧 0，@64 独立 seek 两侧均无显著差异，关投影仍有 1,056 变化像素。`h3b-after-fringe` 复现认可卷发视频哈希。Rust 默认/可选 28/31、Python 34 项与 `x1b-fringe` 通过。软件 Vulkan 只证明功能。

## R5a · 裙摆逐色调度与依赖验证

`54bae2f` 工作树、P0 原 GLB、R4 日志 `r4-b/live.log`。从仓库根运行，使用当前 Rust 工具链已构建的 debug `glam`（沿用 R2 可选版构建，可用 `--deps` 指定 `debug/deps`），输出须新目录：

```sh
python3 -B demos/hs2_head/tools/verify_skirt_schedule.py --output output/hs2_physics/r5a-new
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test_physics*.py'
```

- [探针](tools/verify_skirt_schedule.py)按 C1 局部首次出现顺序焊接 1,135→1,113 点，2,122 面、42 腰点。米制 TRS 经 Python 计算转 f32，仅作静止拓扑输入。临时 rustc 执行生产 `prepare/{mesh,bending}.rs` 建边、铰链和独立 first-fit 着色；Python 按无向边排序、保留首面方向及对顶点顺序，用位掩码复核全部元组和范围（含挂点）。`solver/tick.rs` 先 S 后 B，无 tether；每子步清 λ，四轮沿用各自重排槽。只算内部约束，不动挂点、稳定、预测、接触、速度和分缝输出。
- 每轮 S0–9：3,235 条，55 组，空 285；B0–20：3,131 条，61 组，空 773。共 1,058/7,424 槽越界（14.25%），另 42 条纯挂点拉伸，不等同 GPU 空闲时间。最小 B20 仅 1/64。每对相邻色至少共享 2 个自由点（含跨轮）；只计自由点的最长依赖链已达 124/124 阶段，不能把相邻色直接铺平并行。`report.json` 含链和共享点，`summary.txt` 逐色列出起点、数量、组数和尾空。
- **优先候选 tail64**：将原本各一组的 S7–9（60/14/2）和 B15–20（43/27/17/5/2/1）各在一个 64 线程组内按色循环。每轮 31→24 dispatch、116→109 组，增加 7 次组内同步，仍空 1,058 槽。每 60 Hz tick 24×4 轮，内部 dispatch 2,976→2,304（−22.6%）。整轮或四轮同组可降到 96 或 24，但最大 9 组变 1 组；每子步按组宽跨步循环的串行批数 124→464（宽 128/256 整轮为 260/156，尾空更大），不是耗时预测。
- 现有动态 uniform 一次仅选一色，合并需一次绑定多段范围，保持 `start + local` 与 λ 对应。storage 粒子逐色用 `storageBarrier()`，空线程和无效约束只跳过计算，不能提前退出同步；`workgroupBarrier()` 只覆盖组内共享内存，两者均不能跨组。全缓存 Particle 或 `array<vec3<f32>>` 步长 16，需 17,808 B，超 wgpu 默认 16,384 B；标量紧排 XYZ 13,356 B 还需装载、组同步与写回，逆质量和 25,464 B λ 可留 storage。优先不缓存；设备限制、管线或范围不满足时保留逐色路径。
- `r5a-pilot` 铺平反例先报次序错，改为先查同阶段冲突。`r5a-a/b` 摘要字节相同、JSON 除命令一致，顺序哈希 `bfaaf6b7…`。8 种调度每子步 75,976 次粒子访问逐点槽序相同；漏同步、错 barrier、铺平、换色、错 λ、跨组、漏尾均拒绝（粒子 482 同阶段冲突、244 跨组）。Python 26 项通过。仅静态调度 PASS，未运行 GPU、无 `/dev/dri`，不证明浮点、视觉等价或提速。

## R5b · 单工作组尾色融合（可选）

`54bae2f` 工作树，P0 GLB，沿用 R2 的 T/D 和 H3 的 Python 依赖。`r2-b` 提供原夹具和两条轨迹，`r4-b` 提供原材质截图。仓库根执行，输出均用新目录：

```sh
cargo test --locked -p bevy_cloth --lib tail64 -- --include-ignored --nocapture
cargo build --locked -p bevy_cloth --example hs2-skirt
python3 -B demos/hs2_head/tools/verify_skirt_schedule.py --output "$D/r5b-topology-new"
python3 -B demos/hs2_head/tools/verify_skirt_tail64.py --binary "$T/examples/hs2-skirt" --reference "$D/r2-b" --output "$D/r5b-num-new"
cargo test --locked -p hs2_head --features bevy_cloth split_output_gpu -- --ignored --nocapture
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_skirt_tail64.py --online --binary "$T/hs2_head" --reference "$D/r4-b" --output "$D/r5b-live-new"
```

- `ClothGsTail64` 仅创建时选择；示例 `gs-tail64`，在线 `--live-skirt --skirt-tail64`，空格重建沿用选择。默认仍逐色。拉伸、弯曲独立检查最后一个多组颜色之后的连续 2–9 色，每色 1–64 条。首槽保留 start/count，后两个 u32 各从低字节起装四个后续计数，0 结束；不加绑定、缓存或跨组同步。专用管线按需排队，范围不合或管线不可用时原槽仍可逐色解。两入口复用单约束算式，按原色累加 start，粒子和 λ 仍按原槽。空线程、零质量或退化约束只跳过计算，所有 64 线程在相邻色之间执行 `storageBarrier()`。不改挂点、接触、24×4、刚体回执或输出顺序。
- `r5b-static` 摘要与 R5a 字节一致。`r5b-reg/sweep.log`：[隔离探针](../../bevy_cloth/src/solver/tick/tail64_test.rs)将两动作 @31/60/64 的 R2 世界位置重放给生产 sweep，不冒充完整子步。每次比较初始清零、四轮和下一次清零共 6 份 GPU 快照；1,113 个位置和逆质量、3,235/3,131 个 λ 逐位相同，清零后位置不变。故意漏 B20 首轮即检出。另测 64/65、超容量、断档、零计数、未融合回退、错序和预热单粒子差异。
- `r5b-num-a` 复用几何检查时缺 `name`，补字段后 `r5b-num-b/report.json` PASS。llvmpipe Vulkan，两动作各自重跑逐色/融合各 165 tick。含初态和预热的 166×1,113 个 XYZ 每动作与逐色、R2 轨迹逐位相同，最大/RMS 0 mm。急停/平滑峰值绝对应变 4.734/4.281%，最大面积损失 7.782/6.942%；四条轨迹各 121 帧对躯干、上衣及非邻接裙面均无采样交叉。是最终网格离散检查，不是接触冲量、CCD 或材料真值。
- [验收脚本](tools/verify_skirt_tail64.py)检查每个已记录 batch 1–165 的实际管线选择。逐色 0/0，融合 3/6；结合 R5a 拓扑与记录器，内部 dispatch 2,976→2,304、组数 11,136→10,464、增加 672 次组内屏障/tick，非硬件计数器。`r5b-reg` 库 193 项、Python 36 项和 `rigid_sync` 通过；`r5b-head` 默认/可选 28/31 项、候选交互重建及分缝专项通过。候选 1,135 点分缝对逐色 1,113 点直接输出最大位置误差 3.59e−7 m，法线/切线 0.000823/0.000677。

- `r5b-live-a/motion.mp4` 原材质全身 A/B（左逐色，右融合；原速和 1/3 速，解码 484 帧）。两侧各 165 回执、121 帧发布和请求，384×448 单采样 PNG 均与 `r4-b` 逐字节相同。`r5b-h3d/report.json` 另按 `portrait` 加 `--dynamic-curls --dynamic-fringe --skirt-tail64` 复拍，121 帧 RGB 与用户认可的 `h3d-b/moving` 相同。仅急停在线拍摄，平滑为示例 GPU 轨迹。无 `/dev/dri`，未验证实机提速或跨设备逐位一致；保留逐色默认，实机同配置交错 A/B 比较整 tick 和整帧后再决定。

## R5c · 刚体常量批上传 PASS（实机性能 BLOCKED）

- `solver/rigid_batch.rs` 只比较批内全部 1–64 个平移和四元数的分量位，不以首尾相同推断中间静止。常量批保留整批容量，只写首矩阵，两个动态偏移都用 0；与前一常量批逐位相同时只更新序号。移动批恢复完整步长并使常量缓存失效。仍走 24 子步、两次接触和 4 轮内部约束，静止时**不休眠**。多一次 CPU 比较，保留每实体一个姿态键；非恒定输入仍需完整上传。
- 复用 R5b 两条 `verify_skirt_tail64.py` 命令（新输出目录，报告保留 R5b 实验名，新增 `uniforms`）。`r5c-num-a` 两动作逐色和融合均与 R2 逐位相同；`r5c-live-a` 两侧各 121 帧 RGB 与 R4 相同，视频与 R5b 字节相同。不重复视觉验收。含序号 0，实测设备 stride=64，0/106 各写 64 B，76–105 写 24×64 B，其余复用。相对旧全写规则每条动作 166→32 次、254,976→46,208 B，指传给 `write_buffer` 的数据，不是总上传量或 GPU 耗时。`r5c-reg` 库 194 项及 `rigid_sync` 通过；检查中间单点变化、符号零、错切换和丢样。
- H3e 复验脚本改用现有 `--contact-probe`，清除继承的 debug 覆盖，校验日志及射线样本的索引、唯一性与有符号差值。`h3e-cli` 四帧四模式统计与 `h3e-a` 完全一致，仍为 MEASURED。

## H4 · 平滑转身，完整在线角色

`54bae2f` 工作树、原 P0 资产，R2 的 T/D 和 H3 的 Python 环境。`--smooth-turn` 仅改变驱动：同样 tick 30–60 绕 +Y 旋转 60°，相位 `3u²−2u³`，首尾角速度为零，中途峰值 180°/s。头发按 240 Hz、挂点和刚体接触按 1,440 Hz 采样，60 Hz 同步发布。禁与旧 `--skirt-trace` 混用。不改已认可的模拟参数、光照或材质。不是骨骼动作。

**独立重拍视频（Linux，仓库根目录）。** 需可用的图形后端、NumPy、Pillow 和带 libx264 的 PyAV。无需历史报告。下面两条拍摄命令可任选一条，每次使用新目录；成功后查看该目录的 `smooth.mp4` 和 `report.json`。直接运行动态链接的程序时，需让加载器找到 Bevy 和 Rust 的动态库。

```sh
D=output/hs2_physics
T=${CARGO_TARGET_DIR:-target}/debug
cargo build --locked -p hs2_head --features bevy_cloth
export LD_LIBRARY_PATH="$T/deps:$(rustc --print target-libdir)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -B demos/hs2_head/tools/verify_smooth_view.py --binary "$T/hs2_head" --view motion --output "$D/h4-motion-new"
python3 -B demos/hs2_head/tools/verify_smooth_view.py --binary "$T/hs2_head" --view portrait --output "$D/h4-portrait-new"
```

**复核运动、几何和反例。** 只有下面第二条依赖 R2 的 `report.json`、`smooth-24x4.f32` 和 `torso.bin`，如重新生成过 R2，替换 `r2-b` 为对应目录。几何探针会构建测试程序，随后若要重拍，请重新执行上面的构建命令。

```sh
D=output/hs2_physics
python3 -B demos/hs2_head/tools/verify_physics.py motion --output "$D/p1-smooth-new"
python3 -B demos/hs2_head/tools/verify_smooth.py --reference "$D/r2-b" --output "$D/h4-probe-new"
python3 -B -m unittest discover -s demos/hs2_head/tools -p 'test*.py'
```

- `p1-smooth` 4 种轨迹 × 4 种渲染节奏。`h4-probe-a`（离线复核 `h4-check-a`）与 `h4-probe-b` 的 9 份几何、接触与读回文件哈希相同。马尾 13 束末环平均切向滞后 23.850 mm @40、停后回摆 14.288 mm @61，末帧单束最大偏移 0.393 mm。卷发两侧滞后 4.192/4.252 mm，回摆 2.204/2.207 mm。刘海、两鬓滞后 0.415/1.114/1.066 mm；平滑驱动不套用急停冲击的 0.5 mm 下限，用偏航二阶差分独立重算受迫角响应，逐点最大误差 0.00000421 mm 以下（限 0.0003 mm）。原急停门槛不变。
- 121 帧最终马尾与卷发面到头、耳区、躯干、静态上衣均未检出接触；最近上衣 14.026 mm @64（马尾）、25.324 mm（卷发）。刘海鬓发保留原根部接合，对头部非根最近 0.535 mm，无新增相交。不是主动发衣响应或连续碰撞。
- `split_output_gpu` 真实 GLB 读取分缝网格（尾色）对同步焊接网格（逐色），最大差 0.3585 µm，腰点 <0.4 µm。跨输入对 R2 示例最大差 0.02632 mm @106 顶点 1126（限 0.1 mm）。22 对缝闭合、峰值应变 4.287%、最大面积损失 6.931%、末半秒步长 RMS 0.00421 mm；121 帧最终面无躯干、上衣或非邻接裙面交叉。90 ms 注入、暂停恢复及重建通过，不是实际窗口或重建后全粒子逐位验证。
- `h4-motion-a` / `h4-portrait-a` 各自左侧原始刚性，右侧动态全发及在线裙子（逐色 GS 24×4，45 tick 重力预热），故裙子静止时也可能有下垂差异。两侧各 121 张 384×448 原材质截图，右侧 165 次回执。各 484 帧 60 fps；近景 @40 独立 seek 显著差 0。`h4-reg` 默认/可选 Rust 29/32、Python 41 项通过，另拒绝错静帧、冻结、错误 seek 和刚性漂移。仅 llvmpipe Vulkan 功能验证，未测目标卡速度。下一次复验使用新目录。

## R6 · 刚体接触 BVH 重复工作

沿用 R2 的 T/D、夹具与工具环境，`54bae2f` 工作树，输出均用新目录：

```sh
python3 -B demos/hs2_head/tools/verify_skirt_bvh.py --reference "$D/r2-b" --output "$D/r6a-new"
cargo build --locked -p bevy_cloth --example hs2-skirt
python3 -B demos/hs2_head/tools/verify_skirt_tail64.py --direct --binary "$T/examples/hs2-skirt" --reference "$D/r2-b" --output "$D/r6b-num-new"
HS2_DIRECT_BVH_PROBE=1 python3 -B demos/hs2_head/tools/verify_smooth.py --reference "$D/r2-b" --output "$D/r6b-h4-new"
cargo build --locked -p hs2_head --features bevy_cloth
python3 -B demos/hs2_head/tools/verify_skirt_tail64.py --direct --online --binary "$T/hs2_head" --reference "$D/r4-b" --output "$D/r6b-live-new"
for view in motion portrait; do
  python3 -B demos/hs2_head/tools/verify_smooth_view.py --view "$view" --direct-reference "$D/h4-$view-a" --binary "$T/hs2_head" --output "$D/r6b-$view-new"
done
```

- `r6a-a/b`：对 R2 两条轨迹的 166 帧末端（含初态和预热）各 1,071 个自由粒子，用静止躯干 30,304 面构建生产 BVH2（36,593 节点，深度 32）。隔离 GPU 探针复用查询着色器插入私有计数器。共 355,572 次查询，原遍历、直接下降和上一帧命中面提示的最近点、距离平方、重心、法线、面 ID 和状态逐位相同，重复两轮相同。额外验证远分支胜出、等距取左、越界提示及数据损坏反例。不是子步接触输入或 GPU 时间。
- 急停/平滑直接下降的包围盒距离计算减少 26.776/26.775%，出栈减少 61.87/61.87%，访问节点和三角形次数不变。上一帧面提示（每次重新求距作为上界而非强取旧面）减少约 35.41% 包围盒计算、24.17% 三角测试（含提示开销）；命中面跨帧相同约 86.81/87.92%。提示需额外状态、处理多碰撞体和替换，不据此跳过接触，暂不接入运行时。
- `r6b-num-a`：创建时添加 `ClothRigidDirectBvh`，demo 为 `--live-skirt --skirt-direct-bvh`，示例为 `gs-direct`。仅刚体批稳定和预测后接触启用；父节点已检验近子节点且尚未更新最近距，可直接下降。延后访问的远子节点仍需出栈重检，保留原等距、溢出与面法向规则。不减面、不增加绑定，默认仍出栈。两动作各 165 批逐色 24×4 全求解与 R2 及本次对照逐位相同。`r6b-h4` 同时开启尾色的实际分缝读回与 `h4-probe-b` 相同，慢帧暂停恢复重建通过。`r6-reg` 库 194 项、可选 demo 32 项、Python 42 项和 `rigid_sync` 通过。实机成本 BLOCKED；分支、寄存器和编译器差异需要同卡计时。

- `r6c-a/b`：同一 `verify_skirt_bvh.py` 新增组合与错面反例，隔离查询两轮结果相同。直接下降 + 前一帧面上界相对原遍历少约 54.20% 包围盒距离、24.17% 三角测试、87.98% 出栈。将提示 ID 平移半个面表模拟失效，仍逐位命中，但三角测试反增约 7.40%。未在多碰撞体场景或实际子步验证提示，不启用该缓存。

## 历史实验设计（非待办）

下表保留最初的假设、依赖关系和验收思路，便于理解实验编号。实际采用的方法和测量结果以上文各节为准。未开展的方向（如 C3）不表示本项目仍需实现，也不构成自动执行指令。

| 编号 / 前置 | 最小实验 | 自动验收重点 |
|---|---|---|
| P1 / P0 | 固定时钟、米制姿态采样和回放。先用解析刚体轨迹驱动整人及代理。 | 同一物理 tick 在不同渲染节奏下得到相同输入；挂点和碰撞体同一子步采样；重置后与新建一致。 |
| H1 / P0 | 从 [发束生成器](tools/realtime_locks.py) 保留中心线、截面标架及碎发绑定。先用原始环重建，再试降采样加局部残差。 | 静止和已知刚体变换对照独立变换原网格；检查位置、法线、发流切线、发圈连续性。索引、UV、`tangent.w` 标志不变。加非刚性弯曲反例，防止只复制源网格。 |
| H2 / H1、P1 | 13 束马尾，先试每束 16 点。距离、局部静止形状、重力、阻尼、根部方向；与刚性跟随对照。 | 根部误差、长度误差、急停滞后与回摆、静置漂移、发束体积；区分零变形还原与重力下平衡。渲染验证主通道和阴影都跟随。 |
| C1 / P0 | 裙子先验证渲染顶点到候选粒子的多对一映射，再测固定腰线下垂。 | 腰线、接缝、自由端下落、伸长和面积变化。复用现有 XPBD，保持原 UV 与法线拆分；不能直接把每个 GLB 顶点当独立粒子。 |
| C2 / C1、P1 | 移动腰线与骨盆、大腿代理。对照 Colored GS / Jacobi，材料校准后再比 VBD。 | 同一运动和接触下比较误差、抖动、实际调度次数和总耗时；先定位拓扑高价顶点与小批次，再决定是否重网格化。 |
| X1 / H2 或 C2 | 先用球、胶囊做相对运动接触；只在反例需要时增加局部 SDF、BVH 或扫掠。 | 解析距离和已知穿越用例；另对**最终渲染几何**复查人体穿插。记录厚度、摩擦滑移、最长连续穿透和修正后再穿透。 |
| H3 / H2、X1 | 耳前卷发比较低频骨架加卷曲残差与直接曲杆；再做刘海和鬓发。 | 曲率、卷曲方向、耳周间隙、截面翻转和高光跳变；刘海移开后检查静态接触遮挡残留。不要按发束外接半径强制分离静止造型。 |
| C3 / C2、X1、动画资产 | 真正的蒙皮姿态、行走和下蹲；按失败用例增加裙子自接触、上衣参考姿态及局部自由度。 | 检查层间交叉、接缝、贴身偏移及表面相对速度。粒子接触通过不等于点面、边边无穿透。无绑定资产则本项明确阻塞。 |
| R / 有通过的动态基线 | 每次只改一个变量：点数、子步、接触、求解调度、CPU/GPU 分工或休眠。 | 保留可复现实验中未被支配的配置；回放未参与调参的动作再决定是否推荐。不得改变现有默认路径来掩盖退化。 |

## 自动验证约定

### 输入、对照与失败定位

- 物理固定 60 Hz，子步细分 tick。首组独立用例：静置 600 tick；绕固定轴从 0 转到 60° 后急停；竖直位移 50 mm 后停止。P1 固化轴、枢轴、曲线和 tick 区间，给轨迹版本号。分别按 30/60/120 FPS 和漏帧序列喂入，按相同物理时刻比较，不按墙钟或截图编号比较。另测瞬移重置。
- 先做解析或独立几何对照，再做 CPU/GPU 一致性。至少覆盖零重力静止、无接触自由运动、已知刚体变换、单一碰撞。动态用例必须检测到输入运动和自由端相对运动；冻结模拟、漏 tick、漏碰撞体都不能凭零误差过关。
- 每项先写明量纲、采样集合、预期关系和判据，再看候选结果。索引、计数、标志位精确比较；浮点容差由尺度、解析解或独立重复基线确定并版本化。尚无可靠阈值时只报告，不自动判优或放宽门槛。
- 自动选首个坏 tick、最差 tick 及前后帧；输出部件、粒子/三角形 ID、期望值与实际值。依次检查姿态与单位 → 绑定 → 预测 → 接触 → 内部约束 → 几何写回。缩到最小失败动作，补反例再修；复跑失败项和已通过的相关项。
- 图像检查复用 [既有回归](tools/verify_realtime.py) 和 [几何检查](tools/check_realtime_geometry.py) 的机位、读回及双向相交方法。静帧累积期间冻结物理；运动序列每帧单采样。自动导出同机位 A/B、差图和短序列，补马尾背视与裙摆全景。图像差值可查回归，不能代替自然度判断。

### 报告和自动推进

每次运行使用新目录，至少写 `report.json` 和可读摘要。记录实验编号、代码版本与工作树差异标识、资产哈希、命令、动作与配置、实际 tick 数、后端/设备、指标与单位、判据、最差样本、失败原因和复现入口。诊断读回、图片和原始计时序列按需保存。沿用 `verify_realtime.py` 的离线复核方式，由 agent 从运行目录自动复核和归档。

| 状态 | 判定与下一步 |
|---|---|
| `PASS` | 该项必需样本齐全且全部过关。只标记已验证的层次；在本批内继续下一检查。 |
| `FAIL` | 判据失败、非有限值、样本缺失或报告损坏。返回非零，保留首个反例，自动定位并复测，不推进依赖项。 |
| `BLOCKED` | 缺资产、硬件、权限或工具。返回非零，写明缺项；能独立完成的检查继续。记录未覆盖的验证范围，不把复验转交给用户。 |
| `MEASURED` | 有数据但无可靠判据，或差异落在噪声内。保留数据，不能据此宣布通过或性能提升。 |

只在本批必需检查全部 `PASS` 时返回成功。编译、CPU 数值、GPU 数值、图像、实机性能分别记录。软件 Vulkan 可验证功能，不代表目标显卡。无人值守运行设超时、最大配置数和重试上限；同一原因反复失败时停止该分支，报告最小问题，不无限重跑。

### 性能与帕累托判定

1. 同设备、驱动、构建、分辨率、渲染配置、动作与模拟时长。预热后交错重复 A/B，保存样本数、漏测数、P50/P95 和峰值所在 tick。先小规模筛选，候选再长跑。实际推进不足、漏样本或开启调试读回时不得据此宣称提速。
2. 分开测 CPU、碰撞准备/蒙皮/BVH、求解、网格重建、上传和开关物理后的整帧差异。现有 `--bench-frames` 是同步整帧墙钟；`ClothGpuTimings` 的整 tick 不含碰撞体更新与网格输出，两者不能互代。无时间戳时不伪造 GPU 毫秒数。
3. 先剔除质量硬门槛失败者。用基线对自身重复测量估计噪声；所有约定质量和成本指标均未显著变差，且至少一项改善超过噪声，才记录为帕累托改进。质量与成本同时增加是取舍。静态无物理版本只作外观和增量成本基线，不能拿来比较动态质量。

**最终视觉验收**：由 agent 准备可直接观看的回放和少量同机位对照，标出尚未覆盖的动作与设备；用户只判断最终效果。新增自动检查要先证明能抓住故意制造的错误。
