# mujoco-quadrotor

[整体架构](docs/architecture.md) · [渐进式动力学](docs/dynamics.md) · [开发路线](docs/roadmap.md) · [主规格](openspec/specs/)

用 MuJoCo 验证四旋翼动力学。使用 Python 3.10 或更高版本，在项目根目录执行

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
python -c 'import quadrotor'
```

开发时可改用 `python -m pip install -e '.[test]'`。

## L0 参数与坐标

参考 [iFlight Nazgul Evoque F5 V2 O4 6S HD](https://shop.iflight.com/iflight-quads-cat25/freestyle-quads-cat29/Nazgul-Evoque-F5-V2-6S-O4-HD-Pro2260) 的起飞质量 0.695 kg（含 1480 mAh 电池）和轴距 0.223 m。模型采用对称 X 布局。橙色端为机头，四个圆盘只标记旋翼位置。质心估计在几何中心。

[模型文件](src/quadrotor/l0.xml) 显式指定惯量。估算时将中央部分视为 0.575 kg、长宽高分别为 0.15、0.05、0.05 m 的均匀长方体，四个电机视为各 0.030 kg 的点质量，位于 (±a, ±a, 0)，a = 0.223/(2√2) m。对每个轴，长方体贡献为质量乘另外两边的平方和再除以 12，电机对 X、Y、Z 轴的贡献分别为 0.12a²、0.12a²、0.24a²（kg·m²）。这些惯量未经实机校准。

世界系 Z 向上，机体系 X 前、Y 左、Z 上，均为右手系。状态包括仿真时间（s）、世界位置（m）、机体到世界的四元数（w,x,y,z）、世界线速度（m/s）和机体角速度（rad/s）。输入按机体 +Z 推力（N）、绕机体 X、Y、Z 的力矩（N·m）排列。L0 直接在质心施力，忽略电机延迟、饱和和空气阻力。

## 运行与验证

默认从 2 m 高度水平静止开始，以恒定推力 mg 开环悬停。命令结束时输出 JSON 末状态。步长单位为秒，默认 0.0005。桌面窗口按墙钟限速，关闭窗口可提前结束。

```bash
python -m quadrotor --headless --steps 2000
python -m quadrotor --viewer --steps 20000 --dt 0.0005
python -m pytest -q
```

自定义输入可直接使用 Python API。以下示例从默认初态自由落体 0.2 秒。

```python
from quadrotor import Simulation
from quadrotor.runtime import run

sim = Simulation()
history = []
final = run(sim, [(0, 0, 0, 0)] * 400, observe=history.append)
print(final.position)
sim.reset()
```

也可在控制循环中读取 `sim.state`，调用 `sim.step(command)` 获取下一步状态。复位时可传入 `State` 指定初始位姿和速度，仿真时间归零。

桌面集成测试默认跳过。在有显示器的 Linux 环境中执行

```bash
QUADROTOR_DESKTOP=1 python -m pytest -q tests/test_runtime.py -k desktop
```

安装了 Xvfb、xauth 和软件 OpenGL 的服务器可以在上述命令的 python 前加 `xvfb-run -a`。纯无窗口仿真无需这些组件。

桌面模式使用 GLFW 和 MuJoCo 渲染器，镜头跟随机体。按 Esc 或关闭窗口可退出。如果 Linux 上的 Conda 环境加载 Mesa 的 swrast 失败，且系统已有对应驱动，可尝试仅对当前命令使用系统 C++ 运行库（以下路径适用于本次验证的 x86-64 Ubuntu 环境）。

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m quadrotor --viewer --steps 20000
```

## L1 独立旋翼与控制分配

默认模型仍为 L0。显式选择 L1 后，悬停示例通过四桨分配产生相同的总推力。

```bash
python -m quadrotor --model L1 --headless --steps 2000
python -m quadrotor --model L1 --viewer --steps 20000
```

```python
from quadrotor import Simulation, RotorParameters

sim = Simulation(level="L1", rotor_params=RotorParameters(omega_max=3000))
sim.step([6.81795, 0, 0, 0])  # N, N·m, N·m, N·m
print(sim.last_rotors.thrusts)  # 每桨约 1.70449 N
sim.step_rotors([1000, 0, 0, 0])  # 前左、前右、后左、后右，rad/s
print(sim.last_rotors.actual)
```

每次调用推进一个物理步。last_rotors 提供实际转速 speeds、各桨推力 thrusts、限幅标志 saturated、实际总推力和三轴力矩 actual。自动分配时 residual 为目标减实际，直接转速模式下为 None。超限时各桨独立截断，其他桨不补偿。复位会清空快照。

[默认参数](docs/dynamics.md)为验证用假设，未做实机标定。转速瞬时生效，圆盘仅标示桨位。示例为开环控制。

## 串级闭环控制

运行无窗口位置恢复示例：

```bash
python examples/closed_loop.py
```

有显示器时可实时观看相同的 PID 位置恢复过程：

```bash
python examples/closed_loop.py --viewer
```

默认从 (0.3, −0.3, 2.2) m 飞向 (0, 0, 2) m，运行 10 秒；`--steps 40000` 可运行 20 秒，按 Esc 或关闭窗口可提前结束。窗口镜头跟随机体，结束后终端输出最终位置和速度。

`quadrotor.control` 提供数值状态、目标、控制参数和可独立使用的角速度、姿态、定高及水平位置层；`quadrotor.closed_loop.ClosedLoop` 将控制器连接到仿真，每物理步传入上一步 L1 分配残差。复位使用 `loop.reset(initial)`，目标用世界位置（m）及偏航（rad）构造 `Reference`。默认物理步 0.0005 s，位置和高度、姿态、角速度分别以 100、250、1000 Hz 更新。推力和力矩分别以 N、N·m 表示。

默认质量 0.695 kg，重力 9.81 m/s²，最大倾角 0.5 rad、角速度 (3,3,2) rad/s、力矩 (0.35,0.35,0.08) N·m、总推力 15 N。位置环 P/D 增益为 2/2.5，定高 P/D/I 为 4/3/0.2，姿态 P 为 (5,5,3)，角速度 P/I/D 为 (0.025,0.025,0.015)/(0.004,0.004,0.002)/(0,0,0)。这些是仿真整定值，不是实机标定；仅验证小扰动恢复，未证明大范围飞行稳定性。
