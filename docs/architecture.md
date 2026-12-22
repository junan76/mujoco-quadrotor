# 四旋翼仿真平台架构

目标是让同一套实验能替换飞控算法或动力学模型，并能在桌面观察、在服务器重放。当前可调用接口见 [README](../README.md)，验收依据见 [主规格](../openspec/specs/)。以下分别说明现状和目标。

## 当前运行路径

`python -m quadrotor` 创建 Simulation，按机体重量生成恒定推力序列。runtime.run 每步取一条指令，调用 step，再把独立的 State 快照交给可选的 observe 回调。reset 恢复位姿与速度，清除输入并将时间归零。控制实验也可以自行循环调用 step。

- 输入为机体坐标下的 [T, τx, τy, τz]。L0 直接作用于质心。
- L1 可用 step 自动分配，或用 step_rotors 输入四桨转速。RotorModel 从模型读取各桨相对质心的位置。对第 i 桨，分配矩阵列为 [1, yᵢ, −xᵢ, sᵢ k_m/k_f]。求解后独立截断推力，正向模型用力臂叉乘和反扭矩重算实际载荷，每步只写入一次质心执行器。last_rotors 保存最近一次不可变快照，复位后为 None。
- 输出依次为时间、位置、四元数、线速度和角速度。字段、单位与坐标系见[动力学文档](dynamics.md)。
- 默认无窗口运行。桌面模式在调用线程中用 GLFW 管理窗口和 OpenGL 资源，用 MuJoCo 绘制跟随视角。选择同步释放资源是为了避免退出时渲染线程仍在工作。关闭窗口或按 Esc 返回末状态。

## 目标闭环

下图包含尚待实施的模块。实验入口负责初态、参考轨迹、运行时长及采样记录。控制器只接触数值状态与目标，评估模块可单独读取仿真真值。

```text
reference -> position -> attitude -> body rate -> [T, torque]
                 ^          ^           ^              |
                 +----------+-----------+              |
                            |                          v
                       state estimate            allocation
                            ^                          |
                         sensors                       v
                            ^                    motor / rotor
                            |                          |
                            +--- ground truth <- MuJoCo + external forces
                                      |
                                      +--> viewer / logger / metrics
```

L0 从总推力与力矩直接进入刚体。L1 可经控制分配换算到各旋翼，也可让算法直接给出四路指令。早期控制器使用真值，研究估计误差时再接入传感器和估计器。

计划中的控制器在实验前 reset，每次 update(state, reference, dt) 使用本层实际采样周期并输出对应层的目标。先用 Python 验证，再评估 pybind11 适配 C++。跨语言边界传递固定顺序、单位一致的双精度数据，避免控制器依赖 MuJoCo 内存布局。具体绑定和命令类型待接口验证后确定。

## 时间调度

当前物理步长默认 0.0005 s。桌面按墙钟限速，显示目标约 60 Hz，渲染落后允许少画帧，仍顺序执行全部物理步。无窗口模式不等待墙钟。

规划中的初始频率如下。以 2000 Hz 物理步为基准，按整数步触发控制层，在两次更新之间保持上次输出。更改步长时需重新核对各层周期。

| 层 | 目标频率 | 物理步间隔 |
|---|---:|---:|
| 轨迹与位置 | 100 Hz | 20 |
| 姿态 | 250 Hz | 8 |
| 角速度 | 1000 Hz | 2 |

## 目录演进

当前包位于 src/quadrotor，核心在 `__init__.py`，命令行在 `__main__.py`，运行循环和显示分别在 runtime.py 与 display.py，l0.xml 随包安装。测试位于 tests。按[路线图](roadmap.md)引入实际功能时再拆分目录，保留公共导入路径和安装包内资产访问能力。

```text
assets/{models,scenes}       多机型与场景源文件
configs/{vehicles,controllers,experiments}
src/quadrotor/
  simulation/                引擎、时钟与执行循环
  dynamics/                  电机、旋翼与气动力
  controllers/               各层控制律及语言适配
  allocation/                总推力与力矩到旋翼指令
  sensors/                   测量、偏置与噪声
  estimation/                姿态及状态估计
  trajectory/                参考轨迹
  visualization/             窗口和绘图
  evaluation/                日志与评价指标
examples/                    可复现实验
tests/                       单元与集成测试
docs/                        跨变更设计和路线图
```
