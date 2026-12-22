# 开发路线

目标是验证自研全栈飞控。优先打通从参考轨迹到旋翼的闭环，再用可重复实验判断增加物理细节的收益。下表中尚未实现的阶段均为候选变更，顺序可随实验需求调整。

| 阶段 | 变更 | 依赖与完成标志 |
|---|---|---|
| 已实现 | build-simulation-foundation | L0 解析测试通过，桌面与无窗口逐步轨迹一致 |
| 已实现 | add-rotor-dynamics | 在 L0 上引入 L1，验证分配、旋向、饱和及悬停 |
| 已实现 | add-cascaded-pid-controller | 基于 L1 逐层验证角速度、姿态、定高和位置恢复 |
| 已实现 | add-experiment-framework | 用基准控制器重放轨迹，输出误差、超调、调节时间和控制用量 |
| 已实现 | add-motor-dynamics | 在统一实验中比较 L1 与 L2 的阶跃响应 |
| 已实现 | add-aerodynamics | 对比 L3 静风、侧风与高速轨迹 |
| 已实现 | add-sensor-models | 接入测量和估计器，对比真值反馈与估计反馈 |
| 已实现 | add-system-uncertainty | 完善 L4，评估电压、时延、质量和电机差异的影响 |
| 已实现 | add-cpp-controller-support | 可选 C++ 角速度内环与 Python 基准逐步对照；外环仍为 Python |

实验框架稳定后，可用相同场景比较 PID、LQR、几何控制与 MPC。选择算法时先明确替换哪一层，以及哪些内环、执行器限制和采样周期保持一致。

## 维护方式

[架构](architecture.md)说明接口与模块边界，[动力学](dynamics.md)记录模型假设。新能力先在 openspec/changes 中定义验收条件，实施时更新相关文档，归档后以 [openspec/specs](../openspec/specs/) 查询已建立的行为。后续变更保留已有等级的测试，并单独报告需要显示器的测试结果。
