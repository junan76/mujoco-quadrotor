# Proposal

## Why

验证自研飞控前，需要能用解析解检查的四旋翼模型，以便区分动力学错误与控制器错误。桌面调试和无显示器服务器实验还需要共享相同的仿真时序。

## What Changes

- 以 5 寸 6S 穿越机为参考，在 MuJoCo 中建立 L0 六自由度刚体，公开参数来源和简化假设。
- 提供 Python 状态读取、复位和逐步施加机体系总推力与力矩的接口。
- 提供桌面和无窗口运行入口，以自由落体、悬停、转动和跨模式轨迹对比验收。

## Capabilities

### New Capabilities

- `quadrotor-dynamics` — 四旋翼物理参数、状态和对外力的响应。
- `simulation-runtime` — 固定步长执行、复位与可选可视化。

### Modified Capabilities

无。

## Impact

新增 Python 包、MuJoCo 与 NumPy 依赖、MJCF 资产、测试和运行说明。后续旋翼模型和 Python/C++ 控制器可复用状态与输入约定。本次不实现电机、闭环控制、C++ 绑定或离屏视频。
