# Proposal

## Why

当前控制器只能以 Python 运行，无法在相同仿真中验证原生飞控代码与 Python 基准的一致性。稳定的数值边界可为后续 C++ 控制律接入提供起点。

## What Changes

- 引入独立 C++ 角速度 PID 内环及 C ABI，提供 Python 适配器替换现有串级控制器的角速度层。
- 保持外层、频率、执行器限制和残差语义不变，逐步比较 Python 与 C++ 内环及 L1 闭环。
- 提供可选本地构建、错误报告、复位和生命周期管理；无原生库时既有 Python 路径可用。
- 更新测试、示例和文档；不声称完整串级外环已移植或自动支持所有平台。

## Capabilities

### New Capabilities

- `native-controller`: 通过数值接口构建、加载及验证 C++ 角速度控制器。

### Modified Capabilities

无。

## Impact

新增 C++ 源码、可选构建入口、Python 适配器和测试；不引入 MuJoCo 到 C++ 控制律或改变默认 Python 控制器。
