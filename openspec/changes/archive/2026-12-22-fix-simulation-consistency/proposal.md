# Proposal

## Why

物理步被拒绝时，控制器和传感器可能提前一拍。长实验的累计时间误差可能阻止保存，而指令相互矛盾的记录却能重载，这两种情况都会影响算法对比。

## What Changes

- 统一单步、实验和桌面闭环执行路径，物理步失败后可原样重试。
- 以整数步对齐时间，兼容旧记录的时钟累加误差，规范 NumPy 标量的 JSON 表示。
- 校验初态、延迟命令、限幅和实际载荷的关系，保存失败保留原文件。

## Capabilities

### New Capabilities

无。

### Modified Capabilities

- `cascaded-flight-control` — 闭环失败恢复与重试一致性。
- `flight-experiments` — 记录时间、可序列化性及跨字段一致性。

## Impact

涉及闭环、运行循环、实验读写和示例。保留现有文件版本和独立控制器调用，历史记录出现内部矛盾时将报告错误。暂不改变控制律、模型或增益。

## 后续顺序

1. P0 本变更先建立可重试的步进和可信记录，作为后续对照基准。
2. P1 improve-controller-correctness 明确偏航定义，统一 Python/C++ 异常处理。
3. P1 decouple-controller-interface 以已验证的行为定义可替换控制器、快照和实验元数据协议。
4. P2 refactor-simulation-architecture 在接口稳定后拆分职责，保持公共导入路径。
5. P2 improve-simulation-performance 重构前采集基线，重构后按耗时优化快照与记录，逐步对照回归。
6. P2 extend-simulation-cli 复用控制器和实验接口开放模型与场景选择，可在第 3 项后独立推进。
