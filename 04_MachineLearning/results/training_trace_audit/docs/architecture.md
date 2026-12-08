# 审计系统架构

## 分层

1. **训练层**：原始 TinyMLP、CrossEntropyLoss、Adam、DataLoader。审计不替换。
2. **观测层**：forward hook 捕获 Z1/H1/logits；full backward hook 捕获 dH1/dZ1；
   optimizer.step 前后快照参数；读取 `.grad` 与 Adam state。
3. **存储层**：`tensor_storage.py` 管理 HDF5 主文件 + 每 epoch 分卷；gzip、chunk、flush、
   预算/磁盘检查、SHA256。
4. **记录编排层**：`trace_recorder.py` 写 CSV、检查点、异常报告、最终模型。
5. **审计层**：`gradient_checker.py`（有限差分）、`detailed_calculation.py`（逐乘逐加）、
   `training_visualizer.py`（图表）、`environment_report.py`（环境/数据指纹）、
   `archive_manager.py`（SHA256/归档）。

## 为什么镜像训练循环

原始 `main()` 没有可注入的记录接口。为了不修改原文件，审计入口导入原始组件，
在独立脚本中按原顺序执行同样的计算。等价性通过两种运行对比证明：

- baseline：完全关闭记录；
- record：开启全部观测；
- 比较初始参数、每个 epoch 的 batch 内容/顺序、每 batch loss、每 epoch 指标、最终参数；
- 再与原项目已保存的 `best_model.pth` 逐位比较。

## 故障隔离

所有记录调用都经过 safe 包装。记录器异常、磁盘不足、预算超限只会停止记录并写异常报告，
不会中断或改变训练。训练中断时尽量 flush/关闭 HDF5，并可用 `recover` 重建主文件链接。
