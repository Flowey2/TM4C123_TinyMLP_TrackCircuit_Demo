# 审计方法

## 1. 训练结果一致性

- 同一随机种子下分别运行 baseline（无记录）与 record（全记录）；
- 记录初始参数 SHA256、每个 epoch 的 batch 内容哈希/顺序、每 batch loss 哈希、
  每 epoch 指标、最终参数 SHA256；
- 全字段比较；再与原项目 `models/best_model.pth` 和 `models/normalization.npz`
  逐位比较；
- 结果写入 `verification/equivalence_report.json`。

## 2. 梯度正确性

- 训练结束后加载最佳 float64 参数副本；
- 在官方测试集固定 8 条样本上计算 CrossEntropyLoss；
- 对每个参数张量抽取固定下标，用中心差分 `(L(θ+ε)-L(θ-ε))/(2ε)` 与 autograd 对比；
- 通过规则：`|num-ana| <= atol + rtol*max(|num|,|ana|)`；
- 该检查独立于训练，不写入训练参数。

## 3. 异常审计

逐 batch 检查 loss/梯度/权重是否为 NaN/Inf；全局梯度范数超过阈值记为爆炸，
低于阈值记为消失可疑；记录 epoch、batch、时间与堆栈。存储预算/磁盘/保存失败同样记录。

## 4. 数据来源分级

- 直接采集：hook、`.grad`、step 前后参数、优化器 state、验证/测试前向；
  其中非最后 batch 的 `parameter_update/after` 用 SoftLink 指向下一 batch 的 `before`
  （同一内存张量，逐位相同），最后 batch 直接保存，`attrs.storage` 会标明；
- 可重建：未直接保存的 batch X（dataset + normalization + sample_index）；
- 派生：统计量、图表、逐乘逐加重放；
- 独立验证：有限差分梯度检查。

任何报告/图表都不会把后三类冒充第一类。
