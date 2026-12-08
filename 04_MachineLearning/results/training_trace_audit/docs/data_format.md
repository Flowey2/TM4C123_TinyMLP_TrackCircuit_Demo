# HDF5 数据格式

```text
training_trace.h5 (master)
├── meta/                       # 属性：格式、记录器版本、创建时间
├── dataset/
│   ├── X_int16                 # 28000 x 600，原始特征副本
│   ├── y                       # 28000
│   ├── train_idx / test_idx    # 官方划分
│   └── train_subset_idx / val_subset_idx  # 训练子集/验证集全局行号
├── normalization/mean,std      # 仅由训练子集计算
├── initial_parameters/W1,b1,W2,b2
├── epoch_0001 -> trace/epoch_0001.h5:/epoch_0001  (ExternalLink)
│   ├── batch_0001/
│   │   ├── forward/  X(可选), sample_index, Z1, H1, logits, y_true, y_pred
│   │   ├── loss/     (attr mean_loss), sample_loss, correct
│   │   ├── backward/ dW1,db1,dW2,db2,dH1,dZ1, stats/
│   │   ├── parameter_update/ before/, after/, update_stats/, norm_before/, norm_after/
│   │   │   # 非最后一个 batch 的 after 是 HDF5 SoftLink，指向下一 batch 的 before
│   │   │   # （同一个内存张量，逐位相同，避免重复占空间）；最后 batch 直接存数组，attrs.storage 标明
│   │   └── optimizer_state/ step, stats/, full/(抽样或 epoch 边界)
│   ├── validation/ logits, probs, y_true, y_pred, confusion_matrix
│   └── optimizer_state_at_epoch_end/
├── ...
└── test_evaluation/ logits, probs, y_true, y_pred, confusion_matrix
```

每个数据组带 `source` 属性，取值为：

- `directly_recorded_*`：训练时直接采集；
- `reconstructable_*`：可由数据集/归一化/索引精确重建；
- `derived_*`：由直接采集张量计算的统计量。

`X_source` 特别标明该 batch 的输入是直接保存还是可重建。
