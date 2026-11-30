# models 目录说明

- `best_model.pth`：PyTorch 模型；
- `normalization.npz`：显式归一化参数；
- `model_folded.npz`：折叠归一化参数；
- `model_weights_folded.h`：固件使用的折叠权重头；
- `model_weights.h`：显式归一化权重头（训练产物，固件不直接用）；
- `test_vectors.h`：Python/C 一致性测试向量；
- `board_vectors.h`：板级预存 6 组向量；
- `font_name.h`：LCD 信息页 10 个汉字字模；
- `test_set_meta.json` / `test_set_degraded_meta.json`：C 测试集元数据。

`test_set_full.bin` / `test_set_degraded.bin`（约 31 MB）**未随仓库分发**，因为只是全量 C 一致性测试的中间产物。需要时运行：

```bat
..\03_Python_Runtime\python.exe ..\04_MachineLearning\src\export_c_testset.py
```

`test_set_meta.json` / `c_export_check.json` 里的 `binary` 字段是相对路径记录，不代表仓库一定包含该 `.bin`。

---

## English Summary
Model artifacts include best_model.pth, normalization.npz, model_folded.npz, folded and explicit weight headers, test vectors, board vectors and the LCD font header. test_set_full.bin and test_set_degraded.bin are optional C consistency-test binaries (about 31 MB) and are not redistributed; regenerate them with export_c_testset.py if needed. The metadata JSON files record relative paths only.
