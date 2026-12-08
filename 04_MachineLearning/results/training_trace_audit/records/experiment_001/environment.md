# 训练环境与数据清单

生成时间：2026-12-08T11:52:01+08:00

## 1. 运行环境（自动读取）

- Python：`3.14.0 (tags/v3.14.0:ebf955d, Oct  7 2025, 10:15:03) [MSC v.1944 64 bit (AMD64)]`
- 解释器：`C:\Python314\python.exe`
- 操作系统：`Windows-10-10.0.19045-SP0`
- CPU 逻辑核数：8

| 依赖 | 版本 |
|---|---|
| numpy | `2.4.3` |
| pandas | `3.0.0` |
| matplotlib | `3.10.8` |
| h5py | `3.16.0` |
| scipy | `1.17.0` |
| sklearn | `1.9.0` |
| torch | `2.10.0+cpu` |
| tqdm | `4.67.3` |

## 2. 代码版本

- Git：{'is_git_repo': False, 'reason': '未找到 .git 目录（原始项目未使用 git 管理）'}

| 文件 | 字节 | SHA256 |
|---|---:|---|
| original/train_mlp.py | 38,301 | `6370589401785b522df2f1f27bb724ede92005c7bd34f8615827e570a4d06ab1` |
| original/labels.py | 4,940 | `6e2a2d46946dcb67c3d7fb1c45fb41a378e0e82a3f457780b6a9aa1c633210ff` |

## 3. 数据集文件

| 文件 | 字节 | SHA256 |
|---|---:|---|
| seven_class_int16.npz | 3,381,983 | `065ae127716fab6dced988b21f1e9a8a82ecce684914510364ebc1646b790fcc` |
| seven_class.csv | 60,248,000 | `a83d28d144295221851ce5562767303b5c582219c731e30c0b0d20b9d0a30138` |
| split.npz | 43,443 | `db006b3e95bef3f6d7f564ef9b336b0c5663d9477347b6e5eeed5e0ad173fe8d` |
| labels.csv | 1,626,438 | `e602be3e241e93ceb7b6116375cb4f820b699e1629486c48d9bbf9c7471620f8` |

- X 形状：[28000, 600]，dtype `int16`，取值范围 0..701
- y 类别计数：{0: 4000, 1: 4000, 2: 4000, 3: 4000, 4: 4000, 5: 4000, 6: 4000}
- 划分：train 17,500 条，test 10,500 条（来自 split.npz）

## 4. 磁盘

- 可用空间：7.42 GiB
