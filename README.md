# MLP-Optimizer-Research

MLP optimizer comparison experiments for AI course

**《不同梯度下降优化算法对多层感知机收敛行为与泛化性能的影响研究》**

Study on the Effects of Different Gradient Descent Optimization Algorithms on the Convergence Behavior and Generalization Performance of Multilayer Perceptrons

河海大学《人工智能应用与实践》研究生课程实验项目。代码覆盖五组实验，生成可复现的原始记录、统计表和论文图表。课程报告正文留待正式训练完成后撰写。

## 快速验证

在 Linux 上使用 Python 3.11 或兼容版本。已有 PyTorch 环境可直接安装其余依赖。以下命令创建 CPU 环境并运行自动测试与全部小样本实验。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
python -m pytest -q
python main.py --smoke --device cpu
python main.py --smoke --check
```

首次运行会尝试下载官方 Fashion-MNIST。已有数据时可加 `--no-download`。默认小样本模式使用真实数据集的分层子集，每个数据集分别取 128、64、64 个训练、验证、测试样本，使用 1 个种子和 2 个 epoch。结果写入 `results/smoke/`，PNG 标题带有 SMOKE 标记。

## 正式实验

```bash
python main.py --device auto --experiment exp2
python main.py --device auto --experiment all --resume
python main.py --experiment all --check
```

`--device auto` 自动选择 CUDA 或 CPU。默认种子为 42、123、2026，每次训练 10 个 epoch。可使用 `--epochs`、`--seeds`、`--threads`、`--data-root` 和 `--output` 指定运行设置。恢复时保留原有参数和输出路径。同一输出目录可先运行单组，再用 `all --resume` 完成其余组。

| 入口 | 实验 | 主要比较 |
| --- | --- | --- |
| `exp1` | 批量方式 | BGD、SGD、MBGD；按 epoch、更新次数、样本数量与耗时衡量 |
| `exp2` | 优化器收敛 | Momentum、NAG、Adagrad、RMSprop、Adam、AMSGrad |
| `exp3` | 泛化 | 复用实验二的固定最终模型；报告测试准确率、宏平均指标和训练–验证差距 |
| `exp4` | 网络深度 | 在 Two Moons 和 Fashion-MNIST 上分别比较浅层与深层 |
| `exp5` | 学习率 | 比较 6 个优化器 × 4 个学习率；用验证集衡量 |
| `all` | 完整流程 | 正式默认共 135 次训练，实验三共享实验二结果 |

## 文件与资料

| 路径 | 内容 |
| --- | --- |
| `configs/` | 可复现实验参数、数据划分种子与网络宽度 |
| `datasets/`、`models/` | 数据划分、预处理、网络和优化器 |
| `experiments/`、`utils/` | 实验矩阵、训练、评价、恢复和图表 |
| `results/csv/` | 划分索引、逐轮数据和实验一逐步数据 |
| `results/tables/` | 每次运行 JSON、逐运行 CSV、均值与样本标准差 CSV |
| `results/figures/` | 统一风格的 300 DPI PNG |
| `results/logs/`、`results/checkpoints/` | 运行环境、配置、日志和逐轮更新的断点 |

- [实验设计说明](docs/实验设计说明.md)
- [阿里云运行指南](docs/阿里云运行指南.md)
- [实验结果说明](docs/实验结果说明.md)
- [论文图表清单](docs/论文图表清单.md)
- [参考文献](docs/参考文献.md)
