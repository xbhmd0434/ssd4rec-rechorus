# SSD4Rec 复现与 TR-SSD4Rec 改进

本项目在 ReChorus 中复现 [SSD4Rec](https://arxiv.org/abs/2409.01192)，并研究近期行为如何影响下一物品推荐。**TR-SSD4Rec** 在编码前对近期物品逐项加权（Token-level Reweighting），在编码后用重复感知门控（Repeat-aware Gating）融合早期与近期兴趣。

假设用户长期浏览咖啡，最近连续查看几种茶，期间只点过一次耳机。茶与早期兴趣差异大，但近期有多次相似行为相互支持。耳机同样新颖，近期却缺少相似行为。模型会优先降低这一次点击的权重，随后再决定整段近期行为在推荐中占多大比重。

## 复核主实验

在仓库根目录运行以下命令。只需 Python 标准库，无需下载数据或训练模型。

```bash
python scripts/summarize.py
```

下表为三个随机种子（2024、2025、2026）的平均测试 NDCG@10。最后一列比较 TR-SSD4Rec 与原版续训。两个数据集上，TR-SSD4Rec 的三个种子均优于同种子的原版续训。

| 数据集 | GRU4Rec | SASRec | SSD4Rec | 原版续训 | TR-SSD4Rec | 相对续训 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery | 0.297831 | **0.317011** | 0.297183 | 0.298962 | 0.303125 | +1.39% |
| MovieLens-1M | 0.444609 | 0.437523 | 0.453149 | 0.455865 | **0.458736** | +0.63% |

Grocery 上 SASRec 的 NDCG@10 最高。原版续训和 TR-SSD4Rec 从同一数据集、同一种子的 SSD4Rec 最佳权重出发，分别重建 Adam 优化器。两组在 Grocery 上各累计训练 41 轮。在 MovieLens-1M 上，TR-SSD4Rec 累计训练 87 轮，原版续训为 44 轮，结果不能说明等更新次数下的优劣。

每个最终模型按验证 NDCG@10 选模后评测一次测试集。每条样本包含一个正例和 99 个固定负候选，同分时负例排在正例前。原论文使用 RecBole 和交叉熵，本实现采用 ReChorus 的数据与训练协议，绝对指标不宜跨协议直接比较。

## 代码与数据

| 路径 | 内容 |
|---|---|
| [SSD4Rec.py](src/models/sequential/SSD4Rec.py) | 变长序列打包、双向状态空间编码和末位读出 |
| [TRSSD4Rec.py](src/models/sequential/TRSSD4Rec.py) | 近期行为支持度、逐项加权和门控融合 |
| [SSD4RecRepeat.py](src/models/sequential/SSD4RecRepeat.py) | 仅保留重复感知门控的消融模型 |
| [train.py](src/train.py) · [finetune.py](src/finetune.py) | 从头训练、载入同一基线权重与核对 SHA-256 |
| [scripts/](scripts/) | 准备数据、运行实验、汇总结果和独立复核预测 |
| [test.csv](benchmarks/test.csv) · [validation.csv](benchmarks/validation.csv) | 两个主数据集的 42 行测试记录和 MovieLens-1M 的 15 行验证记录 |
| [tests/](tests/) | 检查模型、后端、评测规则及各实验配置 |

## Grocery 消融实验

下表对应报告表 5。所有方法均从同一个种子对应的原版权重开始第二阶段训练。逐项加权根据近期五次行为中的新颖度和同伴支持度调整输入向量。门控正项提升有重复证据的近期片段权重，负项降低证据较弱的近期片段权重。

| 方法 | `--method` | 逐项加权 | 重复修正 | NDCG@10 |
|---|---|:---:|---|---:|
| 原版续训 | `ssd4rec-continue` | 关 | 不分段 | 0.298962 |
| 仅多层感知机 | `mlp-gate` | 关 | 无 | 0.300083 |
| 仅正向修正 | `positive-gate` | 关 | 正项 | 0.300022 |
| 重复感知门控 | `repeat-gate` | 关 | 正项与负项 | 0.300123 |
| 逐项加权与正向修正 | `weighted-positive` | 开 | 正项 | 0.302710 |
| TR-SSD4Rec | `tr-ssd4rec` | 开 | 正项与负项 | **0.303125** |

相同门控下，加入逐项加权使 NDCG@10 从 0.300123 提升到 0.303125。保留逐项加权后，加入门控负项的增量为 0.000415。两者均为三种子均值之差。

## 安装与准备数据

在 Linux 的独立环境中使用 Python 3.10 或 3.11。先安装与本机驱动匹配的 PyTorch，再执行以下命令。正式实验使用 PyTorch 2.4.1+cu121、Triton 3.0.0、causal-conv1d 1.4.0、mamba-ssm 2.2.2 及 tf32x3。官方后端需要 NVIDIA GPU 及兼容 CUDA 工具链。使用纯 PyTorch 参考后端仅需 PyTorch 和基础依赖。

```bash
python -m pip install -r requirements-reference.txt
# 正式 GPU 后端需要的额外依赖
python -m pip install causal-conv1d==1.4.0 mamba-ssm==2.2.2 --no-build-isolation
```

请先阅读 [MovieLens 使用条款](https://grouplens.org/datasets/movielens/1m/) 和 [ReChorus 的数据说明](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data)。在仓库根目录使用 Bash 下载官方数据，本仓库不存储用户交互记录或模型权重。

```bash
set -e
mkdir -p data/Grocery_and_Gourmet_Food data/raw
prefix=https://raw.githubusercontent.com/THUwangcy/ReChorus/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food
for split in train dev test; do
  curl -fL "$prefix/$split.csv" -o "data/Grocery_and_Gourmet_Food/$split.csv"
done
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o data/raw/ml-1m.zip
python scripts/prepare_datasets.py --ml1m-zip data/raw/ml-1m.zip
```

Grocery 沿用框架的原始划分和负候选，保留重复负例。MovieLens-1M 按评分不低于 4 筛选正反馈，迭代过滤交互不足五次的用户和物品，按全局日期跨度的 80% 和 90% 划分，排除评估阶段的冷启动项。使用升序数值编号和固定种子生成负候选。实际划分摘要写入 data/manifests。

## 运行实验

[实验入口](scripts/run_experiment.py) 默认只打印命令。加入 `--run` 才会启动训练。以下命令先训练原版，再分别从原版最佳权重启动续训和 TR-SSD4Rec，最后用保存的预测复核改进模型的指标。

```bash
python scripts/run_experiment.py --dataset grocery --method ssd4rec --seed 2024 --run
python scripts/run_experiment.py --dataset grocery --method ssd4rec-continue --seed 2024 --run
python scripts/run_experiment.py --dataset grocery --method tr-ssd4rec --seed 2024 --run
python scripts/verify_results.py results/mamba2/grocery/2024/tr-ssd4rec
```

- 用 `--method gru4rec` 或 `--method sasrec` 从头训练另外两个基线。将数据集换成 `--dataset ml1m` 可复现 MovieLens-1M 主实验，三个种子分别运行。
- 原实验在种子 2024 上复用了调参阶段选出的六份基线权重。仓库未分发权重，复现命令使用选定的超参数重新训练基线。
- Grocery 的六组消融使用表中的方法名。各组共用同种子的原版 `best.pt`。需要重复证据的模型还用该权重提供冻结物品向量。只加载自己训练得到的权重。
- 正式实验使用 `--backend mamba2`。通过 `--backend torch --gpu ""` 可在 CPU 上检查参考实现。硬件和内核差异可能引起数值变化。
- 每组输出保存在 `results/<后端>/<数据集>/<种子>/<方法>/`，包括配置、指标、最佳权重和测试预测。目标目录已存在时入口会停止。
- 运行 `python -m unittest discover -s tests` 检查实现。CUDA 测试需要相应的 GPU 和扩展库。

## 来源与许可

- [ReChorus](https://github.com/THUwangcy/ReChorus) 源码保留原 MIT 许可。[SSD4Rec 作者实现](https://github.com/ZhangYifeng1995/SSD4Rec) 与 ReChorus 对应版本见 [PROVENANCE.json](PROVENANCE.json)。Mamba-2 参考 [state-spaces/mamba v2.2.2](https://github.com/state-spaces/mamba/tree/v2.2.2)，对应许可见 [Apache-2.0](vendor_reference/LICENSE)。
