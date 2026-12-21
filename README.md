# 在 ReChorus 中复现 SSD4Rec

本项目复现 [SSD4Rec](https://arxiv.org/abs/2409.01192) 的变长序列打包、双向状态空间编码和末位读出，并在原模型外加入一个处理近期行为的模块 **Token + V1**。本文档和代码对应课程实验，数据划分、损失函数和候选集均按本项目的 ReChorus 协议设置。原论文使用 RecBole 与交叉熵，两套指标不能直接比较。

## 先核对结果

```bash
python scripts/course44.py --summary
```

此命令只用 Python 标准库，从 [测试记录](benchmarks/test.csv) 复算各方法的均值、实际轮数和配对胜出次数。每行对应一个种子，测试列为 NDCG@10、HR@10、NDCG@20、HR@20。窗口与阈值只比较[验证集记录](benchmarks/validation.csv)。三个种子为 2024、2025、2026。

| 数据集 | GRU4Rec | SASRec | SSD4Rec | SSD4Rec 续训 | Token + V1 | 相对续训 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery | 0.297831 | 0.317011 | 0.297183 | 0.298962 | 0.303125 | +1.39% |
| MovieLens-1M | 0.444609 | 0.437523 | 0.453149 | 0.455865 | 0.458736 | +0.63% |

上表给出测试 NDCG@10。两种第二阶段方法各自从同一数据集、同一种子的 SSD4Rec 最佳权重出发，重新建立 Adam 优化器。Grocery 两组均累计训练 41 轮。MovieLens-1M 的 Token + V1 累计训练 87 轮，续训累计 44 轮，不能据此推断相同更新次数下的优势。每条样本在一个正例与 99 个固定负候选上评估，同分负例排在正例前。每个最终模型按验证 NDCG@10 选模后只评测一次测试集。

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

## 复现实验

默认只打印命令。加上 `--run` 才启动训练，必须使用新的输出目录。复现一组原版、续训、扩展对照的步骤如下。

```bash
python scripts/course44.py --dataset grocery --method ssd4rec --seed 2024 --run
python scripts/course44.py --dataset grocery --method continue --seed 2024 --run
python scripts/course44.py --dataset grocery --method token --seed 2024 --run
python scripts/verify_results.py results/mamba2/grocery/2024/token
```

- 另一数据集使用 `--dataset ml1m`。分别对三个种子运行，历史最佳权重由第一条命令生成。相同的权重同时提供冻结的物品向量，用于计算近期行为支持度。
- 两个从头训练的对比模型使用 `--method sasrec` 和 `--method gru4rec`。Grocery 的片段门控消融使用 `--method v1`。其余探索性设置记录在 CSV 中，不属于默认训练流程。
- `--backend torch --gpu ""` 使用 CPU 参考实现，适合检查计算逻辑。正式训练采用 `--backend mamba2`。不同硬件和内核版本可能引起数值变动。
- 各组的 config.json、metrics.json、best.pt 和测试预测保存在 results/后端/数据集/种子/方法 下。若目标目录已存在，入口会停止，避免覆盖结果。只加载自己训练得到的权重。
- 运行 `python -m unittest discover -s tests` 可检查序列打包、后端、评测和门控逻辑。检查新训练时应同时核对初始权重、训练轮数、验证选模和固定候选顺序。

## 实现和来源

- [SSD4Rec 主干](src/models/sequential/SSD4Rec.py) 共享正反向编码器，保留作者实现的反向输出顺序与固定融合权重。
- [近期行为处理](src/models/sequential/SSD4RecRepeatToken.py) 使用最近五次行为，相对较早历史计算新颖度，以窗口中其他相关行为计算支持度。编码前把支持较弱的新颖物品向量向掩码向量插值，编码后按 Repeat V1 门控融合两段历史。短历史只编码一个片段。
- [训练与选模](src/helpers/CourseRunner.py) 和 [预测复核](scripts/verify_results.py) 分离。验证日志用于参数比较，测试集只用于最终汇报。
- [ReChorus](https://github.com/THUwangcy/ReChorus) 源码保留原 MIT 许可。[SSD4Rec 作者实现](https://github.com/ZhangYifeng1995/SSD4Rec) 与 ReChorus 对应版本见 [PROVENANCE.json](PROVENANCE.json)。Mamba-2 参考 [state-spaces/mamba v2.2.2](https://github.com/state-spaces/mamba/tree/v2.2.2)，对应许可见 [Apache-2.0](vendor_reference/LICENSE)。
