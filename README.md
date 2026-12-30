# SSD4Rec 复现与 TR-SSD4Rec 改进

本项目在 ReChorus 中复现 [SSD4Rec](https://arxiv.org/abs/2409.01192)，并研究近期行为如何影响下一物品推荐。**TR-SSD4Rec** 在编码前对近期物品逐项加权（Token-level Reweighting），在编码后用重复感知门控（Repeat-aware Gating）融合早期与近期兴趣。

假设用户长期浏览咖啡，最近连续查看几种茶，期间只点过一次耳机。茶与早期兴趣差异大，但近期有多次相似行为相互支持。耳机同样新颖，近期却缺少相似行为。模型会优先降低这一次点击的权重，随后再决定整段近期行为在推荐中占多大比重。

## 主方法与权重

本版的 `tr-ssd4rec` 采用**单表动态参考（Dynamic-Detach）**。最近 5 次交互构成近期窗口，早期和近期序列共享双向编码器。历史不超过 5 条时直接编码完整序列。每次前向计算都读取当前物品嵌入，用未掩码历史计算偏离度、窗口内同伴支持度和整体重复支持度。只在计算这些统计量时截断梯度。历史编码与候选打分仍更新同一张嵌入表。

- 编码前，对偏离早期偏好且缺少同伴支持的物品，按孤立程度将其嵌入平滑地向掩码向量衰减。
- 编码后，根据两段表征的余弦距离与整体重复支持度修正门控，融合两段兴趣后与候选物品做内积。
- 训练从同数据集、同种子的 SSD4Rec 最佳权重初始化。**评测单表模型只用一份 TR 权重**。冻结参考表的版本以 `tr-ssd4rec-frozen` 保留，旧命令别名 `token` 仍指向这一历史对照。

[下载 8 份主方法权重](https://github.com/xbhmd0434/ssd4rec-rechorus/releases/tag/course-weights-2) · [下载基线、冻结对照和扩展数据](https://github.com/xbhmd0434/ssd4rec-rechorus/releases/tag/course-weights-1)

## 直接加载训练好的模型

在仓库根目录运行。建议使用 Python 3.10 或 3.11 的独立环境。普通电脑用 CPU 即可，已有兼容的 PyTorch 时可跳过第一条命令。

```bash
python -m pip install "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reference.txt
python scripts/evaluate.py
```

默认在 Grocery 的 14,681 条测试样本上依次运行 GRU4Rec、SASRec、SSD4Rec 和 TR-SSD4Rec，随机种子为 2024。每个模型都重新对 100 个候选物品打分。以 NDCG@10 为例，原版 SSD4Rec 和 TR-SSD4Rec 的记录分别为 **0.300617** 和 **0.305387**。下文主实验表报告三个种子的均值。

| 数据集 | 可加载模型 | 种子 | 权重数 |
|---|---|---|---:|
| Grocery | GRU4Rec、SASRec、SSD4Rec、TR-SSD4Rec | 2024、2025、2026 | 12 |
| MovieLens-1M | GRU4Rec、SASRec、SSD4Rec、TR-SSD4Rec | 2024、2025、2026 | 12 |
| Beauty | SSD4Rec、TR-SSD4Rec | 2024 | 2 |
| KuaiRand-Pure | SSD4Rec、TR-SSD4Rec | 2024 | 2 |

脚本按需下载数据和权重并核对 [SHA-256 清单](benchmarks/assets.json)。手动下载时，保留附件原名，把 `.pt` 放在 `checkpoints/`，把两个扩展数据包 `*-splits.zip` 放在 `data/raw/`。主方法文件名包含 `-tr-ssd4rec-dynamic-`，与旧版缓存分开。上表的 28 份权重包括 20 份基线与 8 份主方法权重，冻结对照另计。

```bash
# 复算两个主数据集的三种子均值
python scripts/evaluate.py --dataset grocery --seed all
python scripts/evaluate.py --dataset ml1m --seed all

# 分别复算两个扩展实验
python scripts/evaluate.py --dataset beauty
python scripts/evaluate.py --dataset kuairand

# 一次评测全部 28 份基线和主方法权重
python scripts/evaluate.py --dataset all --seed all

# 只评测 8 份单表主方法权重
python scripts/evaluate.py --dataset all --seed all --method tr-ssd4rec

# 复查旧版冻结对照，自动配对同种子的 SSD4Rec
python scripts/evaluate.py --dataset all --seed all --method tr-ssd4rec-frozen
```

用 `--method tr-ssd4rec` 可单独测改进模型，`--list` 列出权重。缓存完整后加 `--offline` 可断网运行。输出包括 NDCG@10、HR@10、NDCG@20、HR@20 和本次 NDCG@10 相对原记录的差值。模型评分来自当前推理，CSV 仅用于选择实验和对照指标。浮点运算和后端差异可能改变少数候选的次序。若需与原实验使用相同的 GPU 后端，按下文安装 CUDA 扩展并加 `--device cuda --backend mamba2`。

## 主实验结果

只查看已归档的指标、消融和验证记录时，运行 `python scripts/summarize.py`。该命令只使用 Python 标准库，不执行模型推理。

下表为测试集指标。Grocery 和 MovieLens-1M 取 2024、2025、2026 三个种子的算术均值。Beauty 和 KuaiRand-Pure 仅运行种子 2024。最后一列以原版 SSD4Rec 的 NDCG@10 为基准，使用未舍入数值计算。

| 数据集 | SSD4Rec NDCG@10 | TR NDCG@10 | TR HR@10 | TR NDCG@20 | TR HR@20 | NDCG@10 相对提升 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery | 0.297183 | **0.303546** | 0.456985 | 0.331294 | 0.567287 | +2.14% |
| MovieLens-1M | 0.453149 | **0.458584** | 0.705364 | 0.493885 | 0.844398 | +1.20% |
| Beauty | 0.276405 | **0.286464** | 0.441533 | 0.316544 | 0.561061 | +3.64% |
| KuaiRand-Pure | 0.571049 | **0.574470** | 0.850152 | 0.598233 | 0.943050 | +0.60% |

### 基线与续训对照

| 数据集 | GRU4Rec | SASRec | SSD4Rec | 原版续训 | TR-SSD4Rec | 相对续训 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery | 0.297831 | **0.317011** | 0.297183 | 0.298962 | 0.303546 | +1.53% |
| MovieLens-1M | 0.444609 | 0.437523 | 0.453149 | 0.455865 | **0.458584** | +0.60% |

原版续训和 TR-SSD4Rec 从同一数据集、同一种子的 SSD4Rec 最佳权重出发，分别重建 Adam 优化器。两者均最多训练 40 轮，连续 8 轮验证集 NDCG@10 未改善时停止。Grocery 上两者累计分别训练 41 和 36 轮，MovieLens-1M 上为 44 和 87 轮。因此相对续训的提升也包含实际训练轮数差异的影响。

每个最终模型按验证 NDCG@10 选模后评测一次测试集。每条记录包含一个正例和 99 个固定负候选位，同分时负例排在正例前。指标先按记录平均，再对种子取算术平均。原论文使用 RecBole 和交叉熵，本实现采用 ReChorus 的数据与训练协议，绝对指标不宜跨协议直接比较。

### 复算前十名次分布与历史长度分组

```bash
python scripts/evaluate.py --dataset grocery --seed all --by-length --rank-bands
python scripts/evaluate.py --dataset ml1m --seed all --rank-bands
```

`--rank-bands` 给出第 1 名、第 2–3 名和第 4–10 名占全部测试记录的比例，三项之和为 HR@10。输出为 0 到 1 的小数，绘图时乘以 100，独立舍入可能造成尾差。

`--by-length` 按截断后输入长度统计每组的测试记录数和 NDCG@10。三个种子共用同一测试划分，记录数只计一次。Grocery 上，历史长度不超过 5 的 6,724 条记录中，原版和单表版分别为 0.258252 和 0.259540。其余 7,957 条分别为 0.330081 和 0.340732。短历史绕过新增模块，第二阶段仍更新共享骨干。

### 冻结参考表对照

| 数据集 | 冻结版 NDCG@10 | 单表动态版 NDCG@10 | 动态版相对冻结版 |
|---|---:|---:|---:|
| Grocery | 0.303125 | 0.303546 | +0.139% |
| MovieLens-1M | 0.458736 | 0.458584 | −0.033% |
| Beauty | 0.286561 | 0.286464 | −0.034% |
| KuaiRand-Pure | 0.574585 | 0.574470 | −0.020% |

动态版省去了额外的物品表。两种方法的指标差距较小，变化方向因数据集而异。Grocery 的三个动态版检查点导出时仅移除了历史格式中未参与计算的参考缓存，保留全部训练参数。

在 Grocery 上运行 `python scripts/paired_ci.py` 可使用已发布的权重复算动态版减冻结版的 NDCG@10 差值。每位测试用户一条记录，先对同一用户的三个种子求平均差，再按用户配对重抽 10,000 次（随机种子 20261224）。均差为 +0.000421，百分位法 95% 区间为 [−0.000453, 0.001299]。区间只反映固定训练种子下的用户抽样不确定性，不能据此断言两种方法等价。

## 代码与数据

| 路径 | 内容 |
|---|---|
| [SSD4Rec.py](src/models/sequential/SSD4Rec.py) | 变长序列打包、双向状态空间编码和末位读出 |
| [TRSSD4Rec.py](src/models/sequential/TRSSD4Rec.py) | 近期行为支持度、逐项加权和门控融合 |
| [SSD4RecRepeat.py](src/models/sequential/SSD4RecRepeat.py) | 仅保留重复感知门控的消融模型 |
| [train.py](src/train.py) · [finetune.py](src/finetune.py) | 从头训练、载入同一基线权重与核对 SHA-256 |
| [scripts/](scripts/) | 准备数据、运行实验、汇总结果和独立复核预测 |
| [test.csv](benchmarks/test.csv) · [validation.csv](benchmarks/validation.csv) | 两个主数据集的 48 行测试记录和 MovieLens-1M 冻结版的 15 行验证记录 |
| [extensions.csv](benchmarks/extensions.csv) | Beauty 和 KuaiRand-Pure 的基线、冻结版及单表版记录 |
| [tests/](tests/) | 检查模型、后端、评测规则及各实验配置 |

## Grocery 消融实验

下表为采用冻结参考表的历史消融，便于单独比较逐项加权与门控设计。所有方法均从同一个种子对应的原版权重开始第二阶段训练。逐项加权根据近期五次行为中的新颖度和同伴支持度调整输入向量。门控正项提升有重复证据的近期片段权重，负项降低证据较弱的近期片段权重。

| 方法 | `--method` | 逐项加权 | 重复修正 | NDCG@10 |
|---|---|:---:|---|---:|
| 原版续训 | `ssd4rec-continue` | 关 | 不分段 | 0.298962 |
| 仅多层感知机 | `mlp-gate` | 关 | 无 | 0.300083 |
| 仅正向修正 | `positive-gate` | 关 | 正项 | 0.300022 |
| 重复感知门控 | `repeat-gate` | 关 | 正项与负项 | 0.300123 |
| 逐项加权与正向修正 | `weighted-positive` | 开 | 正项 | 0.302710 |
| 冻结版 TR-SSD4Rec | `tr-ssd4rec-frozen` | 开 | 正项与负项 | **0.303125** |

相同门控下，加入逐项加权使 NDCG@10 从 0.300123 提升到 0.303125。保留逐项加权后，加入门控负项的增量为 0.000415。两者均为三种子均值之差。各变体在三个种子上分别训练 15、12、14 轮，合计 41 轮。自行复训后，运行 `python scripts/paired_ci.py --runs <左侧运行目录> <右侧运行目录>` 可用同一训练种子的两份 Grocery 预测复算左减右的配对区间。两侧均需包含 `config.json` 和 `test_predictions.npz`。

## 安装与准备数据

在 Linux 的独立环境中使用 Python 3.10 或 3.11。先安装与本机驱动匹配的 PyTorch，再执行以下命令。正式实验使用 PyTorch 2.4.1+cu121、Triton 3.0.0、causal-conv1d 1.4.0、mamba-ssm 2.2.2 及 tf32x3。官方后端需要 NVIDIA GPU 及兼容 CUDA 工具链。使用纯 PyTorch 参考后端仅需 PyTorch 和基础依赖。

```bash
python -m pip install -r requirements-reference.txt
# 正式 GPU 后端需要的额外依赖
python -m pip install causal-conv1d==1.4.0 mamba-ssm==2.2.2 --no-build-isolation
```

单独准备数据可运行 `python scripts/artifacts.py --dataset all`，也可将 `all` 改为单个数据集名。各划分校验通过后，脚本按本地文件实际字节生成 `data/manifests/<数据集目录名>.json`，供结果验证使用。已有完整缓存缺清单时，可加 `--offline` 补齐。校验失败会保留已有文件，先排查数据版本或换行符差异，也可用 `--data-root` 指定空目录重试。

- **Grocery** 取自 [ReChorus 固定版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food)。保留原始划分和重复负候选。校验兼容 GitHub 的 LF 和原实验的 CRLF 换行。
- **MovieLens-1M** 从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载到本地，请遵守[使用条款](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)。按 [ReChorus 的预处理协议](https://github.com/THUwangcy/ReChorus/blob/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/MovieLens_1M/MovieLens-1M.ipynb) 保留评分不低于 4 的交互，划分前迭代执行五核过滤，按全局日期跨度的 80% 和 90% 划分，剔除冷启动用户和物品。本实现按数字顺序重编号，并固定负采样算法与种子。测试集共 226 人的 2,877 条记录，历史按时间滚动更新，前缀长度中位数为 180，模型最多取最近 100 条。
- **Beauty 和 KuaiRand-Pure** 使用 [SSD4Rec 作者提供的交互文件](https://github.com/ZhangYifeng1995/SSD4Rec/tree/bdbfe5193f3a6697bb6ee0699ab43386d80c6198/dataset)。迭代过滤至每位用户和每个物品都至少有五次交互。同一时刻的行为保持原文件顺序，每位用户最后两次交互分别用于验证和测试。两阶段均从用户未交互的物品中固定抽取 99 个不同负例。发布包使用重新编号的用户和物品，`time` 表示用户内的行为次序，保留各阶段物品顺序和候选。模型只使用行为顺序。若需从作者文件重建原始划分，可执行 `python scripts/artifacts.py --dataset beauty --from-source --data-root data-source`，将 `beauty` 换为 `kuairand` 即可处理另一组。评测时相应加上 `--data-root data-source`。
- 数据来源包括 McAuley 等人的 [Amazon Reviews](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) 和 Gao 等人的 [KuaiRand](https://kuairand.com/)（[Zenodo 数据版本](https://zenodo.org/records/10439422)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。数据适用各自来源条款。

## 从头训练

[实验入口](scripts/run_experiment.py) 默认只打印命令。加入 `--run` 后先离线核验仓库下的 `data/`，通过后才启动训练。以下命令先训练原版，再分别从原版最佳权重启动续训和 TR-SSD4Rec，最后用保存的预测复核改进模型的指标。两阶段分别最多训练 200 和 40 轮，早停耐心值为 10 和 8。SSD4Rec 系列主数据集的随机掩码率为 0.1，扩展集为 0.2。

```bash
python scripts/artifacts.py --dataset grocery
python scripts/run_experiment.py --dataset grocery --method ssd4rec --seed 2024 --run
python scripts/run_experiment.py --dataset grocery --method ssd4rec-continue --seed 2024 --run
python scripts/run_experiment.py --dataset grocery --method tr-ssd4rec --seed 2024 --run
python scripts/verify_results.py results/mamba2/grocery/2024/tr-ssd4rec
```

- 用 `--method gru4rec` 或 `--method sasrec` 从头训练另外两个基线。将数据集换成 `--dataset ml1m` 可复现 MovieLens-1M 主实验，三个种子分别运行。
- 原实验在种子 2024 上复用了调参阶段选出的六份基线权重。训练命令使用选定的超参数重新训练基线。使用已发布权重直接评测时请运行 `scripts/evaluate.py`。
- 在 Beauty 或 KuaiRand-Pure 上，将上述数据集替换为 `beauty` 或 `kuairand`，依次运行 `ssd4rec` 和 `tr-ssd4rec` 两步即可。
- 复现 Grocery 的六组历史消融时使用表中的方法名。各组共用同种子的原版 `best.pt`。需要重复证据的模型还用该权重提供冻结物品向量。
- 正式实验使用 `--backend mamba2`。通过 `--backend torch --gpu ""` 可在 CPU 上检查参考实现。硬件和内核差异可能引起数值变化。
- 每组输出保存在 `results/<后端>/<数据集>/<种子>/<方法>/`，包括配置、指标、最佳权重和测试预测。目标目录已存在时入口会停止。
- 运行 `python -m unittest discover -s tests` 检查实现。CUDA 测试需要相应的 GPU 和扩展库。

### MovieLens-1M 窗口验证

先准备 `ml1m` 数据，训练同一后端、同一随机种子的原版 SSD4Rec。下面以 2024 为例，完整比较还需分别运行 2025 和 2026。

```bash
python scripts/artifacts.py --dataset ml1m
python scripts/run_experiment.py --dataset ml1m --method ssd4rec --seed 2024 --run
for variant in k3 k5 k7 k5_t12; do
  python scripts/run_experiment.py --dataset ml1m --method tr-ssd4rec-frozen --seed 2024 --validation-variant "$variant" --run
done
```

四组均采用冻结参考表。前三组在历史长度超过窗口宽度时分段，最后一组取最近 5 条且要求历史长度至少为 12。入口统一使用 `tune` 模式，仅按验证集选模，不进行测试集推理。读取 `results/mamba2/ml1m/2024/validation/<变体>/metrics.json` 中的 `dev` 指标。历史 `k5` 使用冻结版正式运行的验证记录。`validation.csv` 中的 `k5_aux` 另加了辅助损失，仅保留归档指标，不属于上述四个窗口设置。

## 来源与许可

- [ReChorus](https://github.com/THUwangcy/ReChorus) 源码保留原 MIT 许可。[SSD4Rec 作者实现](https://github.com/ZhangYifeng1995/SSD4Rec) 与 ReChorus 对应版本见 [PROVENANCE.json](PROVENANCE.json)。Mamba-2 参考 [state-spaces/mamba v2.2.2](https://github.com/state-spaces/mamba/tree/v2.2.2)，对应许可见 [Apache-2.0](vendor_reference/LICENSE)。
