# 代码说明

首先阅读 [README](README.md)。运行 python scripts/course44.py --summary 可离线核对发布的聚合指标，省略 --run 时训练入口只预览参数。复现前使用 scripts/prepare_datasets.py 准备数据，在独立环境安装依赖。

src/models/sequential/SSD4Rec.py 负责主干，SSD4RecRepeatToken.py 负责近期行为处理，src/helpers/CourseRunner.py 负责评估和保存。scripts/course44.py 按后端、数据集与种子组织独立运行目录。更改模型后先运行 python -m unittest discover -s tests，再使用新输出目录复验，避免混用旧权重。scripts/verify_results.py 独立核对候选和指标。

发布包只含代码、文档和去标识的逐种子汇总。不要提交原始数据、运行环境记录、权重或预测矩阵。部署不需要服务进程。提交前核对配置、三个种子的配对关系和验证集与测试集的区分。
