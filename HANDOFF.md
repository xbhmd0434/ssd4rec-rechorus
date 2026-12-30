# 实验维护与复核

这是可独立运行的 ReChorus 序列推荐实验仓。安装、数据来源和完整命令见 [README](README.md)。运行命令时使用仓库根目录。

## 数据与模型

- `benchmarks/assets.json` 固定数据划分、发布附件及其 SHA-256。`scripts/artifacts.py` 校验下载和缓存，按文件实际字节生成 `data/manifests/` 下的清单。已有清单冲突时保留原件，改用全新的数据目录排查。
- `scripts/run_experiment.py` 管理模型、种子、热启动、早停和输出位置。默认预览，加 `--run` 才会执行。先准备数据并训练同种子的 SSD4Rec，再启动第二阶段。请保留原有实验目录，避免混用检查点。
- 单表主方法为 `tr-ssd4rec`，冻结对照为 `tr-ssd4rec-frozen`。两者共用 `src/models/sequential/TRSSD4Rec.py`。统计分支通过父类 `evidence_embedding()` 选择参考表。变更分段时同时检查 `SSD4RecGated.py` 和 `src/utils/recent_window.py`。
- `src/helpers/CourseRunner.py` 负责训练和验证选模。`src/helpers/BaseRunner.py` 定义排名及同分处理。修改评测时同步检查独立复算脚本、分组统计与配对区间。

## 修改后的检查

1. 运行 `python -m unittest discover -s tests` 和 `python scripts/summarize.py`。CUDA 专用测试需要兼容的设备和扩展。
2. 运行 `python scripts/evaluate.py --dataset grocery --seed all --by-length --rank-bands` 和 `python scripts/paired_ci.py`。完整检查应覆盖四个数据集、28 份默认权重和另选的 8 份冻结权重。缓存齐备时可加 `--offline`。
3. 自行复训后对运行目录执行 `python scripts/verify_results.py <运行目录>`。它核验已保存结果和选模记录。仅有发布的权重时，使用 `evaluate.py`。
4. 发布前在干净目录检查安装和命令，确认代码、基准表、附件名称及摘要一致。数据、权重和实验输出不放入源码提交。更换发布权重时使用新的发布标签并同步清单，保留已有版本供复核。
