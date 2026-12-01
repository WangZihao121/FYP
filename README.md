# FYP · 可穿戴传感器人体活动识别

本仓库实现前两个阶段：准备 UCI HAR 数据，以及用 PyTorch 实现可复用的监督 1D-CNN 和 FixMatch。阶段汇报见 [PPT](docs/FYP_HAR_阶段汇报.pptx)。

## 安装与获取数据

使用 Python 3.12。运行环境为 CPU，依赖版本见 `requirements.txt`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p data runs
curl -fL 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip' -o data/uci-har.zip
python -m har.data --data data/uci-har.zip > runs/data-audit.json
```

云环境试跑时 UCI 官网下载返回 403。可从以下固定提交下载包含惯性信号的第三方镜像，随后使用同一个数据路径运行审计和训练命令。

```bash
curl -fL 'https://codeload.github.com/jpmart5/UCI_HAR_Dataset.zip/zip/ed0551a3a9a8c74de678d3aa6544232d8f575fa6' -o data/uci-har.zip
echo '23be7d50d621b0c77758f62656a3ad56323073fb05c2e8f65f8bf9eec07caba1  data/uci-har.zip' | sha256sum -c -
```

镜像归档哈希用于核对下载的一致性。仓库不分发数据集。数据来源与许可请参见 [UCI 数据卡](https://doi.org/10.24432/C54S4K)。

## 数据选择与准备

- **UCI HAR** 提供官方参与者独立划分和现成的九通道惯性信号窗口，可以直接验证模型和标签预算。PAMAP2 的多设备、心率及缺失值处理会增加变量。WISDM 有更多参与者及手机和手表两个来源，需额外定义传感器对齐和序列分割规则。
- 官方以 50 Hz 采样，2.56 秒为一窗，窗口含 128 个采样点，相邻窗重叠 50%，步长 64 点。直接读取这些窗口，不对其二次分割。模型输入采用 `(批次, 通道, 时间)`，通道为身体加速度、角速度和总加速度各三轴。目标是六种活动，标签转为 0–5。
- 从官方训练集固定抽出参与者 3、16、22、23 作验证。所得训练、验证、测试分区分别含 17、4、9 人和 5,952、1,400、2,947 个窗口。审计会验证分区无参与者重叠，且每个分区覆盖六类。
- 在训练池的窗口及时间轴上分别估计各通道的均值与标准差，再用于三个分区。共享统计量使用全部训练池的无标签信号，两种方法都采用同一输入变换。监督模型的优化只使用标注子集。
- 标签预算按活动分层，同一随机种子下对每个类别采用相同排列。按类四舍五入，所以实际标注数可能略偏离名义比例。FixMatch 的未标注池是训练池的补集，未标注分支只接收信号。测试分区在本阶段仅做数据审计。

## 复现阶段试跑

用下列命令在相同训练条件下分别运行两种方法。输出目录须尚未存在。

```bash
for method in supervised fixmatch; do
  python -m har.train --data data/uci-har.zip --method "$method" \
    --fraction 0.10 --seed 7 --epochs 12 --steps-per-epoch 48 \
    --out "runs/${method}-pilot"
done
```

两个方法共享同一 1D-CNN（32→64→64 通道，GroupNorm，时间全局平均池化和六类输出）、模型初始化、标注抽样顺序和标注增强，使用 AdamW 和交叉熵。FixMatch 对未标注样本生成弱增强和强增强。弱增强使用统一幅值缩放（±5%）和高斯噪声（标准差 0.02），强增强增大至 ±15% 和 0.08，并将同一 12 点时间段在各轴置零。取弱视图最高概率 ≥0.95 的类别作伪标签，对应的强视图参与无监督损失。无监督损失按整个未标注批次求均值，权重默认 1。

输出包括按验证集 macro-F1 选择的 `model.pt`、逐轮验证准确率、macro-F1、标注训练损失及 FixMatch 的伪标签接收率（`metrics.json`），以及所用行索引、验证参与者和归一化统计（`protocol.npz`）。`metrics.json` 还记录随机种子、配置和数据归档 SHA-256。

阶段试跑使用 595 个标注窗口和 5,357 个未标注候选窗口。两次运行的训练索引和标准化参数一致，重载各自最佳检查点后复现了下列指标。完整数据审计和逐轮记录见 [pilot-results.json](docs/pilot-results.json)。

| 方法 | 最佳轮 | 验证准确率 | 验证 macro-F1 | 最佳轮伪标签接收率 |
| --- | ---: | ---: | ---: | ---: |
| 监督 1D-CNN | 4 | 90.00% | 0.9041 | — |
| FixMatch | 3 | 90.00% | 0.9033 | 28.71% |

本次单种子验证中，FixMatch 的 macro-F1 比监督基线低约 0.08 个百分点。它说明两种方法均能完成训练和验证，是否能提升性能仍需正式实验。

标签比例可通过 `--fraction` 调整，正式的多比例、多种子对比、测试集混淆矩阵和局限性分析留给后续阶段。

## 参考资料

- Anguita et al. (2013), [A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)；[UCI HAR 数据卡](https://doi.org/10.24432/C54S4K)。
- Reiss & Stricker (2012), [PAMAP2](https://doi.org/10.1109/ISWC.2012.13)；Weiss (2019), [WISDM 数据卡](https://doi.org/10.24432/C54G8H)。
- Sohn et al. (2020), [FixMatch](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)。
- Wen et al. (2021), [Time Series Data Augmentation for Deep Learning](https://doi.org/10.24963/ijcai.2021/631)。
