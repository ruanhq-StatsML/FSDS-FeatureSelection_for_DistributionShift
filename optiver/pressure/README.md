# Optiver 订单压力与后续波动

把成交后第一秒到第六十秒分开看。高压力组在最初几秒的 WAP 波动较大，后续差异随权重和价格口径变化。结果描述条件关联，不识别交易的因果冲击。

[图表及数据包](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53157149588/artifacts/18409170621) / [严格匹配的逐股结果](strict_stocks.csv) / [样本覆盖](coverage.csv) / [主要估计与区间](contrasts.csv)

## 怎样读

- 112 只股票，原始 38,382,741 个成交秒。取每个 600 秒桶内第 31–539 秒，保留 32,555,555 个可完整观察前后窗口的成交秒。同一成交秒只用一次，不叠加前 200、400 秒的副本。
- 订单压力是该秒成交股数除以前一秒买一、卖一挂量之和，方向不区分买卖。股内按可用成交秒的深度分五档。最低档是高压力候选，最高档是低压力候选。遇到切点并列数值归较低档。每秒成交股数完全相同时，这个对比同时反映深度的差异。
- 同股票、同 time_id、同秒成交股数、前 30 秒 WAP 实现波动率同十分位、前一秒价差同五分位。档位按每只股票自身计算，价差单位 bp。分档样本共 129,904 个可比组，组内先计算两边均值，再用两边较小的样本数加权，权重和 140,612。分档后按股票等权的前秒价差仍差 −1.185 bp，采用更严格的配对进一步控制。
- 严格样本在满足上述所有条件的候选中，要求历史 RV 和价差各自的较大值最多为较小值的 1.05 倍，零仅匹配零。按两项相对差的平方和从小到大贪心匹配，同一条成交记录在单个方案内不重复配对。共 38,898 对，覆盖 112 只股票和 3,805 个 time_id，约占可用成交秒的 0.24%。结果只代表有可比样本的局部市场状态。
- 成交对等权时，高低组平均压力分别为 0.9120 和 0.1346，成交量均为 131.33 股，历史 RV 为 8.1670 和 8.1637 bp，前秒价差为 2.44926 和 2.44918 bp。桶内平均成交秒位置仍相差约 5.2 秒。
- 股票等权先算每股平均配对差，再取均值，每股权重相同。成交对等权让每一对的权重相同，活跃股票影响更大。严格样本每股最少 1 对，故展示两种口径，并报告每股至少 50 对的敏感性分析。严格匹配股票等权时，五个区间均不能排除零。

![分段波动差](01_pressure.png)

## 持续性

使用一档 WAP 或中间价，秒收益为 10,000 × 相邻价格比的自然对数，单位 bp。缺秒沿用本桶最近一次报价。前 30 秒覆盖 t−30 到 t−1 的收益。未来从 t+1 开始，成交当秒收益剔除。区间波动差先对每个事件计算收益平方均值的平方根，再做高减低。按区间长度标准化便于比较。

![逐秒和每五秒的差异](02_path.png)

前 30 秒累计 RV 差为 +0.0735 bp（严格匹配、成交对等权），其中包含冲击最强的开头几秒。单独提取第 11–30 秒后，标准化波动差为 +0.0104 bp/√秒，区间包含零。累计差仍为正无法证明冲击连续持续到第 30 秒。

![替代权重与价格口径](03_checks.png)

## 统计与复算

按 time_id 将不同股票的同一个时间桶放在一起，对固定匹配结果的聚类影响函数施加 4,999 次高斯乘子扰动，种子 20270101。以最大绝对标准化偏差计算 95% 同时置信区间。同一方案、同一价格口径内，五个分段、五个累计期限、60 个逐秒点和 12 个五秒段分别校正。未对全部探索方案一起校正。分档和匹配固定，股票总体固定，未覆盖重选配对或跨桶序列依赖的不确定性。配对内相隔至少 92 秒的复核避免两边所用报价重叠，不保证不同配对之间独立。

- bucket 只控制股票、时间桶和股数，joint 增加历史 RV 档及价差档。strict 在 joint 内增加两项 5% 限制、无放回配对。apart 在 joint 内加 92 秒间隔并配对。strict_apart 同时施加两项 5% 限制与 92 秒间隔。
- 无冒号的方案按股票等权，:50 仅限支持权重至少 50 的股票并按股票等权，:pooled 按配对等权。wap 和 mid 分别代表 WAP 和中间价。cum 是累计 RV，seg 是分段 RV，rate 是标准化分段 RV，sec 是逐秒绝对收益，five 是五秒段标准化 RV。数字后缀为区间结束秒数。lo 和 hi 分别为上下界，positive 是股票平均差为正的股票数。
- [源数据和匹配任务](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53156810341) · [统计任务](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53156928875) · [制图任务](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/runs/53157149588)。仓库中的 contrasts.csv 保留全部方案的累计、分段及平衡指标，逐秒和五秒序列保留 joint、strict、strict:pooled。完整表和各股各方案结果在数据包中。

使用 Python 3.12 在仓库根目录运行，安装 Noto CJK 字体后出图。输入文件按 ../sources.json 固定的版本和 Git blob ID 验证，逐股核对 ../manifest.csv 的行数。

```bash
python -m pip install -r optiver/requirements.txt matplotlib==3.10.3
for part in 0 1 2 3 4 5 6 7
do
    python optiver/pressure/match.py "$part"
done
python optiver/pressure/summarize.py matched
python optiver/pressure/plot.py results
```
