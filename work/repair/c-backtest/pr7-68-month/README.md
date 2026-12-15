# PR #7 预测快照的 68 个月回测

本目录的预测和组合统计使用同一份 PR #7 预测，持有期为 2021 年 1 月至 2026 年 8 月。`predictions.parquet` 的 SHA-256 为 `68d1722210ba371a6d6e39da74c4ec465721284f44bb295297a6de673f002e5c`。评估代码来自合入 PR #8 的提交 `707af84d5127d4a2486580600df546921ece9885`。

| 新版预测的回测口径 | 缺失持仓收益（去重后的证券 × 月份） | 四组共同连续净值 |
| --- | ---: | ---: |
| 默认回测 | 70 | 1 月 |
| 加入原 PR #6 台账 | 24 | 1 月 |
| 加入本次 24 条事件核查 | 0 | 68 月 |

| 组合 | 10 bps 累计净收益 | 最大回撤 | 月均双边成交额占比 |
| --- | ---: | ---: | ---: |
| A · Ridge 直选 | 23.79% | −53.52% | 67.35% |
| B · Huber–Ridge 直选 | 92.69% | −39.43% | 78.58% |
| C · Ridge 缓冲 | 27.15% | −54.28% | 46.88% |
| D · Huber–Ridge 缓冲 | 95.46% | −40.19% | 60.19% |

`monthly.csv` 含 0、10、25、50 bps 四档费用的逐月结果，`scorecard.csv` 含同一预测快照的预测统计和组合绩效。10 bps 下，B 相对 A 的月均净收益差为 +0.57 个百分点，95% 区块 Bootstrap 区间为 +0.11 至 +1.18 个百分点。C−A 和 D−B 的月均净收益差区间均跨过零，两种缓冲组合的平均双边成交额均下降。

## 汇报后补充检验

在仓库根目录运行 `python work/repair/c-backtest/pr7-68-month/benchmark.py`。脚本读取本目录的 monthly.csv 和 sptr_monthly.csv，输出 benchmark_summary.csv。以下是各段复利累计收益。策略按双边成交收取 10 bps，现金按面板无风险利率计息，指数按美元含分红再投资收益计算，未扣跟踪费用。

| 起始持有月 | 月数 | A | B | C | D | 现金 | 标普 500 全收益 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021-01 | 68 | 23.79% | 92.69% | 27.15% | 95.46% | 19.58% | 122.65% |
| 2021-02 | 67 | 10.62% | 77.45% | 13.62% | 80.01% | 19.57% | 124.92% |
| 2021-04 | 65 | −3.03% | 45.79% | −0.56% | 47.54% | 19.56% | 109.70% |

后两段分别剔除首月和首季度，沿用原持仓与交易费，区间起点净值重设为 1。2021 年 1 月 A/C 净收益为 11.91%，B/D 为 8.59%。四组当月均未持有 GME。三个区间内 D 均领先 B，但四组均落后于指数。D 在完整区间有 37 个月跑赢指数，最大回撤为 40.19%，指数为 23.87%。指数与选股池的市值和风格可能不同，累计收益差包含风险暴露差异。

指数数据取自 [iShares IVV 的基准曲线](https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf)（SPTR，2026-12-15 读取）。保存页面源码后加参数 `--ivv-html 路径` 可提取 performance.benchmarkData 的日期及数值，按相邻月末比值重建月收益。基期为 2020-12-31，末期按课程数据截至 2026-08-28。CSV 日期为持有月首日标签。收益和差值以小数表示，gap_vs_sptr 为各段累计收益减指数累计收益，夏普基于月超额收益年化。

## 事件与估值

[`events.json`](events.json) 记录 23 条新事件及 STR 的更新。每条含证券、公开文件、事件日期、首次不再允许建仓的月份及对价。原先缺收益的 24 个证券月中，16 个在应用当时已知的交易资格后退出对应月份候选，另外 8 个仍入选并按收购对价、换股或股息记账。

有六条换股按课程面板的结算月末收盘价标记。JSON 保存证券、日期和换股比例，`build_settlements.py` 用组员已有的课程面板读取相应价格，再与 [PR #6 台账](../estimated-68-month/settlements.json) 合并为 117 条输入。LEV 使用发行人披露的月末报价。无法交易的 PRVL 和 AKUS CVR 在台账单独记录，现金情景采用已知现金对价。本轮实际持仓采用了 RFP 和 AKUS 的现金对价。PRVL、TBCP、NSTB、CNDA 的估值未进入这四组净值。

## 本地复跑

从仓库根目录运行，原始行情面板从课程渠道取得。预测、年度拟合记录、样本审计使用上述提交下的组内对应版本。

```bash
python work/repair/c-backtest/pr7-68-month/build_settlements.py --panel chars_final_with_names.parquet --output work/results/settlements.pr7.json
python work/code/backtest.py --predictions work/results/predictions.parquet --corporate-actions work/results/settlements.pr7.json --output work/results
python work/code/evaluate.py --output work/results --mode oos
```

完整逐股持仓、已解析的结算输入和含逐股贡献的归因底表通过组内渠道交接。
