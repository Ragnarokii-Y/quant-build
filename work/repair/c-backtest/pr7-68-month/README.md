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
| B · Huber–Ridge 直选 | 92.68% | −39.43% | 78.58% |
| C · Ridge 缓冲 | 27.15% | −54.28% | 46.88% |
| D · Huber–Ridge 缓冲 | 95.46% | −40.19% | 60.19% |

`monthly.csv` 含 0、10、25、50 bps 四档费用的逐月结果，`scorecard.csv` 含同一预测快照的预测统计和组合绩效。10 bps 下，B 相对 A 的月均净收益差为 +0.57 个百分点，95% 区块 Bootstrap 区间为 +0.11 至 +1.18 个百分点。C−A 和 D−B 的月均净收益差区间均跨过零，两种缓冲组合的平均双边成交额均下降。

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
