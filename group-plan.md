# ECON1501 金融科技概论 · 大作业完成计划（全员技术实战与零门槛落地版）

> **文档导读**：本计划专为五人合作小组定制，涵盖 **课程要求全文精译 → 零基础核心思路解析 → 全员技术+写作分工流水线 → 11.28–12.14 详细排期 → 标准文件目录 → 每人专属的 AI 编程提示词**。

---
## 📑 文档目录

- [0. `Option 2.pdf` 作业要求全文翻译](#0-option-2pdf-作业要求全文翻译)
 
- [1. 作业完成思路](#1-作业完成思路面向初学者的清晰解析)
  - [1.1 看懂原题](#11-一句话看懂我们要做什么)
  - [1.2 核心专业名词通俗词典](#12-核心专业名词通俗词典写代码与写论文必看)
  - [1.3 研究设计与四组对照实验](#13-我们的研究设计与四组对照实验2--2-矩阵)
  - [1.4 选股特征配置方案](#14-选股特征配置方案方案-a保底白名单--进阶升级包)
  - [1.5 关于缺失收益处理的合规简化原则](#15-关于缺失收益处理的合规简化原则)
- [2. 五人具体分工与交接流水线（全员代码 + 全员报告/PPT）](#2-五人具体分工与交接流水线全员代码--全员报告ppt)
  - [成员 A｜数据工程与样本审计（`work/code/data_prep.py`）](#成员-a数据工程与样本审计技术模块workcodedata_preppy)
  - [成员 B｜机器学习滚动预测模型（`work/code/models.py`）](#成员-b机器学习滚动预测模型技术模块workcodemodelspy)
  - [成员 C｜投资组合构建与成本回测（`work/code/backtest.py`）](#成员-c投资组合构建与成本回测技术模块workcodebacktestpy)
  - [成员 D｜统计检验、绩效汇总与学术图表（`work/code/evaluate.py`）](#成员-d统计检验绩效汇总与学术图表技术模块workcodeevaluatepy)
  - [成员 E｜系统流水线、异常收益诊断与全局统筹（`work/code/run.py` + `config.json`）](#成员-e系统流水线异常收益诊断与全局统筹技术模块workcoderunpy--configjson)
- [3. 完整推进日程表（11.28 — 12.14）](#3-完整推进日程表1128--1214)
  - [第一阶段：代码开发与回测冻结阶段（11月28日 – 12月5日）](#第一阶段代码开发与回测冻结阶段11月28日--12月5日共-8-天)
  - [第二阶段：期末报告与展示 PPT 合作制作阶段（12月6日 – 12月12日）](#第二阶段期末报告与展示-ppt-合作制作阶段12月6日--12月12日共-7-天)
- [4. 最终产出目录结构](#4-最终产出目录结构)
- [5. 每位成员专属的【AI 编程提示词】（复制即用）](#5-每位成员专属的ai-编程提示词复制即用)
  - [给【成员 E】先跑的 AI 提示词（`config.json`、`run.py` 等）](#给成员-e先跑的-ai-提示词生成-configjsonrequirementstxtrunpy-与-readmemd)
  - [给【成员 A】的 AI 提示词（`data_prep.py`）](#给成员-a的-ai-提示词生成-workcodedata_preppy)
  - [给【成员 B】的 AI 提示词（`models.py`）](#给成员-b的-ai-提示词生成-workcodemodelspy)
  - [给【成员 C】的 AI 提示词（`backtest.py`）](#给成员-c的-ai-提示词生成-workcodebacktestpy)
  - [给【成员 D】的 AI 提示词（`evaluate.py`）](#给成员-d的-ai-提示词生成-workcodeevaluatepy)

---
## 0. `Option 2.pdf` 作业要求全文翻译

### ECON1501 金融科技导论 · 大作业选项二：量化投资策略
**授课教师：张澄宇（Chengyu Zhang） ｜ 2026 版**

#### 一、 总体说明（General Information）
最多 **5 名学生** 组成一个小组。请使用金融数据和机器学习方法预测股票收益率、构建投资策略，并评估其表现。课堂展示（Presentation）和期末论文（Term Paper）合计占课程总成绩的 **35%**。

请从一个简单的基准模型（Baseline）出发，随后在**预测模型、选股信号或投资组合构建规则**上探究一项动机明确的改进。你们需要解释清楚背后的金融问题、为什么该问题重要、你们的方法为何能提供帮助，以及该方法可能引入什么新风险。**严谨的负面结果（即改进未能提升收益）同样具有很高的学术价值**：单纯堆砌模型复杂度或仅仅展示回测高收益，并不能构成一个优秀的项目。

#### 二、 提供材料与数据集（Provided Materials and Dataset）
本选题提供的材料包括：本说明文档、数据文件 `chars_final_with_names.parquet`，以及两个 Python 示例脚本 `penalized_linear.py` 和 `portfolio_analysis.py`。脚本中已内嵌特征白名单，不需要额外的特征说明 CSV 文件或市场收益率文件。

该 Parquet 文件包含 **529,082 条“股票-月份”观测记录、198 个列字段，涵盖 6,561 只独立证券**。其 140 个月度标签跨度为 **2015 年 1 月至 2026 年 8 月**。这是一个以美元计价的美股面板数据集，由 CRSP 和 Compustat 数据库整合而成，包含 147 个精选股票特征（Characteristics），以及 51 个证券代码、日期、结果变量、实施辅助及数据溯源字段。每一对 `(permno, eom)` 组合在表中是唯一的。

| 字段名称 | 含义解释 |
| :--- | :--- |
| `permno`; `id` | 证券唯一识别码。在本版本数据中，`id` 等于 `permno`；它不是公司码与证券码的拼接。 |
| `gvkey`, `iid` | 公司识别码与证券发行码。请将其作为字符串保留（包括前导零）。在跨库匹配证券时需考虑历史有效日期。 |
| `date`; `eom` | 最后一次源数据收益率观测日期（`date`）；日历月末标签（`eom`）。两者均不是经过认证的财务报表实际披露时间戳。 |
| 147 个精选特征 | 涵盖基本面、估值、盈利能力、企业投资、历史收益率、流动性、风险及综合指标。区分大小写的精确白名单已内嵌在 `penalized_linear.py` 中。 |
| `ret_exc_lead1m` | **下个月的超额收益率：即本项目的预测目标**。超额收益率等于股票总收益率减去数据集隐含的无风险收益率。 |
| `ret`; `ret_exc` | **当前行所在月份**的总收益率与超额收益率。它们不是未来预测目标。所有收益率均采用小数格式：`0.01 = 1%`。 |
| `me`, `market_equity` | 证券总市值（单位：百万美元）；在本版本中两列数值一致。`prc` 为每股价格（单位：美元）。 |
| `ticker`, `company_name` | 历史展示用的股票交易代码与公司名称。公司名称可能会随时间变更，且部分记录缺失名称。对于缺失名称的持仓，请通过 `permno` 识别，**切勿仅因缺少名称就剔除该股票**。 |

作为入门参考：`be_me` 衡量账面市值比，`gp_at` 衡量毛利润与总资产之比，`at_gr1` 衡量总资产增长率，`ret_12_1` 衡量过去收益动量，`beta_60m` 衡量市场敏感度。请阅读示例脚本中的注释说明，并对你实际选用的信号作出经济学解释。**你不需要使用全部 147 个特征**。切勿自动把所有数值列都选作预测变量：结果列、识别码、数据源标记和名称核验元数据均不能作为预测特征。

#### 三、 信息时点与评估区间（Information Timing and Evaluation Period）
对于第 $t$ 月观测到的特征，预测关系为：
$$x_{i,t} \longrightarrow y_{i,t+1}, \qquad y_{i,t+1} = \text{ret\_exc\_lead1m}_{i,t}$$
**预测目标列已经在时间上向前平移对齐过了，切勿再次平移！** 请单独构造一个“持有月（Holding Month）”时间键，令其等于 `eom` 之后的下一个月，同时保留原始日期列。因此，对 2021 年 1 月收益率的预测，使用的是 2020 年 12 月的特征。数据集中最早可用的目标月份是 2015 年 2 月；而 2026 年 8 月的特征在本数据集中没有已观测到的 9 月结果。

正式评估的持有月区间为 **2021 年 1 月至 2026 年 8 月**（最多 68 个月度观测期）。请使用更早的数据进行模型开发。示例脚本采用了“扩展训练窗口（Expanding Training）”加“滚动两年验证窗口（Rolling Two-Year Validation）”的机制：

| 预测年份 | 训练集（目标持有月） | 验证集 | 测试集 |
| :--- | :--- | :--- | :--- |
| 2021 | 2015年2月 – 2018年12月 | 2019 – 2020 | 2021年1月 – 2021年12月 |
| 2022 | 2015年2月 – 2019年12月 | 2020 – 2021 | 2022年1月 – 2022年12月 |
| …… | …… | …… | …… |
| 2026 | 2015年2月 – 2023年12月 | 2024 – 2025 | 2026年1月 – 2026年8月 |

请利用验证集选择超参数，随后使用预测年份之前所有符合条件的已观测样本重新拟合（Refit）模型。特征截尾（Clipping）、缺失值填补（Imputation）和标准化缩放（Scaling）的参数**只能在当前的拟合样本上计算**。示例脚本在每个预测自然年内保持模型固定，而投资组合按月调仓。后续年份的年度重拟合可以使用更早测试年份中已经实现的收益率。这是一种按时间顺序更新的规则，但**绝不允许在偷看了整个测试集表现之后回过头修改研究设计**。如果有充分理由，也可以采用其他按时间顺序推进的训练划分设计，但必须保持相同的目标评估窗口且严禁引入未来信息。在本课程作业中，统一假定第 $t$ 月的特征在该月结束后即可获得，并用于第 $t+1$ 月的投资决策。

#### 四、 缺失值与数据核查（Missing Values and Data Checks）
缺失的预测特征不等于零。示例脚本将每个特征限制在拟合样本的 1% 和 99% 分位数之间（截尾），用拟合样本的中位数填补缺失值，最后进行标准化。这些变换阈值在进入验证集或测试集预测时必须冻结；**严禁对实际实现的收益率做截尾处理**。如果采用不同的预处理规则，请加以说明。在监督学习拟合时需剔除未来结果缺失的样本，但**严禁利用“未来收益率是否缺失”这一事后信息来筛选可投资股票池、给股票排序或重新分配投资组合权重**。

本数据集共有 5,957 条缺失的前瞻收益率记录：其中 3,497 条来自最后一个特征月（2026 年 8 月），2,460 条来自更早的月份。部分有效的前瞻收益率在下一个月并没有对应的证券行（例如退市结算），因此请直接使用当前行提供的 `ret_exc_lead1m`，而不要通过连接下一月数据行来获取收益。切勿使用经过不同方式处理的 `ret_exc_wins` 列来替代预测目标。

如果某只被选入组合的持仓股票缺失实际收益率，请**保留该持仓，并将受影响的月份标记为“不可评估（Unevaluable）”**。你们可以选择使用有据可查的外部历史数据修复缺失收益率（此项为**可选而非强制**）；若进行修复，必须在提交的代码和报告中记录证券代码、持有月、数据来源、单位、公司行动处理及具体改动。**严禁静默地用 0 填补、直接删掉该持仓，或用事后视角挑选替代股票**。在没有外部数据修复的情况下，请如实披露数据覆盖缺口，且不要展示跨越缺口的完整 68 个月累计收益或最大回撤。示例脚本会自动报告该问题，并将连续净值评估限制在首个缺口之前的有效初始区间内。

对于异常巨大的收益率，应当进行核查，而不是因为它们损害了策略表现就直接删除。任何基于价格、市值、流动性或异常值的过滤规则，都必须仅使用建仓时点已知的信息预先设定，并在全样本期内保持一致。2026 年的所有收益率观测值均来自 Compustat，而更早期的观测值主要来自 CRSP。2026 年 8 月虽然带有 8 月 31 日的月末标签，但其底层源数据日期最晚只到 8 月 28 日，因此不应将其表述为经过独立核验的月末最后交易日完整收益。请在报告中解释这一数据源切换和末尾期限制。

#### 五、 投资组合规则与收益核算（Portfolio Rules and Return Accounting）
按月调仓，每个月合计持有 **100 至 200 只独立股票**（多头与空头持仓数量合并计算）。允许采用纯多头（Long-only）、多空对冲（Long-short）或纯空头（Short-only）策略。必须在查看测试集表现之前明确定义选股规则、头寸规模、敞口及建仓日资格筛选条件。权重为零的股票不得计入持仓数量。作业不强制要求实现市场中性（Market Neutrality）。

投资组合不应将自由裁量的现金（Discretionary Cash）作为主动投资配置。若包含空头头寸，需区分必要的融资或抵押品余额与主动现金择时策略，并说明初始资金、卖空所得、保证金、借贷和费用的处理方式；卖空不是免费资金的来源。定义每只股票相对于月初组合净值的权重 $w_{i,t}$，并报告：
$$G_t = \sum_i |w_{i,t}| \quad (\text{总敞口 Gross Exposure}), \qquad N_t = \sum_i w_{i,t} \quad (\text{净敞口 Net Exposure})$$
示例脚本使用 $G_t = 1$：例如等权纯多头持仓、多空各 0.5 的等权组合，或敞口为 $-1$ 的纯空头组合。这只是起点示例，并不代表美元中性就能保证零市场 Beta。若采用不同的敞口或加权惯例，请予以解释和论证。

本数据集支持构建自包含的现金基准（Cash Benchmark）。对于持有月 $u$，可通过以下关系还原数据集隐含的月度无风险收益率：
$$r_{f,u} = \text{ret}_{i,u} - \text{ret\_exc}_{i,u}$$
在同一时间截面内，所有股票的这一差值是相同的。这是数据集自带的无风险序列，而非外部导入的国债收益率。在评估已实现收益时，请使用**持有月当月**的无风险利率；注意在建仓日（上月末）它并不是一个已知的预测变量。

在示例脚本简化的融资核算惯例下，股票和融资余额分别赚取各自的总收益，组合当月毛总收益（Gross Return）与扣费后净总收益（Net Return）分别为：
$$r_{p,u}^{\text{gross}} = r_{f,u} + \sum_i w_{i,u} y_{i,u}, \qquad r_{p,u}^{\text{net}} = r_{p,u}^{\text{gross}} - c T_u$$
其中 $c$ 是每交易一美元股票所支付的成本率，$T_u$ 是当月股票买入与卖出绝对总金额除以组合期初净值（即双边成交额比例）。示例脚本对首月初始建仓同样收取交易费，并将本月新目标权重与上月结算后自然漂移的持仓权重（Drifted Previous Holdings）进行比较；注意这一成交量口径**不是单边换手率（Half-turnover）**。请报告核算口径与成本假设（例如每美元交易成本 10 个基点，即 $10\text{ bps}$，意味着 $c = 0.001$），并展示策略对不同交易成本的敏感性。做空策略还必须额外讨论融券可得性、融券费率以及示例脚本未包含的融资条款。

#### 六、 Python 工作流（Python Workflow）
请使用 Python 完成开发。`pandas`、`numpy`、`pyarrow` 和 `scikit-learn` 等常规库足以运行提供的示例，无需付费 API、GPU、大语言文本模型或外部因子文件。安装依赖命令为：
`python3 -m pip install numpy pandas pyarrow scikit-learn`
1. **拟合与预测**：`penalized_linear.py` 读取 Parquet 文件，筛选内嵌特征，构造持有月日期，按时间顺序拟合基准线性模型，并输出带有识别码、实际结果与时点信息的预测表。默认模型为岭回归（Ridge）。
2. **构建与评估组合**：`portfolio_analysis.py` 对预测分排序，在持仓规则内构建组合，计算数据覆盖率、敞口、交易成本和投资绩效。默认构建 100 只股票的等权纯多头组合，缺失结果保持可见。

仅仅直接运行初始脚本不足以构成一个优秀的项目：你们需要解释自己的选择、检验一项有实质意义的扩展，并审视其局限性。

#### 七、 评估与经济学解释（Evaluation and Interpretation）
请**将统计预测表现与投资组合表现分开报告**。以“预测所有股票超额收益均为 0”作为样本外统计基准，计算样本外可决系数 $R^2_{\text{OOS}}$：
$$R^2_{\text{OOS}} = 1 - \frac{\sum_{i,u}(y_{i,u} - \hat{y}_{i,u})^2}{\sum_{i,u} y_{i,u}^2}$$
请说明评估起止日期及有效观测标签数量。负的 $R^2_{\text{OOS}}$ 意味着预测值的平方误差大于全零预测，但这本身并不直接决定投资组合是否盈利（因为选股更依赖横截面相对排序）。

对于投资策略，需同时展示毛收益（扣费前）和净收益（扣费后），并与数据集推导出的现金基准进行对比。欢迎增加其他简单的选股基准（需说明股票池、时点、缺失处理与成本）。切勿把筛选后样本的均值直接称为“整个美国股市”。对于可评估区间，**至少需要报告以下指标**：
- 月均总收益率、年化算术平均收益率、年化波动率，以及基于月度超额收益率计算的年化夏普比率（Sharpe Ratio）。
- 累计总收益率、几何年化收益率（CAGR）、最大回撤（Maximum Drawdown）及最差单月收益率（需注明发生日期）。请使用**总收益率（而非超额收益率）复利**来衡量投资者财富变化，最大回撤从初始财富 1 开始起算。
- 持仓股票数量、多空构成、总敞口与净敞口、成交额比例，以及交易成本敏感性分析。
- 标签与持仓收益的数据覆盖率、缺失结果说明，以及**连续可评估区间**内的累计总收益净值曲线图（严禁用零收益强行跨过缺失月份）。

请从经济学角度解释结果：为什么所选信号能预测收益？模型依赖什么假设？交易成本或风险如何吞噬表面上的优势？策略表现是否集中在少数几只股票或少数几个月份上？优秀的报告会坦诚面对失败的假设和数据局限。请规范引用外部思想、数据和代码，声明实质性的 AI 辅助情况；**每位小组成员都必须能够解释所提交的分析内容**。

#### 八、 课堂展示与期末论文（Presentation and Term Paper）
- **课堂展示**：在第 14–16 周进行，暂定每组 **20 分钟展示 + 3–5 分钟问答**。**至少由两名成员上台主讲**，全体成员均需准备好回答提问。请在展示开始前将幻灯片副本发送至 `chengyu.zhang@sjtu.edu.cn`。
- **内容结构**：需包含执行摘要（Executive Summary）、金融动机与策略设计、数据与信息时点、模型选择与统计评估、投资组合表现及图表，以及风险、局限性与潜在改进方向。请对不常见的金融术语给出定义，并解释每项方法论选择为何契合研究问题。
- **期末论文格式**：必须使用 **11 号字体（11-point type）、双倍行距（Double Spacing），全文最多不超过 15 页（包含所有图表、表格和附录）**。中文教学班可使用中文或英文撰写与展示。必须包含一页封面，写明论文标题、全员姓名、学号，并**明确列出每位成员的个人贡献**。
- **期末提交**：在**期末考试前一晚午夜（24:00）之前**，每组向 `chengyu.zhang@sjtu.edu.cn` 发送一封邮件，提交 **1 份报告 PDF** 和 **可复现的 Python 代码包**。需在代码注释或报告中指明主入口文件、完整运行命令和依赖包版本，记录任何外部数据修复及 AI 协助说明。**切勿在邮件中附带教师提供的大型原始数据集，也严禁外传受限数据**。

---

## 1. 作业完成思路（面向初学者的清晰解析）

### 1.1 一句话看懂我们要做什么
把我们想象成一家管理着 1 美元初始资金的量化基金。从 **2020 年 12 月底**开始，每个月月底我们根据当时市场上每只美国股票的基本面和历史交易特征，用机器学习模型给它们预测**下个月能跑赢银行存款利息多少（即“超额收益率”）**，挑出得分最高的 **150 只股票**等金额买入；等下个月结束后，结算盈亏并扣除买卖手续费。把这个月底调仓动作连续重复 **68 个月**（2021年1月—2026年8月），检验我们的改进方法是否真的有效。

### 1.2 核心专业名词通俗词典（写代码与写论文必看）

| 常见量化术语 | 严谨且易懂的解释 | 在本项目中的具体体现 |
| :--- | :--- | :--- |
| **超额收益率（Excess Return）** | 股票总收益率减去同期无风险利率（相当于存银行或买短期国债的保底收益）。 | 预测目标 `ret_exc_lead1m` 就是下月超额收益。如果预测为 `0.02`，代表预计下月比无风险利率多赚 2%。 |
| **防未来函数（No Look-ahead Bias）** | 站在历史某一天做决策时，绝对不能偷看那天之后才发生的数据。 | 预测 2021 年的股票时，模型只能用 2020 年底及以前的数据训练；做数据去极值、标准化时，平均值和标准差也只能用历史训练集算。 |
| **岭回归（Ridge，基准模型）** | 带惩罚项的普通线性回归。它通过最小化“预测误差的平方和”来找规律，同时限制特征权重不要过大以防死记硬背（过拟合）。 | 它的弱点是：**平方项会极度放大个别暴涨暴跌妖股的影响**（比如一只股票单月暴涨 300%，平方误差极大，会把整条回归线强行拽歪）。 |
| **Huber-Ridge（我们的模型改进）** | 抗极端值的稳健线性回归。对正常波动的股票依然算平方误差；一旦某只股票误差超过阈值 $\delta$，就改成算绝对值（线性）误差。 | 这样少数暴涨暴跌的极端异常股就不会绑架整个模型，让模型对绝大多数普通股票的**相对排名预测**更稳健。 |
| **Rank IC（秩信息系数）** | 衡量“打分排名”准不准的指标。把当月所有股票的“预测得分排名”和“实际收益排名”算斯皮尔曼相关系数（取值 -1 到 1）。 | 哪怕模型预测具体涨百分之几有偏差（导致 $R^2_{\text{OOS}}$ 为负），只要高分股确实排在前面涨得更多（月均 Rank IC 显著大于 0，比如 0.02~0.05），选股策略就能赚钱。 |
| **漂移权重（Drifted Weight）与双边成交额（$T_u$）** | 上个月等权买入两只各占 50% 的股票，一个月后涨得多的那只占比会自动变成 55%（这就是权重自然漂移）。下月调仓时，把所有股票“新目标权重与漂移后老权重之差的绝对值”加起来，就是双边成交额比例 $T_u$。 | 首月从全现金建仓买入 100% 股票，$T_1 = 1.0$；后续换掉一半股票大约会产生 $T_u \approx 1.0$（买 50% + 卖 50%）。交易费 = 费率 $c \times T_u$。 |
| **缓冲区规则（Buffer Rule，我们的交易改进）** | 防止为了微小排名波动而频繁买卖交手续费的机制。如果一只老持仓上个月排第 140 名，这个月掉到第 155 名，直接换掉它可能得不偿失。 | 规则：**每月前 100 名无条件买入；老持仓只要当月还没跌出前 200 名就优先保留**；最后如果还不满 150 只，再按当月排名从高到低补齐。 |

### 1.3 我们的研究设计与四组对照实验（2 × 2 矩阵）
为了清晰拆解“模型改进”与“交易规则改进”各自到底贡献了多少收益或省了多少手续费，我们在完全相同的股票池（月底股价 $\ge 5$ 美元、市值 $\ge 1$ 亿美元，排除仙股与微盘股噪音）和特征集下，运行以下四组对照策略：

| 策略代号 | 预测模型 | 月度选股规则（均等权持有 150 只，每只权重 1/150） | 对比意义（写进报告的核心逻辑） |
| :--- | :--- | :--- | :--- |
| **Group A（纯基准）** | Ridge（岭回归） | **Top-150 直选**：每月直接买得分最高的前 150 名 | 最朴素的起点基准 |
| **Group B（仅改模型）** | **Huber-Ridge（稳健回归）** | **Top-150 直选**：每月直接买得分最高的前 150 名 | **对比 B − A**：固定交易规则，纯粹检验抗极端值模型能否提高 Rank IC 和选股毛收益 |
| **Group C（仅改交易）** | Ridge（岭回归） | **100/200 缓冲区**：锁前 100 + 老持仓前 200 保留 + 顺延补齐 | **对比 C − A**：固定基准模型，纯粹检验缓冲区省下的交易手续费是否大于错失新股的代价 |
| **Group D（双剑合璧）** | **Huber-Ridge（稳健回归）** | **100/200 缓冲区**：锁前 100 + 老持仓前 200 保留 + 顺延补齐 | **对比 D − B 与 D − A**：检验综合方案在不同手续费率（0/10/25/50 bps）下的最终净收益优势 |

### 1.4 选股特征配置方案（方案 A：保底白名单 + 进阶升级包）
教师脚本 `penalized_linear.py` 内置了精确的 147 个特征白名单。为了兼顾稳妥落地与学术新意，我们在 `config.json` 中预设**经典均衡 10 因子**作为默认配置，同时提供两套已核对存在于 147 白名单中的**高亮点特色因子组合**。成员 A 和 B 在开发阶段只需修改配置文件中的列表即可一键对比测试（**注意必须在看正式测试集净值前，仅凭 2019–2020 开发期验证集表现选定最终使用哪一套，严禁事后挑拣**）：

1. **默认保底包（经典多维度 10 因子，机制全面好解释）**：
   - 估值：`be_me`（账面市值比）、`ocf_me`（经营现金流市值比）
   - 盈利与投资：`gp_at`（总资产毛利率）、`at_gr1`（总资产增长率，反映盲目扩张负效应）、`capx_gr1`（资本支出增长率）
   - 动量与反转：`ret_12_1`（过去12个月剔除最近1个月的中期动量）、`ret_1_0`（最近1个月短期反转）
   - 风险与流动性：`beta_60m`（60个月市场Beta）、`ivol_capm_252d`（特质波动率）、`ami_126d`（Amihud非流动性指标）
2. **备选进阶包一：【高质量护城河 + 盈利惊喜】10 因子（基本面量化风格，故事性极强）**：
   - 综合质量与安全：`qmj_prof`（盈利质量综合分）、`qmj_safety`（财务安全度）、`f_score`（Piotroski 基本面健康度得分）
   - 现金流与内生盈利：`cop_at`（经营现金利润率）、`fcf_me`（自由现金流收益率）
   - 盈利惊喜与研发壁垒：`niq_su`（季度标准化预期外盈利 SUE，捕捉财报超预期）、`rd_me`（研发投入市值比）
   - 审慎经营与动量确认：`noa_at`（净经营资产占比，识别财务水分）、`resff3_12_1`（剔除三因子风险后的纯粹残差动量）、`turnover_126d`（换手率）
3. **备选进阶包二：【错误定价套利 + 低波防御】10 因子（行为金融学风格，学术味浓）**：
   - 行为错误定价：`mispricing_perf`（绩效类错误定价综合得分）、`mispricing_mgmt`（管理层投融资类错误定价得分）
   - 股东真实回报：`eqnpo_me`（净股票回购加分红收益率，衡量管理层回馈股东意愿）、`intrinsic_value`（内在价值比）
   - 低特质风险异象：`betabab_1260d`（抗Beta套利因子）、`ivol_ff3_21d`（三因子特质波动率）、`rmax5_21d`（近一月最高5日均值，规避散户彩票股炒作）
   - 价格趋势与流动性：`prc_highprc_252d`（距离52周最高价比例，锚定效应动量）、`ret_6_1`（半年期动量）、`zero_trades_126d`（零交易日流动性指标）

### 1.5 关于缺失收益处理的合规简化原则
遵循 `Option 2.pdf` 第 3 页说明及教师 `portfolio_analysis.py` 标准逻辑：**我们不引入繁琐且易出错的外部数据库手工补数**。当某月选中的 150 只持仓中出现未来实际收益缺失（`stock_exret` 为空）时：
1. 严禁删掉该股票、严禁替换为第 151 名、严禁把缺失收益当成 0。
2. 原样保留 150 只持仓记录，将该月状态标记为 `missing_selected_outcome`。
3. **累计净值曲线与夏普/回撤指标**严格截取从 2021 年 1 月起到**首个缺失持仓月之前**的连续有效评估区间（Contiguous Evaluable Prefix）；同时额外统计各策略在所有“当月 150 只收益齐全月份”上的独立单月毛收益均值作为补充印证，在报告中坦诚披露覆盖率缺口与 2026 年 Compustat 数据源切换事实。这完全符合课程最高规范要求。

---

## 2. 五人具体分工与交接流水线（全员代码 + 全员报告/PPT）

> **分工设计原则**：每位成员均独立负责一个核心 `.py` 技术模块（A→B→C→D 构成主业务链，E 负责轻量级主控串联与异常体检脚本并统筹全局），同时每人认领自己最熟悉的报告章节与 PPT 页面，实现“谁写的代码、谁出的数据、谁讲透原理”。
>
> **统一交接规矩**：每次代码或结果文件交接时，在群里发一条标准消息：「`文件路径 + 所用 config 版本 + 月份范围 + 总行数 + 一条运行命令`」；下游同学收到后先跑通检查列名和行数，确认无误再继续。

---

### 成员 A｜数据工程与样本审计（技术模块：`work/code/data_prep.py`）
- **技术任务怎么做**：
  1. 参考教师 `penalized_linear.py` 中的 `load_panel` 函数，读取原始 `chars_final_with_names.parquet`，校验 `(permno, eom)` 唯一性及日期合法性，验证所选 10 个特征均在 147 列白名单内。
  2. 构造持有月主键 `date`（等于 `eom` 下个月的第 1 天，如 `2020-12-31` 对应 `2021-01-01`），提取当月隐含无风险利率 `risk_free`（按 `eom` 月份算 `ret - ret_exc` 的中位数并映射到对应持有月），计算个股持有月总收益 `stock_return = stock_exret + risk_free`（其中 `stock_exret` 直接取原始 `ret_exc_lead1m`，**绝不再平移**）。
  3. 实施建仓日资格过滤：保留月底股价 `prc >= 5.0` 且总市值 `me >= 100.0`（百万美元）的股票作为可投资候选池（注意：绝对不能用 `stock_exret` 是否缺失来过滤候选池！）。
  4. 生成月度数据覆盖审计表 `data_audit.csv`（统计每月原始股数、过滤后候选股数、有效收益标签数、缺失标签数、特征缺失率、无风险利率值，标注 2026 年数据源切换及 2026-08 源日期截至 8 月 28 日的情况）。
- **报告与 PPT 分工**：
  - **报告（约 2.5 页）**：撰写第 2.1–2.2 节【数据集结构、信息时点对齐、可投资股票池筛选规则、特征经济学机制解释、数据局限性（CRSP 转 Compustat 及末尾月覆盖）】。
  - **PPT（3 页）**：制作数据概览时间轴图、10 大选股特征机制表、数据审计与覆盖率说明页；准备答辩时关于数据清洗细节的提问。
- **最终代码与数据产出**：`work/code/data_prep.py`、`work/results/candidate_panel.parquet`、`work/results/data_audit.csv`。
- **实现什么功能**：把庞大的原始数据清洗成时间严丝合缝、无未来信息泄露、符合可投资门槛的标准候选股票面板。
- **交接给谁**：将 `candidate_panel.parquet` 交给 **成员 B**（训练模型）；将 `data_audit.csv` 交给 **成员 D**（画覆盖率图）和 **成员 E**（全链集成）。

---

### 成员 B｜机器学习滚动预测模型（技术模块：`work/code/models.py`）
- **技术任务怎么做**：
  1. 读取成员 A 生成的 `candidate_panel.parquet`，严格按照课程规定的年度扩展窗口切分数据（以预测 2021 年为例：训练集 2015-02 至 2018-12，验证集 2019-01 至 2020-12，重拟合集 2015-02 至 2020-12，测试集 2021-01 至 2021-12；逐年推进至 2026-08；同时支持 `--mode dev` 仅以 2019-2020 为开发测试期用于前期选特征调测）。
  2. 复用并封装严格的防泄露预处理器（仅在当前拟合集全部候选样本上计算 1%/99% 分位数截尾界、中位数填补值与 `StandardScaler` 均值方差，冻结后转换验证集/测试集；监督回归拟合仅使用 `stock_exret` 非空的样本，但预测打分对测试集全部候选股输出）。
  3. 实现两套带截距的预测模型，超参数网格统一设为 $\lambda \in \{0.0001, 0.001, 0.01, 0.1, 1, 10\}$：
     - **基准 Ridge**：调用 `sklearn.linear_model.Ridge(alpha = lambda * n_fit)`。
     - **改进 Huber-Ridge**：自定义损失函数（残差绝对值 $\le \delta$ 时为 $0.5 r^2$，超出时为 $\delta(|r| - 0.5\delta)$，加上惩罚项 $0.5 \lambda \|\beta\|^2$，截距不惩罚），其中自适应阈值 $\delta = \max(0.0001, 1.345 \times 1.4826 \times \text{MAD}(y_{\text{fit}}))$，使用 `scipy.optimize.minimize(method='L-BFGS-B')` 配合解析梯度高速求解。
  4. **验证集选参**：在验证集上按月计算预测分与真实超额收益的斯皮尔曼秩相关系数（Spearman Rank IC），选出验证集**月均 Rank IC 最高**的 $\lambda$（若平手选较大 $\lambda$），再用该年之前全部历史重拟合，输出测试集每只股票的 `pred_ridge` 和 `pred_huber`。
- **报告与 PPT 分工**：
  - **报告（约 3 页）**：撰写第 2.3 节与第 3.1 节【滚动窗口设计、防泄露预处理、Ridge 平方损失对极端收益的脆弱性、Huber-Ridge 数学原理与自适应 $\delta$ 机制、年度超参数演变与特征权重分析】。
  - **PPT（4 页 + 上台主讲人之一）**：制作滚动时间窗示意图、Ridge vs Huber 抗极端值原理对比图、特征系数与统计预测表现页，负责展示环节前中段（约 7 分钟）的技术讲解。
- **最终代码与数据产出**：`work/code/models.py`、`work/results/predictions.parquet`、`work/results/model_fits.csv`（记录每年选出的 $\lambda$、$\delta$、收敛状态、验证集 IC、10 个特征的回归系数）。
- **实现什么功能**：站在每年年初的真实历史时点，为未来一年每个月的数千只候选股生成稳健、无未来函数污染的超额收益预测打分。
- **交接给谁**：将 `predictions.parquet` 交给 **成员 C**（构建组合回测）和 **成员 D**（算预测准确度指标）；将 `model_fits.csv` 交给 **成员 D/E**。

---

### 成员 C｜投资组合构建与成本回测（技术模块：`work/code/backtest.py`）
- **技术任务怎么做**：
  1. 参考教师 `portfolio_analysis.py` 的漂移权重与成本核算逻辑，读取成员 B 的 `predictions.parquet`，按月循环构建 **A、B、C、D 四组等权纯多头组合**（每组固定持有 $N=150$ 只股票，单股目标权重 $w = 1/150$，总敞口 $G_t=1$，净敞口 $N_t=1$，现金主动配置权重为 0）。排序时严格以 `(预测分降序, permno升序)` 打破平局。
  2. 实现两套选股器：
     - **Top-150 直选（用于 A 组配 `pred_ridge`，B 组配 `pred_huber`）**：每月直接取排序前 150 名。
     - **100/200 缓冲区选股（用于 C 组配 `pred_ridge`，D 组配 `pred_huber`）**：首月直接取前 150 名；从第 2 个月起，先无条件入选当月排名前 100 名；再从当月排名第 101–200 名中挑出“上月目标持仓里已有的老股票”按当月排名依次补入（最多补满 150 只）；若仍不足 150 只，再从当月第 101 名起未入选的新股票中按排名顺延补足 150 只。额外记录每月通过缓冲区保留下来的老股票数量。
  3. 严格按教师脚本口径结算并遍历 **4 档费率情景 `cost_bps` $\in \{0, 10, 25, 50\}$**：
     - 检查当月 150 只持仓是否全部具备有效 `stock_exret`。一旦出现缺失，按教师脚本将当月标为 `missing_selected_outcome`，后续月份标为 `earlier_gap_prevents_NAV_and_drift_accounting`（同时额外单独算一列 `standalone_gross_return`：只要某月当月 150 只收益齐全，就记录其当月静态等权毛收益，方便做补充对比）。
     - 在连续有效区间内：算双边成交额比例 $T_u = \sum |w_{\text{target}} - w_{\text{drifted\_prev}}|$（首月从空仓建仓 $T_1 = 1.0$），扣除交易成本 $c \cdot T_u$，更新累计财富净值 `wealth`、现金基准净值 `cash_wealth`、回撤 `drawdown`，并精确更新月末漂移权重供下月调仓对比。
- **报告与 PPT 分工**：
  - **报告（约 3 页）**：撰写第 3.2 节与第 4.2 节【投资组合构建规则、100/200 缓冲区降低无效换手的机制、漂移权重与双边成本核算公式、换手率与不同费率下的净收益敏感性分析】。
  - **PPT（4 页 + 上台主讲人之一）**：制作 100/200 缓冲区图解、四组策略净值对比页、换手率与交易成本敏感性分析页，负责展示环节中后段（约 8 分钟）的投资表现讲解。
- **最终代码与数据产出**：`work/code/backtest.py`、`work/results/holdings.parquet`（四组每月 150 只明细）、`work/results/monthly.csv`（四组 × 四档费率的逐月收益、换手、费用、净值与状态表）。
- **实现什么功能**：模拟真实基金经理的月度买卖与记账过程，精确量化“少折腾能不能省下真金白银”。
- **交接给谁**：将 `holdings.parquet` 和 `monthly.csv` 交给 **成员 D**（统计检验与画图）和 **成员 E**（极端收益核查与全链集成）。

---

### 成员 D｜统计检验、绩效汇总与学术图表（技术模块：`work/code/evaluate.py`）
- **技术任务怎么做**：
  1. 读取 `data_audit.csv`、`predictions.parquet`、`model_fits.csv`、`holdings.parquet` 和 `monthly.csv`，将**统计预测评估**与**投资组合评估**分开计算，汇总输出核心总表 `scorecard.csv`：
     - **统计预测表**：在全部已观测标签样本上，分别计算 Ridge 和 Huber-Ridge 的样本外 $R^2_{\text{OOS}}$（以全 0 预测为基准）、MSE、月均 Rank IC、Rank IC 中位数、IC > 0 的月份占比。
     - **投资绩效表**：针对四组策略共同连续可评估区间（以及各自的连续区间）与现金基准，严格计算 `Option 2.pdf` 要求的全部必报指标——月均总收益、年化算术收益、年化波动率、年化夏普比率（基于月净超额收益）、累计总收益、几何年化收益率（CAGR）、最大回撤（从初始净值 1 起算，附峰谷日期）、最差单月总收益（附月份）、平均双边成交额比例、平均成本及持仓 `beta_60m` 覆盖率。
     - **配对差异与 Bootstrap 置信区间**：针对模型改进（B−A）的月度 Rank IC 差，以及四组策略间的月度净收益差（B−A、C−A、D−B、D−A，在 10 bps 主情景下），编写 **6 个月移动区块自助法（Moving Block Bootstrap，固定随机种子 2026，重采样 2,000 次）**，计算 95% 置信区间，检验改进在统计上是否稳健。
     - **收益集中度归因**：找出主策略（D 组）收益贡献最大的前 3 个月份和前 5 只个股，验证收益是否过度依赖个别极端事件；并分别展示 2021–2025（CRSP期）与 2026（Compustat期）的分段统计。
  2. 使用 `matplotlib` 自动绘制 4 张高清（300 DPI）、排版干净的学术级英文/中文图表：
     - `figures/forecast_ic.png`：Ridge 与 Huber-Ridge 逐月累计 Rank IC 曲线及月度 IC 差柱状图。
     - `figures/performance.png`：共同连续可评估区间内 A/B/C/D 四组净值曲线（10 bps 扣费后）与无风险现金基准对比图（附水下回撤子图）。
     - `figures/cost_sensitivity.png`：0 / 10 / 25 / 50 bps 四档费率下四组策略的年化净收益（CAGR）与年化夏普对比柱状/折线图。
     - `figures/coverage.png`：68 个月候选股票池数量、有效标签比例及持仓缺失状态时间序列图（标出 2026 数据源切换线）。
- **报告与 PPT 分工**：
  - **报告（约 3.5 页）**：撰写第 4.1 节与第 4.3–4.4 节【样本外统计预测结果解读（为何 $R^2_{\text{OOS}}$ 可能偏低但 Rank IC 有效）、四组投资绩效全面对比、Bootstrap 显著性检验、收益集中度归因与分段稳健性分析】，并负责把全组图表嵌入报告对齐排版。
  - **PPT（3 页）**：制作核心指标汇总大表页、收益归因与显著性检验页，准备答辩时关于统计指标和夏普/回撤计算口径的提问。
- **最终代码与数据产出**：`work/code/evaluate.py`、`work/results/scorecard.csv`、`work/results/attribution_and_bootstrap.csv`、`work/results/figures/*.png`（4 张图）。
- **实现什么功能**：用严谨的统计学证据和高颜值可视化图表，客观公正地评判我们的策略到底成色几何。
- **交接给谁**：将全部汇总 CSV 与高清图片交给 **成员 E**（合并终稿与复现校验）及全组写作使用。

---

### 成员 E｜系统流水线、异常收益诊断与全局统筹（技术模块：`work/code/run.py` + `config.json`）
- **技术任务怎么做（代码量适中，重在架构清晰与合规检查）**：
  1. 维护全局唯一配置文件 `work/code/config.json`（集中管理 10 个特征列名、价格市值门槛、训练/测试起止年月、超参数网格、持仓股数 150、缓冲区阈值 100/200、费率列表 `[0, 10, 25, 50]`、Bootstrap 随机种子 `2026`）和依赖清单 `requirements.txt`。
  2. 编写主控入口脚本 `work/code/run.py`，支持命令行参数 `--data`、`--mode dev|oos`、`--output`：按顺序自动调用 `data_prep` → `models` → `backtest` → `evaluate` 四个模块，打印清晰的阶段进度与耗时。
  3. 在 `run.py` 末尾实现两项轻量但加分的**合规诊断与可复现保障功能**：
     - **极端收益合规体检器（Outlier & Provenance Check）**：响应 `Option 2.pdf` 第 3 页“核查异常巨大收益率及低于 -100% 收益率”的要求，自动扫描 `holdings.parquet` 和候选面板中单月涨幅前 10 名、跌幅前 10 名以及任何 `stock_return < -1.0` 的异常记录，输出 `extreme_returns_check.csv`（列出 `permno, ticker, company_name, date, prc, me, stock_return` 供报告解释它们是真实小盘股并购/暴涨还是数据问题，证明我们做了严谨核查且未违规删数据）。
     - **运行指纹清单生成器**：每次运行自动计算原始 Parquet 文件的 SHA256 哈希值（或文件大小+修改时间）、Python 及各库精确版本号、当前 `config.json` 快照和运行时间戳，输出 `run_manifest.json`；同时编写根目录 `README.md` 复现指南。
- **报告、PPT 与统筹分工**：
  - **报告（约 3 页 + 全篇统稿排版）**：撰写**封面与个人贡献声明（1 页）**、**摘要与研究动机（1.5 页）**、**第 5 节策略风险、局限性、AI 辅助声明与参考文献（1.5 页）**；负责将 A–D 写好的章节合并为严格符合“11 号字、双倍行距、总长 ≤ 15 页”的最终 `FinTech_报告.pdf`。
  - **PPT（3 页 + 全篇视觉统一 + 上台主讲人之一）**：制作封面与执行摘要页、研究问题与 2×2 实验设计页、风险局限与总结页；负责展示开场与结尾（约 5 分钟），组织全组彩排并按时发送两封提交邮件。
- **最终代码与项目产出**：`work/code/config.json`、`work/code/run.py`、`work/code/requirements.txt`、`work/code/README.md`、`work/results/extreme_returns_check.csv`、`work/results/run_manifest.json`，以及最终提交物三件套。
- **实现什么功能**：让助教和老师只需敲一行命令就能从头到尾丝滑复现全部表格和图片，确保格式与学术合规性滴水不漏。

---

## ③ 完整推进日程表（11.28 — 12.14）

### 第一阶段：代码开发与回测冻结阶段（11月28日 – 12月5日，共 8 天）

| 日期 | 当日核心任务 | 涉及成员 | 当晚验收标准（看到什么算过关） |
| :--- | :--- | :--- | :--- |
| **11.28（周五）** | **启动对齐与配置初始化**：全员通读本计划第 ⓪–② 节；E 建立共享文件夹并写好初始 `config.json` 和 `requirements.txt`；A 开始用 AI 编写 `data_prep.py`。 | 全员（E、A 主导） | 全员本地装好 Python 依赖（`numpy, pandas, pyarrow, scikit-learn, scipy, matplotlib`），统一文件路径。 |
| **11.29（周六）** | **数据面板落地**：A 跑通 `data_prep.py`，校验 `(permno, eom)` 唯一性、无风险利率还原误差 $<10^{-10}$、2020-12 特征对应 2021-01 收益，输出候选面板与 `data_audit.csv`。 | A → 全组 | `candidate_panel.parquet` 生成完毕；每月候选股票数均在 2,000 只以上，无未来标签泄露。 |
| **11.30（周日）** | **模型与回测并行开发**：B 用 AI 编写 `models.py`，先在 `dev` 模式（仅测 2019–2020）调通 Ridge 与 Huber-Ridge；C 用 AI 编写 `backtest.py`，先用教师脚本预测结果或模拟列测通 Top-150 与 100/200 缓冲区及漂移权重。 | B、C（并行） | B 确认 `L-BFGS-B` 求解 Huber 速度快且收敛；C 用 3 个月小型手算案例验证首月 $T_1=1.0$ 及缓冲区保留逻辑正确。 |
| **12.01（周一）** | **开发期选特征与评估脚本开发**：A、B 在 **2019–2020 开发期**对比“默认 10 因子”与“备选进阶 10 因子”的验证集 IC，投票拍板最终采用哪一套特征并**永久锁定 `config.json`**（严禁看 2021 后数据选特征！）；D 编写 `evaluate.py` 计算指标与画图代码。 | 全员拍板；B、D 开发 | `config.json` 正式冻结为 `v1.0`；D 在开发期数据上成功画出 4 张样图。 |
| **12.02（周二）** | **主控串联与首次 68 个月正式运行**：E 编写 `run.py` 串联 A→B→C→D 并加入极端收益核查；全组触发 `--mode oos` 跑完 2021-01 至 2026-08 全部 68 个月。 | E 主导，B、C 配合 | 跑通全流程无报错，首次拿到 68 个月的 `predictions.parquet`、`holdings.parquet` 和 `monthly.csv`。 |
| **12.03（周三）** | **数据缺口与极端值交叉审计**：C 和 A 检查四组持仓首次出现缺失收益的月份（确定连续净值评估起止期）；E 导出 `extreme_returns_check.csv`，全组核查涨幅最大/跌幅最大的持仓股是否合规。 | A、C、E | 明确连续可评估月份长度；确认不存在 `stock_return < -100%` 的脏数据错误，所有状态标记符合课程规范。 |
| **12.04（周四）** | **全量统计检验与图表精修**：D 运行完整版 `evaluate.py`（含 2000 次 Block Bootstrap），产出最终 `scorecard.csv` 与 4 张高清图；全组开会过一遍核心数字，梳理经济学故事线（哪些假设成立、哪些存在成本折损）。 | D 主导，全员研讨 | 图表字号清晰、配色美观、单位统一；表内每个数字与代码输出完全一致。 |
| **12.05（周五）** | **代码封版与异机干净复现**：E 完善代码注释与 `README.md`，打包给另一名组员（如 A 或 D）在新建虚拟环境中从零敲一行命令复跑，核对生成的 `scorecard.csv` 是否分毫不差。 | E + 复核员 | **开发阶段圆满收官**！所有代码、CSV 结果表、4 张高清 PNG 图彻底冻结，后续不再改代码。 |

### 第二阶段：期末报告与展示 PPT 合作制作阶段（12月6日 – 12月12日，共 7 天）

| 日期 | 当日核心任务 | 涉及成员 | 当晚验收标准 |
| :--- | :--- | :--- | :--- |
| **12.06（周六）** | **搭建文档骨架与写作规范统一**：E 创建共享 Word/LaTeX 报告模板（设好 **11 号字、双倍行距、页边距**）与 PPT 母版，锁定图表编号与术语译名。 | E 主导，全员确认 | 15 页篇幅配额精确分到人：封面分工(1p) + 摘要动机(2p) + 数据特征(2.5p) + 模型原理(2.5p) + 组合与实证结果(4.5p) + 风险结论引用(2.5p)。 |
| **12.07–12.08（周日–周一）** | **分头撰写报告初稿（与各自代码模块一一对应）**：A 写数据与特征机制；B 写滚动设计与 Huber 模型；C 写缓冲区规则与交易成本；D 写预测/投资绩效对比与 Bootstrap 归因；E 写摘要、动机、风险局限与 AI/代码引用声明。 | A、B、C、D、E 全员并行 | 12月8日晚 22:00 前，五人全部将各自负责的文字与表格填入共享文档初稿。 |
| **12.09（周二）** | **报告统稿、交叉审阅与严控 15 页红线**：E 合并润色全文逻辑衔接；A 核对 D 写的覆盖率数字，B 核对 C 写的模型对比结论；严格删减冗余废话，确保含图表参考文献总页数 **≤ 15 页**。 | E 统稿，A–D 互审 | 形成逻辑连贯、格式严守 `Option 2.pdf` 红线（11pt、双倍行距、≤15页、含学号与个人贡献声明）的报告 v1 版。 |
| **12.10（周三）** | **分头制作 PPT 页面**：按“少字多图、结论先行（标题直接写核心发现）”原则，每人完成自己负责的 3–4 页 PPT（共约 16–18 页，适配 20 分钟节奏）。 | A、B、C、D、E 全员并行 | 每页 PPT 只讲清一个核心观点，图表直接采用 `figures/` 下的冻结高清图。 |
| **12.11（周四）** | **PPT 视觉统一与逐字讲稿撰写**：E 统一全套 PPT 字体、配色与动画过渡；三位主讲人（E 开场总结 5 分钟、B 讲数据与模型 7 分钟、C 讲回测与成本 8 分钟）写出逐页口播讲稿。 | E、B、C（A、D 协助） | PPT 定稿为 v1 版；口播稿总字数控制在约 3,600–4,000 字（对应正常语速 20 分钟）。 |
| **12.12（周五）** | **报告 PDF 终审定稿与答辩 Q&A 题库准备**：全员逐字通读报告导出 `FinTech_报告.pdf`；A 和 D 牵头整理《高频答辩追问题库（10 问 10 答）》（如：为什么 $R^2$ 是负的还能赚钱？为什么选 150 只？2026 数据切换有什么影响？）。 | 全员 | **写作阶段收官**！报告 PDF、PPT、答辩题库三件套全部就绪。 |


---

## ④ 最终产出目录结构

请全组在本地统一建立如下 `FinTech/` 根目录结构（将数据文件 `chars_final_with_names.parquet` 放在 `FinTech/` 根目录下即可，不要放进 `code/` 里以免打包误传）：

```text
FinTech/
├── chars_final_with_names.parquet       # [本地自备，严禁打包进邮件附件！] 教师提供的原始数据
├── penalized_linear.py                  # [参考对照] 教师提供的预测基准示例脚本
├── portfolio_analysis.py                # [参考对照] 教师提供的组合核算示例脚本
├── 大作业完成计划.md                    # 本指导手册
├── deliverables/                        # 【最终邮件提交物存放处】
│   ├── FinTech_展示.pptx                # 课堂展示前发送至教师邮箱
│   ├── FinTech_报告.pdf                 # 期末考前一晚午夜前发送（11pt、双倍行距、≤15页）
│   └── FinTech_复现代码.zip             # 期末考前一晚午夜前与报告一同发送（仅由 work/code/ 打包）
└── work/
    ├── code/                            # 【五人合作编写的可复现代码包】
    │   ├── README.md                    # [成员 E] 主入口说明、环境版本、一键复现命令、模块说明
    │   ├── requirements.txt             # [成员 E] 固定版本号依赖列表 (numpy, pandas, pyarrow, scikit-learn, scipy, matplotlib)
    │   ├── config.json                  # [成员 E] 全局统一配置（特征列表、门槛、参数网格、费率、随机种子）
    │   ├── run.py                       # [成员 E] 统一命令行主入口 + 极端收益体检 + 运行指纹生成
    │   ├── data_prep.py                 # [成员 A] 数据读取、时点对齐、无风险利率还原、股票池筛选与覆盖审计
    │   ├── models.py                    # [成员 B] 年度扩展切分、防泄露预处理、Ridge 与 Huber-Ridge 训练打分
    │   ├── backtest.py                  # [成员 C] 四组策略选股（含100/200缓冲区）、漂移权重与多费率净值结算
    │   └── evaluate.py                  # [成员 D] 统计与投资指标计算、Block Bootstrap 检验、归因与4张学术画图
    └── results/                         # 【运行 python work/code/run.py --mode oos 自动生成的全部结果】
        ├── run_manifest.json            # [E 产出] 数据哈希指纹、库版本、配置快照与运行时间
        ├── extreme_returns_check.csv    # [E 产出] 极端正负收益率持仓与样本核查台账
        ├── data_audit.csv               # [A 产出] 140个特征月/68个评估月的候选数、标签缺失率与RF序列审计
        ├── candidate_panel.parquet      # [A 产出] 清洗对齐后的可投资股票月度面板（中间文件）
        ├── model_fits.csv               # [B 产出] 逐年最优 lambda、Huber 阈值 delta、收敛状态、验证IC与回归系数
        ├── predictions.parquet          # [B 产出] 样本外股票月度预测表（含 pred_ridge 与 pred_huber）
        ├── holdings.parquet             # [C 产出] A/B/C/D 四组策略每月 150 只持仓明细与收益可用状态
        ├── monthly.csv                  # [C 产出] 四组策略 × 四档费率（0/10/25/50 bps）逐月收益、换手、费用与净值
        ├── scorecard.csv                # [D 产出] 论文核心汇总表（统计预测指标 + 投资组合全套必报指标）
        ├── attribution_and_bootstrap.csv# [D 产出] 配对差异 95% 置信区间、前3大贡献月/前5大贡献股、分段统计
        └── figures/                     # [D 产出] 嵌入报告与 PPT 的四张 300 DPI 高清图
            ├── forecast_ic.png          # 逐月累计 Rank IC 与模型排序能力对比
            ├── performance.png          # 共同连续可评估区间内四组净值曲线与水下回撤图
            ├── cost_sensitivity.png     # 四档费率下的年化净收益与夏普比率敏感性图
            └── coverage.png             # 候选股票数、有效标签率与持仓覆盖状态图
```

**全组标准一键运行命令（在 `FinTech/` 根目录下执行）**：
```bash
# 1. 安装依赖
python -m pip install -r work/code/requirements.txt

# 2. 开发模式运行（仅评估 2019-01 至 2020-12 持有月，用于前期调试代码和挑选特征包）
python work/code/run.py --data chars_final_with_names.parquet --mode dev --output work/dev_results

# 3. 正式样本外模式运行（评估 2021-01 至 2026-08 共 68 个持有月，生成论文全部最终图表）
python work/code/run.py --data chars_final_with_names.parquet --mode oos --output work/results
```

---

## ⑤ 每位成员专属的【AI 编程提示词】（复制即用）

> **使用方法**：每位同学打开 ChatGPT / Claude / Cursor 等 AI 编程助手时，**先把下面属于自己的那段提示词完整复制发送给 AI**，然后上传 `penalized_linear.py` 、`portfolio_analysis.py`（parquet文件选填） 一并作为附件上传给 AI 参考，AI 就能一次性生成接口完全对齐、可直接拼接运行的高质量 Python 模块代码！

---

### 给【成员 E】先跑的 AI 提示词（生成 `config.json`、`requirements.txt`、`run.py` 与 `README.md`）

```markdown
你是一位资深量化系统架构师。我们五人小组正在完成美股月度量化投资策略大作业（ECON1501 Option 2）。我负责编写全局配置文件 `work/code/config.json`、依赖文件 `work/code/requirements.txt`、统一主控脚本 `work/code/run.py` 以及说明文档 `work/code/README.md`。

请严格按照以下接口规范，为我写出这 4 个文件的完整代码：

1. `work/code/requirements.txt`：
包含 `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`。

2. `work/code/config.json`：
设计清晰的 JSON 结构，包含以下键值：
- `"active_feature_set"`: 默认设为 `"classic_10"`
- `"feature_sets"`: 包含三套候选特征列表（均来自课程147白名单）：
  - `"classic_10"`: `["be_me", "ocf_me", "gp_at", "at_gr1", "capx_gr1", "ret_12_1", "ret_1_0", "beta_60m", "ivol_capm_252d", "ami_126d"]`
  - `"quality_surprise_10"`: `["qmj_prof", "qmj_safety", "f_score", "cop_at", "fcf_me", "niq_su", "rd_me", "noa_at", "resff3_12_1", "turnover_126d"]`
  - `"mispricing_lowvol_10"`: `["mispricing_perf", "mispricing_mgmt", "eqnpo_me", "intrinsic_value", "betabab_1260d", "ivol_ff3_21d", "rmax5_21d", "prc_highprc_252d", "ret_6_1", "zero_trades_126d"]`
- `"universe_filter"`: `{"min_prc": 5.0, "min_me": 100.0}`
- `"periods"`:
  - `"dev"`: `{"start": "2019-01", "end": "2020-12", "val_years": 1}`
  - `"oos"`: `{"start": "2021-01", "end": "2026-08", "val_years": 2}`
- `"model"`: `{"alphas": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0], "huber_c": 1.345, "min_delta": 0.0001}`
- `"portfolio"`: `{"n_stocks": 150, "buffer_core": 100, "buffer_keep": 200, "cost_bps_list": [0.0, 10.0, 25.0, 50.0], "primary_cost_bps": 10.0}`
- `"evaluation"`: `{"bootstrap_block_size": 6, "bootstrap_reps": 2000, "random_seed": 2026}`

3. `work/code/run.py`：
- 支持命令行参数：`--data`（默认 `chars_final_with_names.parquet`）、`--config`（默认同目录 `config.json`）、`--mode`（`choices=["dev", "oos"]`, 默认 `"oos"`）、`--output`（默认 `work/results`）。
- 按顺序导入并调用同目录下的四个模块函数（请把函数调用签名写清楚并做好日志打印和计时）：
  1) `data_prep.run_data_prep(data_path, config, output_dir)` -> 生成 `candidate_panel.parquet` 和 `data_audit.csv`
  2) `models.run_models(output_dir / "candidate_panel.parquet", config, mode, output_dir)` -> 生成 `predictions.parquet` 和 `model_fits.csv`
  3) `backtest.run_backtest(output_dir / "predictions.parquet", config, output_dir)` -> 生成 `holdings.parquet` 和 `monthly.csv`
  4) `evaluate.run_evaluation(output_dir, config, mode)` -> 生成 `scorecard.csv`, `attribution_and_bootstrap.csv` 和 `figures/*.png`
- 实现两个内置辅助函数并在流水线最后自动执行：
  - `check_extreme_returns(output_dir)`：读取 `holdings.parquet` 和 `candidate_panel.parquet`，筛出：(a) 任何 `stock_return < -1.0` 的异常记录；(b) 被选入持仓中 `stock_return` 最高的前 10 条和最低的前 10 条记录。输出到 `output_dir / "extreme_returns_check.csv"`（保留 `permno, ticker, company_name, date, eom, prc, me, stock_exret, stock_return, flag_reason`），绝不删除任何原始数据，仅作合规审计报告。
  - `write_run_manifest(data_path, config, mode, output_dir)`：计算 `data_path` 文件大小与 SHA256 哈希，记录 Python、numpy、pandas、pyarrow、sklearn、scipy、matplotlib 的精确版本号、运行起止时间以及完整的 `config` 字典，写入 `output_dir / "run_manifest.json"`。

4. `work/code/README.md`：
用清晰专业的中文撰写项目复现说明，包含环境安装、开发模式与正式样本外模式的一键运行命令、各脚本职责及关于不附带受限原始数据的合规说明。代码需结构严谨、注释清晰。
```

---

### 给【成员 A】的 AI 提示词（生成 `work/code/data_prep.py`）

```markdown
你是一位资深金融数据工程师。我正在完成美股月度收益预测大作业的数据准备模块，请帮我编写完整的 `work/code/data_prep.py`。我已经提供了教师基准脚本 `penalized_linear.py` 的逻辑供对齐参考。

请实现核心入口函数 `run_data_prep(data_path, config, output_dir)`（同时保留 `if __name__ == "__main__":` 以便我单独命令行测试），严格满足以下所有业务与防未来函数要求：

1. **特征白名单校验**：
内置教师 `penalized_linear.py` 中的精确 147 个特征白名单字符串集合 `WHITELIST_147`。从 `config["feature_sets"][config["active_feature_set"]]` 获取当前选用的特征列表 `features`（同时确保额外读取 `prc` 和 `beta_60m` 以便筛选和后续风险覆盖统计，注意去除重复列名）。如果所选特征不在 `WHITELIST_147` 中则抛出 `ValueError`。

2. **读取与基础校验**：
读取 `data_path`（Parquet 文件），必读元数据列包括：`["permno", "date", "eom", "ret", "ret_exc", "ret_exc_lead1m", "me", "prc", "ticker", "company_name", "ticker_name_reference_date"]` 加上所需特征列。
- 将原始 `"date"` 重命名为 `"feature_date"` 并转为 `datetime`，`"eom"` 转为 `datetime`。
- 严格校验：`(permno, eom)` 无缺失且无重复；`eom` 必须是日历月末；`feature_date <= eom`。

3. **时间对齐与隐含无风险利率（RF）还原（关键！）**：
- 计算全样本每行的 `implied_rf = ret - ret_exc`，按 `eom` 所在月份（`Period("M")`）聚合计算 min, max, median，校验同月横截面极差 `(max - min) <= 1e-10`。
- 构造持有月 `target_period = eom.dt.to_period("M") + 1`，令主键日期列 `date = target_period.dt.to_timestamp()`（即持有月第一天，例如 `2020-12-31` 的特征对应 `date = 2021-01-01`）。
- 将月度 RF 中位数按 `target_period` 映射回 `panel["risk_free"]`（即 2021-01 持有月使用的是原始表 2021-01 `eom` 算出的无风险利率）。对于最后一个特征月 `2026-08`（对应 `2026-09` 持有月，表中无9月数据），其 `risk_free` 为 NaN 是正常的，可在后续仅保留 `date <= 2026-08-01` 的有效评估与训练面板。
- 直接令 `stock_exret = ret_exc_lead1m`（**严禁再做 shift 平移！严禁对收益率做截尾！**），令 `stock_return = stock_exret + risk_free`。删除已用完的当前月 `ret`, `ret_exc`。

4. **可投资股票池资格过滤（Universe Filter）**：
- 将数值特征中的 `inf/-inf` 替换为 `NaN`。
- 根据 `config["universe_filter"]`（默认 `prc >= 5.0` 且 `me >= 100.0`，且 `prc` 和 `me` 均为有限非空数值）标记布尔列 `eligible`。
- **铁律**：严禁根据 `stock_exret` 是否缺失来剔除候选股票！即使某只股票 `stock_exret` 是 `NaN`（缺失未来收益），只要建仓月底满足 `prc >= 5` 和 `me >= 100`，就必须保留在候选面板中参与打分和选股；哪怕 `ticker` 或 `company_name` 缺失也绝不能剔除。

5. **输出两份文件到 `output_dir`**：
- `candidate_panel.parquet`：保留所有 `eligible == True` 且 `date <= "2026-08-01"`（即持有月为 `2015-02` 至 `2026-08`）的行，按 `["date", "permno"]` 升序排列。包含主键 `permno, date`、溯源列 `feature_date, eom, ticker, company_name, prc, me`、收益列 `stock_exret, risk_free, stock_return`、展示风险列 `beta_60m` 以及选定的 `features` 列。
- `data_audit.csv`：按每个持有月 `date`（2015-02 至 2026-08 共 139 个月）输出一行审计统计：`date`、`feature_eom`、`max_source_feature_date`、`raw_stock_count`（过滤前总数）、`eligible_candidate_count`（过滤后候选数）、`observed_label_count`（候选池中 `stock_exret` 非空数）、`missing_label_count`（候选池中 `stock_exret` 缺失数）、`missing_label_rate`、`risk_free`、`data_regime_note`（2026年之前标 `"CRSP_predominant"`，2026-01至2026-07标 `"Compustat_2026"`，2026-08标 `"Compustat_2026_source_thru_Aug28"`），以及所选各特征在该月候选池中的缺失率。

请在生成后打印清晰的摘要信息（总行数、2021-01至2026-08样本外候选总数、每月最小/最大候选股数），代码需健壮、易读、注释详尽。
```

---

### 给【成员 B】的 AI 提示词（生成 `work/code/models.py`）

```markdown
你是一位资深量化机器学习研究员。我正在完成美股月度超额收益预测大作业的模型模块，请帮我编写完整的 `work/code/models.py`。

上游 `data_prep.py` 已经生成了 `candidate_panel.parquet`（包含主键 `permno, date`（持有月月初）、展示与价格市值列、`stock_exret, risk_free, stock_return` 以及 `config` 中选定的 10 个特征列）。

请实现核心入口函数 `run_models(panel_path, config, mode, output_dir)`（同时保留命令行独立运行入口），严格满足以下时间切分、防泄露预处理与双模型数学规范：

1. **年度滚动时间切分（Chronological Expanding Window）**：
- 读取 `config["periods"][mode]` 获取评估区间 `start` 和 `end`（`oos` 模式为 `2021-01` 至 `2026-08`，`val_years = 2`；`dev` 模式为 `2019-01` 至 `2020-12`，`val_years = 1`）。
- 按预测年份 `year` 从 `start.year` 循环到 `end.year`：
  - `test_start = Timestamp(year, 1, 1)`, `test_stop = Timestamp(year + 1, 1, 1)`
  - `validation_start = Timestamp(year - val_years, 1, 1)`
  - `train`：`date < validation_start`
  - `validation`：`validation_start <= date < test_start`
  - `history`（用于定参后重拟合）：`date < test_start`
  - `test`：`max(start, test_start) <= date < min(end_next_month, test_stop)`
  - 年内模型固定，不作月度重拟合。

2. **严格的防泄露特征预处理（完全对齐教师 `penalized_linear.py`）**：
- 编写 `fit_preprocessor(frame, features)` 和 `transform(frame, features, pre)`：
  - **关键要求**：在拟合阶段（`train` 或 `history`），必须使用该时间段内的**全部候选样本行**（无论其 `stock_exret` 是否缺失）计算每个特征的 1% 和 99% 分位数截尾阈值、截尾后的中位数（全空列填 0.0），以及 `StandardScaler` 的均值和标准差。
  - 将冻结的参数应用到对应的验证集或测试集上。**严禁对目标变量 `stock_exret` 做任何截尾或缩放！**
  - 只有在进入模型监督训练（`fit`）和验证集算分时，才筛选 `np.isfinite(stock_exret)` 的已观测标签行；对 `test` 集的**每一行候选股票**都必须输出有限的预测分数。

3. **实现两套线性预测模型（均带自由估计的截距项 `intercept`，截距不加惩罚）**：
设拟合样本量为 $n$，特征矩阵为 $X \in \mathbb{R}^{n \times p}$，目标超额收益为 $y \in \mathbb{R}^n$，正则化超参数网格来自 `config["model"]["alphas"]`（即 `[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]`）：
- **模型 1：基准 Ridge（岭回归）**
  最小化目标：$\frac{1}{2n}\sum_{i=1}^n (y_i - b - x_i^\top \beta)^2 + \frac{\lambda}{2}\|\beta\|_2^2$。注意：`sklearn.linear_model.Ridge` 最小化的是 $\frac{1}{2}\text{RSS} + \frac{\alpha}{2}\text{penalty}$ 或 $\text{RSS} + \alpha \|\beta\|_2^2$（具体 `sklearn` 公式为 $\|y - Xw\|_2^2 + \alpha \|w\|_2^2$），因此对齐目标函数时传入 `Ridge(alpha = lam * n)`（与教师脚本 `make_model("ridge", alpha, n_fit)` 保持一致）。
- **模型 2：改进 Huber-Ridge（抗极端值稳健回归）**
  - 动态计算阈值 $\delta$：在当前拟合样本的真实标签 $y_{\text{fit}}$ 上计算中位数绝对偏差 $\text{MAD} = \text{median}(|y_{\text{fit}} - \text{median}(y_{\text{fit}})|)$，令 $\delta = \max(\text{min\_delta}, 1.345 \times 1.4826 \times \text{MAD})$。
  - 损失函数定义：记残差 $r_i = y_i - (b + x_i^\top \beta)$，单样本 Huber 损失为：当 $|r_i| \le \delta$ 时为 $0.5 r_i^2$；当 $|r_i| > \delta$ 时为 $\delta(|r_i| - 0.5\delta)$。总目标函数为：
    $$J(\beta, b) = \frac{1}{n}\sum_{i=1}^n \ell_\delta(r_i) + \frac{\lambda}{2}\|\beta\|_2^2$$
    （注：为了与 Ridge 的 $\lambda$ 量纲完全可比，Ridge 若采用 $\frac{1}{2n}\sum r_i^2 + \frac{\lambda}{2}\|\beta\|_2^2$，则 `sklearn` 的 `Ridge` 应传入 `alpha = lam * n`；请确保两模型在 $|r_i| \le \delta$ 时的二次项与惩罚项比例完全一致！）。
  - 使用 `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` 编写向量化目标函数与**精确解析梯度**进行求解（以 Ridge 解或全零作为初始值，确保极速收敛），记录 `opt_result.success` 以及拟合样本中 $|r_i| > \delta$ 的极端残差占比 `outlier_frac`。

4. **基于月均 Rank IC 的超参数选择与重拟合**：
- 在 `validation` 集（仅限已知标签行）上，对每个候选 $\lambda$，按月（`groupby("date")`）计算预测值与真实 `stock_exret` 的横截面 Spearman 秩相关系数（使用 `scipy.stats.spearmanr`），对验证期所有月份取算术平均得到 `mean_val_ic`。
- 选出使 `mean_val_ic` 最大的 $\lambda$（若出现并列或极接近，优先选较大的 $\lambda$ 以增强正则化）。
- 使用选出的最优 $\lambda$，在完整的 `history` 集上重新拟合预处理器、重新计算 Huber 的 $\delta_{\text{refit}}$ 并重拟合两个模型，对当年 `test` 集生成预测列 `pred_ridge` 和 `pred_huber`，同时附上历史均值基准 `historical_mean = y_history.mean()`。

5. **输出两份文件到 `output_dir`**：
- `predictions.parquet`：包含 `permno, date, feature_date, eom, ticker, company_name, prc, me, beta_60m, stock_exret, risk_free, stock_return, fit_information_cutoff, historical_mean, pred_ridge, pred_huber`，按 `["date", "permno"]` 排序，校验无任何缺失预测分且 `fit_information_cutoff < date`。
- `model_fits.csv`：每年每模型一行，记录 `forecast_year, model_name, train_count, val_count, refit_count, test_count, best_lambda, best_val_mean_ic, best_val_mse, huber_delta, outlier_frac, converged, intercept` 以及 10 个特征对应的标准化回归系数列（`coef_<feature>`）。

请包含清晰的进度打印与单元测试级别的数值合法性检查。
```

---

### 给【成员 C】的 AI 提示词（生成 `work/code/backtest.py`）

```markdown
你是一位资深量化投资组合经理与交易系统工程师。我正在完成美股月度选股策略的回测模块，请帮我编写完整的 `work/code/backtest.py`。我已附上教师的 `portfolio_analysis.py` 作为收益与漂移权重核算的严格标准。

上游 `models.py` 已经生成了 `predictions.parquet`（包含主键 `permno, date`、预测分 `pred_ridge, pred_huber`、实际超额收益 `stock_exret`、当月无风险利率 `risk_free`、个股总收益 `stock_return` 以及 `prc, me, beta_60m, ticker, company_name`）。

请实现核心入口函数 `run_backtest(predictions_path, config, output_dir)`（同时保留命令行独立运行入口），严格实现以下四组对照策略与多费率成本核算：

1. **定义 2×2 四组纯多头等权策略（每组固定持有 `n_stocks = 150` 只股票，单股目标权重 `1.0 / 150`）**：
- `A_Ridge_Top150`：使用 `pred_ridge`，采用 **Top-150 直选规则**。
- `B_Huber_Top150`：使用 `pred_huber`，采用 **Top-150 直选规则**。
- `C_Ridge_Buffer`：使用 `pred_ridge`，采用 **100/200 缓冲区规则**。
- `D_Huber_Buffer`：使用 `pred_huber`，采用 **100/200 缓冲区规则**。

2. **精确的选股与打破平局规则（严禁偷看未来收益 `stock_exret` 是否缺失！）**：
每月对当月全体候选股严格按 `[score_col, "permno"]` 以 `ascending=[False, True], kind="mergesort"` 排序，赋予当月排名 `rank`（1, 2, ..., M）：
- **Top-150 直选规则**：直接选取 `rank <= 150` 的股票，标记 `selection_source = "top_150"`。
- **100/200 缓冲区规则**（从 `config["portfolio"]` 读取 `n_stocks=150, buffer_core=100, buffer_keep=200`）：
  - 若是回测第 1 个月（无上月目标持仓 `prev_target_permnos`）：直接选取 `rank <= 150`，标记 `selection_source = "initial_top_150"`。
  - 从第 2 个月起：
    1) **核心必选**：`rank <= 100` 的股票无条件入选，标记 `selection_source = "core_top100"`；
    2) **缓冲保留**：在 `100 < rank <= 200` 的股票中，筛选出 `permno` 属于**上个月已生成的目标持仓集合**（注意：即使上月出现收益缺失，上月目标持仓名单依然是月初已知的确定集合！）的老股票，按当月 `rank` 从小到大依次入选（最多选 `150 - 100 = 50` 只），标记 `selection_source = "buffer_retained"`；
    3) **顺延补齐**：如果此时已入选总数仍小于 150 只，从 `rank > 100` 且尚未入选的剩余股票中，按当月 `rank` 从小到大依次补齐至恰好 150 只，标记 `selection_source = "rank_fill"`。
  - 每次选完校验：持仓恰好 150 只无重复，总敞口 `gross_exposure = 1.0`，净敞口 `net_exposure = 1.0`，主动现金权重 `cash_weight = 0.0`。

3. **严格对齐教师 `portfolio_analysis.py` 的会计结算、缺失阻断与漂移权重逻辑**：
对每组策略，分别遍历 `config["portfolio"]["cost_bps_list"]`（即 `[0.0, 10.0, 25.0, 50.0]` bps）：
- 初始状态：空仓起步（`previous_weights = pd.Series(dtype=float)`, `previous_cash = 1.0`），初始净值 `wealth = 1.0`, `peak = 1.0`, `cash_wealth = 1.0`, `path_known = True`。
- 逐月循环：
  - 更新现金基准净值：`cash_wealth *= (1.0 + rf)`。
  - 检查当月选中的 150 只股票是否全部具备有限非空的 `stock_exret` 和 `stock_return`。统计 `missing_holdings` 和 `missing_gross_weight`。
  - **额外补充静态诊断列 `standalone_gross_return`**：只要**当月**这 150 只股票收益全部非空（哪怕之前月份断过），都计算 `rf + sum(weights * stock_exret)` 存入该列（若有缺失则为 `NaN`），用于论文补充说明单月静态选股能力；但这**绝不影响**连续净值路径的严格截断规则！
  - **严格连续净值路径（对齐教师脚本）**：
    - 若 `missing_holdings > 0`：`path_known = False`，`status = "missing_selected_outcome"`，当月 `traded, cost, gross_return, net_return, wealth, drawdown` 均记为 `NaN`。
    - 若 `missing_holdings == 0` 但 `not path_known`：`status = "earlier_gap_prevents_NAV_and_drift_accounting"`，上述净值与交易指标同样记为 `NaN`（因为缺少上月漂移权重）。
    - 若 `missing_holdings == 0` 且 `path_known`：
      - 校验无个股总收益低于 `-1.0 - 1e-10`。
      - 双边股票成交额比例：`identifiers = target_weights.index.union(previous_weights.index)`，`traded = sum(abs(target_weights - previous_weights))`（首月建仓自然得到 `traded = 1.0`）。同时计算单边含现金换手率 `turnover_half_l1 = 0.5 * (traded + abs(cash_weight - previous_cash))`。
      - 成本 `cost = (cost_bps / 10000.0) * traded`。
      - 毛总收益 `gross_return = rf + sum(target_weights * stock_exret)`，扣费净总收益 `net_return = gross_return - cost`，净超额收益 `net_excess_return = net_return - rf`。
      - 更新净值 `wealth *= (1.0 + net_return)`，`peak = max(peak, wealth)`，`drawdown = wealth / peak - 1.0`，`status = "evaluated"`。
      - **更新下月调仓前漂移权重**：
        `previous_weights = target_weights * (1.0 + asset_return) / (1.0 + net_return)`
        `previous_cash = (cash_weight * (1.0 + rf) - cost) / (1.0 + net_return)`
        校验 `previous_weights.sum() + previous_cash` 与 `1.0` 误差小于 `1e-10`。

4. **输出两份文件到 `output_dir`**：
- `holdings.parquet`：保存四组策略（无需按费率重复，因为选股与费率无关）每月 150 只持仓记录，包含 `strategy, date, permno, ticker, company_name, rank, score, weight, selection_source, outcome_available, stock_exret, stock_return, prc, me, beta_60m`。
- `monthly.csv`：保存 `4 组策略 × 4 档费率 × 所有月份` 的逐月核算表，包含上述全部收益、成本、换手、净值、回撤、状态列，以及当月缓冲保留股数 `buffer_retained_count`、持仓市值中位数 `median_me`、持仓股价中位数 `median_prc` 和持仓 `beta_60m` 非空覆盖率 `beta_coverage_rate` 与加权均值 `portfolio_beta`。

请在运行结束时清晰打印每组策略在主费率（10 bps）下的有效连续评估区间起止月份、连续月数、首个阻断月（如有）及核心净值表现。
```

---

### 给【成员 D】的 AI 提示词（生成 `work/code/evaluate.py`）

```markdown
你是一位顶尖金融计量经济学家与学术数据可视化专家。我正在完成美股量化策略大作业的评估与画图模块，请帮我编写完整的 `work/code/evaluate.py`。

上游模块已经在 `output_dir` 下生成了：`data_audit.csv`、`predictions.parquet`、`model_fits.csv`、`holdings.parquet` 和 `monthly.csv`。

请实现核心入口函数 `run_evaluation(output_dir, config, mode)`（同时保留命令行独立运行入口），严格按照课程 `Option 2.pdf` 要求分开报告统计预测表现与投资组合表现，生成汇总 CSV 表格与 4 张 300 DPI 高清论文配图：

1. **统计预测表现评估（Statistical Prediction Metrics）**：
在 `predictions.parquet` 中筛选 `stock_exret` 非空的全部共同有效样本行，分别对 `historical_mean`、`pred_ridge`、`pred_huber` 计算：
- 评估起止日期、总候选行数、已观测有效标签数 $N_{\text{obs}}$。
- 均方误差 $\text{MSE} = \frac{1}{N_{\text{obs}}}\sum (y - \hat{y})^2$。
- **以零超额收益预测为基准的样本外 $R^2_{\text{OOS}}$**：$R^2_{\text{OOS}} = 1 - \frac{\sum (y_{i,u} - \hat{y}_{i,u})^2}{\sum y_{i,u}^2}$（注意分母不减均值，严格遵循作业公式）。
- 逐月横截面 Spearman Rank IC（`pred_ridge` 和 `pred_huber`）：统计 68 个月的月均 Rank IC、Rank IC 中位数、Rank IC 标准差、年化 ICIR（`mean / std * sqrt(12)`），以及 `IC > 0` 的月份比例。

2. **投资组合绩效评估（Portfolio Performance Metrics）**：
读取 `monthly.csv`。
- 找出 A、B、C、D 四组策略在所有费率下**共同连续可评估的初始前缀区间（Common Contiguous Evaluable Prefix）**（即从首月开始直到四组中最早出现非 `"evaluated"` 状态之前的所有连续月份；若全部 68 个月均有效，即为全区间）。同时记录每组策略各自独立的连续有效前缀长度。
- 在共同连续区间上，对 `4 组策略 × 4 档费率 (0, 10, 25, 50 bps)` 以及同期的 `Cash_Benchmark`（由 `risk_free` 复利），严格计算课程必报指标：
  - 评估起止月份与月数 $M$；
  - 月均总收益率（`mean_monthly_return`）、年化算术总收益率（`12 * mean`）、年化总收益波动率（`sqrt(12) * std(ddof=1)`）；
  - **年化夏普比率（Sharpe Ratio）**：基于月度净超额收益 `net_excess_return` 计算，即 `sqrt(12) * mean(net_excess) / std(net_excess, ddof=1)`；
  - **累计总收益率（Cumulative Total Return）** 与 **几何年化收益率（CAGR）**：严格使用总收益率 `net_return` 复利（`prod(1 + r) - 1` 与 `wealth_end ** (12 / M) - 1`）；
  - **最大回撤（Maximum Drawdown）**：从初始财富 `1.0` 起算（`wealth_series = [1.0] + list(cumprod(1 + r))`），同时记录最大回撤对应的峰值日期（Peak Date）与谷底日期（Trough Date）；
  - 最差单月总收益率（Worst Monthly Return）及其发生月份；
  - 月均双边股票成交额比例（`mean_traded_notional`）、月均交易成本（`mean_cost`）、月均缓冲保留股数、平均持仓 `beta_60m` 及覆盖率；
  - 此外，补充一列在所有 `standalone_gross_return` 四组共同非空月份上的静态月均毛收益，作为跨缺口（如有）的稳健性参考。
- 将上述统计预测指标与投资组合指标整合成结构清晰、可直接放进论文制表的 `output_dir / "scorecard.csv"`。

3. **移动区块自助法检验（Moving Block Bootstrap）与归因分析**：
从 `config["evaluation"]` 读取 `block_size = 6`, `reps = 2000`, `seed = 2026`（使用 `np.random.default_rng(2026)`）：
- 编写长度为 6 个月的移动区块重采样函数，计算配对差值的均值及 95% 百分位置信区间 `[ci_2.5%, ci_97.5%]`：
  1) 68 个月的月度 Rank IC 差：`Huber_IC - Ridge_IC`；
  2) 共同连续区间（若长度 $\ge 12$ 个月）主费率（10 bps）下的月度净总收益差：`B - A`（模型效应）、`C - A`（Ridge下缓冲效应）、`D - B`（Huber下缓冲效应）、`D - A`（综合改进效应），以及对应的毛收益差与交易成本节省额。
- **集中度与分段归因**：基于 `holdings.parquet` 和 `monthly.csv`，统计主策略 `D_Huber_Buffer`（10 bps）超额收益贡献最高的前 3 个月份、累计贡献最高的前 5 只证券（含 `permno, ticker, company_name`），以及 `2021-2025`（CRSP期）与 `2026`（Compustat期）的分段月均毛收益/IC描述统计。统一输出到 `output_dir / "attribution_and_bootstrap.csv"`。

4. **绘制 4 张出版级高清学术图表（保存至 `output_dir / "figures/"`，`dpi=300`，使用清晰英文标签防止部分系统缺少中文字体乱码，配色专业雅致、去顶右边框）**：
- `forecast_ic.png`：上下双子图。上图为 Ridge 与 Huber-Ridge 的逐月累计 Rank IC 曲线；下图为逐月 `Huber - Ridge` Rank IC 差异柱状图（正值蓝色、负值橙红色，标出均值虚线）。
- `performance.png`：上下双子图（针对共同连续可评估区间，10 bps 主费率，标题明确标注起止年月与月数 $M$）。上图为 A、B、C、D 四组策略与 Cash Benchmark 从 `1.0` 起步的累计财富净值曲线；下图为对应的水下回撤曲线（Underwater Drawdown）。
- `cost_sensitivity.png`：左右双子图。左图为四组策略在 `0, 10, 25, 50 bps` 四档费率下的几何年化净收益率（CAGR）折线/分组柱状对比图（直观展示 C/D 缓冲区在高费率下斜率更平缓、抗成本侵蚀）；右图为四组策略的月均双边成交额比例对比柱状图。
- `coverage.png`：上下双子图。上图为评估期 68 个月的每月可投资候选股票总数与有效前瞻标签数量折线图，并用垂直虚线明确标出 `2026-01`（CRSP 切换至 Compustat）及标注 `2026-08` 源数据截至 8月28日；下图为四组策略每月的缺失持仓股票只数散点/柱状标记图。

请确保所有图表排版不重叠（使用 `tight_layout()`），数值与 `scorecard.csv` 100% 吻合。
```