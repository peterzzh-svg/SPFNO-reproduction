# 16项方法的数据设置复用

日期：2026-10-26。已审查四数据集各4个方法的输入、预处理、增强和数据选取，保存16份配置及源文件哈希/行号。**输入算子已验证，尚未训练模型；不代表16个训练器或预训练权重已端到端跑通。**

## 1. 固定什么、复用什么

固定清理数据、11/22/33种子、混合/严谨索引、类别语义和同数据集内的传感器预算。复用作者的特征提取、模型内部归一化和必要自监督增强。不同方法可以保留不同的输入变换，不能把它们强行改成同一个缩放器再称原方法；所有数据依赖的缩放、特征筛选、类别权重只在训练集拟合。

这是在我们数据协议上的方法适配，不是原论文划分、指标和全部训练预算的原样复现。主配置不额外添加缺少来源依据的噪声、扭曲、翻转、Mixup或合成故障样本。

## 2. 逐方法设置

| 数据集/方法 | 采用的输入处理 | 增强/采样与设置 |
|---|---|---|
| ESPset RF | 7个重算专家特征，作者代码RSS版本；训练特征StandardScaler | 无显式增强；RF1000，既定验证选max_features=2/3/4/5 |
| ESPset 度量集成 | 6100点阶次谱、8维嵌入；train-q99 log1p是我们明确的适配 | 每批125、各类25个真实样本；PA/LS/Contrastive各5网络；论文RF1000/LeakyReLU(.05)/最多300E，与代码默认不同 |
| ESPset InceptionTime | 逐频谱z-score | 无显式增强；原方法5网络、深度6、32filters、卷积核40/20/10，batch64、最多1500E |
| ESPset HYDRA+MR | train-q99 log1p适配输入；原值和一阶差分；HYDRA SparseScaler、MR特征StandardScaler后拼接 | 随机卷积是特征变换；64组×8核，MR约5万特征，固定验证选择Ridge alpha |
| ZeMA PEECOM+RF | 原生采样率周期统计及物理关系；14物理通道122维；训练StandardScaler→按目标SelectKBest50 | 主配置无SMOTE；RF200、balanced，200取实际LOBO脚本，发布config中的300另记版本差异 |
| ZeMA CatBoost | 同一122维特征，不额外标准化 | 训练集balanced类别权重；300iterations、lr.05、depth6、l2=3 |
| ZeMA GCAEC | 作者时间网格前向保持到100Hz，删首点，6点均值得1000点；外部不缩放，保留内部InstanceNormalization | 此ZeMA入口无显式增强；batch8、最多1000E；重构/分类损失1:1 |
| ZeMA König–Helmi CNN | 同1000点视图，除以训练集各通道最大值 | 可得代码来自GCAEC作者复现；无显式增强；batch90、50E、SGD lr.001/momentum.9 |
| Cranfield InceptionTime | 电流单通道、每周期400点，RAVEN比较路径的MA15 | 无显式增强；数据集专用tsai单骨干300E、batch64，不混成UCR的5网络/1500E |
| Cranfield LSTM-FCN | 同电流400点/MA15 | 无显式增强；复用该数据集的tsai比较入口 |
| Cranfield RAVEN | 同电流/MA15，再逐周期minmax到[-1,1]；CWT系数积分 | 随机尺度是特征变换；300个uniform(.1,500)尺度、morl、LDA |
| Cranfield HYDRA+MR | 同电流/MA15，另按训练集通道z-score；特征阶段同上 | 通用方法迁移对照，保持相同传感器预算 |
| SKAB MOMENT-LP | 冻结MOMENT-1-large编码器，加新线性重构头；公共64观测点左补到512并带mask | 不额外增强；64点形成8个完整patch，448个补零位置不评分；不是直接使用零样本重构头 |
| SKAB TS2Vec-LP | 8通道训练集标准化，正常数据自监督，冻结后线性重构头 | 重叠随机裁剪+时间点二项遮挡，保留概率.5；推理关闭增强；表示默认320维 |
| SKAB T-Rep-LP | 同上，显式time_embedding=t2v_sin，表示128维、时间嵌入64维 | 重叠裁剪+时间点遮挡；原time_vec是观测编号，不自动使用真实Δt |
| SKAB Conv-AE | 8通道训练集标准化、公共64点窗口 | 无显式增强；原60点适配64，必须显式改输出为8通道并解除seed0硬编码后运行 |

“无显式增强”只针对核对的入口，不声称整个仓库及全部实验从未使用增强。Dropout、归一化、一阶差分、随机卷积、小波和辅助重构目标分别记录，不混称数据增强。

## 3. 数据选取与任务不变

ESPset保留5963条/五类，严谨测试仍为设备1/9，近重复候选组仍隔离。它是已对齐的阶次谱，不将平移、反转或时间扭曲假定为保标签增强。InceptionTime的逐谱z-score会移除整体幅值，作为作者式输入明确命名；统一log1p输入对照若以后运行，必须另标，不能测试后选最好者。

ZeMA保留2205周期，不默认删756个尚未稳态周期。四部件分别训练分类器，类数3/4/3/4；stable flag仅元数据。主比较四方法同用14物理通道；all17是独立命名的作者预算参考。严谨版仍按联合工况组合隔离，不自动改成作者70/30或冷却器LOBO。上采样1Hz变量不产生新高频信息。

Cranfield保留777父记录和13状态。主比较全部方法同用电流，以对齐此数据集的公开对照；位置误差+电流只能另设共同预算。五个子周期继承父记录划分，预测在父记录内聚合、主指标按记录计算，不将3885个周期视为独立试验。

SKAB保留仅正常训练、正常校准和既定混合/严谨集合。四法公共64个真实观测点是本次适配，为MOMENT的8点patch对齐；不是作者原参数。没有改变24套索引、数据或已审计标准化数值。实际时间与评分覆盖见`SKAB_CONTEXT64_COVERAGE.csv`，不能称64秒。阈值仅用正常校准；主配置末端点通道平均绝对重构误差，采用校准分位.999×4/3，公开比较中的.99另列，不测试后选阈值；禁用point adjustment和官方连续窗口判定来冒充同一逐点指标。

## 4. 不能直接照搬的部分

### PEECOM发布路径

通用`peecom_preprocessor.py.process_all`包含演示随机数据，不能调用为真实入口。通用handler另有默认传感器修正，且其默认特征是142列，与正式发布148列的列集合也不同。

作者补充说明将发布路径指向`preprocess_efficient.py`，它未在当前取得源码包中出现。我们按正式表的136个统计列（17×8）和12个关系列重建；比值加1e-6与作者补充文档一致。**全部2205×148个数从我们的原始数组重算后，与发布表逐列数值核验通过。** 标签行序对应，14物理通道的122列与all17同名列精确一致。

因此正式加载从我们的清理数组重算，不读作者缓存当训练数据；也不需要启用通用传感器修正才能复现该发布表。不能仅因代码存在修正功能便断言发布表被补值。通用142列代码另存`reference/`供追溯，不作为主入口。

### 论文与代码版本差异

CNN原论文70/15/15，可得复现notebook70/30。CNN通道最大值缩放实际启用，GCAEC同类缩放行被注释，不能互相套用。GCAEC泵notebook将输出硬编码为5，而泵只有3类；适配必须按schema建立3/4/3/4输出并映射标签。`windows_per_epoch=1e6`不代表一百万增强样本，generator实际枚举有限完整周期。

度量集成论文的RF树数、激活、epoch和batch与代码有冲突。旧D.normalize常数在缺少辅助包实现时无法确定完整语义，本次以已审计log1p显式替代，不声称精确复现。RSS、标准谱点RMS和原提供特征不静默互换。

RAVEN的MA15前15点取累计均值，之后取此前15点、不含当前点，辅助函数保留此边界。minmax是逐样本方法，不是跨整个测试集拟合；对常量周期增加零输出保护。

### SKAB模型接口

MOMENT官方演示读取UCR单变量数据；其中插值、文件名解析等不是SKAB处理规则。60点有效输入左补到512会出现不完整patch，官方mask仅把8点全有效的patch视为可见，因此选公共64点。padding数值验证通过，但真实权重前向仍需验证。

Conv-AE末层原输出1通道，对8通道目标可能广播，不能当作8个独立通道重构。适配要求改8并记录；原seed0和validation_split不能覆盖新协议。需要早停时，只能从正常训练行内部先隔离监控子集再切窗口，不随机拆重叠窗口。

CHARM比较提供了线性头AdamW、lr1e-3、无weight decay、1000E；它不是已发布的三个完整SKAB训练器。TS2Vec/T-Rep需明确预训练预算，MOMENT需下载锁定权重、核验冻结编码器和新线性头。原逐试验训练、全窗口评分和连续判定不直接移入我们的独立正常训练协议。

## 5. 已实现、验证及使用

`configs/*.json`为16项来源设置和适配约定；`SETTINGS_CATALOG.json`汇总；`SOURCE_EVIDENCE.json`提供固定文件SHA256/行号。PEECOM详细设置主要依据作者补充材料与代码，不冒称已核对未取得的主文全文细节。

`preprocessing.py`连接已审计数据入口并提供确定性输入视图。返回的是拟合前输入，`required_fit_transform`指出后续处理；训练器仍需只用训练集拟合缩放或筛选。`published_peecom_features.py`提供正式148/122列重算。

`verify_preprocessing.py`已核验作者pandas重采样语义、MA边界、常量保护、禁止测试拟合、完整patch mask以及6套SKAB协议64点类别覆盖。`verify_published_features.py`核验全部发布特征表，证据在两个VALIDATION.json。没有模型效果或运行时间结果。

```python
from preprocessing import load_recipe_view, TrainChannelScale, iter_recipe_windows

train = load_recipe_view('ZeMA','CNNKH','strict',11,'train')
test = load_recipe_view('ZeMA','CNNKH','strict',11,'test')
scale = TrainChannelScale('channel_max').fit(train['X'], partition=train['partition'])
x_train = scale.transform(train['X'])
x_test = scale.transform(test['X'])

# MOMENT返回8×512输入及512长度mask；观察窗口为64点
w = next(iter_recipe_windows('MOMENTLP','strict',11,'train'))
```

迁移机器可指定`protocol_root`、`clean_root`和`espset_zip`；内容指纹必须相同。打包版含轻量`audited_protocol/`，不重复放入传感器数组。原论文及仓库仍见此前资料包。这里没有自动启动训练。

## 6. 主要依据

[ESPset](https://github.com/NINFA-UFES/ESPset)、[度量集成](https://github.com/NINFA-UFES/ensemble-metric-learning)、[度量论文](https://doi.org/10.1016/j.petrol.2022.110875)、[InceptionTime](https://github.com/hfawaz/InceptionTime)、[HYDRA](https://github.com/angus924/hydra)、[MultiRocket](https://github.com/ChangWeiTan/MultiRocket)。

[PEECOM补充材料](https://doi.org/10.5281/zenodo.22094342)、[GCAEC源码](https://gitlab.com/protsenkovi/efd_nn)、[GCAEC论文](https://doi.org/10.3390/s21134410)、[CNN论文](https://doi.org/10.3390/s20113307)、[RAVEN](https://github.com/BlueAsuka/RAVEN)、[RAVEN论文](https://doi.org/10.1016/j.cirp.2025.04.083)。

[TS2Vec](https://github.com/zhihanyue/ts2vec)、[T-Rep](https://github.com/let-it-care/t-rep)、[MOMENT](https://github.com/moment-timeseries-foundation-model/moment)、[SKAB](https://github.com/waico/SKAB)、[CHARM比较论文](https://arxiv.org/abs/2605.31580)。公开成绩不是当前清理数据的实测成绩。
