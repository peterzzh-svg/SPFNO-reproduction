# 四数据集、16项方法：仓库与当前数据的适配审查

日期：2026-10-26。结论：**需要少量适配，但目前没有依据普遍改骨干、加注意力或重新设计损失。** 优先修复输入轴、类别数、分组验证、输出语义和异常评分。这里是我们协议下的方法复用，不是公开成绩的原样复现。

审查依据：本地保存的作者仓库与notebook、上一步的`SOURCE_EVIDENCE.json`、16份设置、固定数据锁及24套划分。新增来源摘录和SHA256见`SOURCE_CHECKS.json`。原数据、划分、原作者代码和上一步交付包均未改写。本目录只增加适配代码和审查材料。

## 一、与当前数据对照后的决定

| 数据集 | 当前主设置 | 必须维持的边界 |
|---|---|---|
| ESPset | 5963条、五类、6100谱点、单通道 | 输入是阶次谱；候选重复组保持隔离。严格测试设备1/9，不能重用作者样本随机CV替代 |
| ZeMA | 2205周期、14物理通道；四部件类别数3/4/3/4 | 四目标分别训练；stable不是分类目标，CE/CP/SE不进入主比较；严格版是跨工况组合，非真实跨设备 |
| Cranfield | 777条父记录、13类、电流单通道；每记录5个400点周期 | 子周期跟随父记录；严格测试40kgf，是跨负载。正常类在当前schema里为4，不是仓库的0 |
| SKAB | 八通道、仅正常训练、独立正常校准；共同64观测点 | 不是64秒；不跨文件/划分/断点拼窗；验证和测试只评分共同有效末端点；不采用point adjustment |

这些设置已在前一步数据审计及输入加载验证中通过。本次重新核对固定配置与源码冲突点，未重新运行全量清洗。此前的`VALIDATION.json`确认24套索引和训练标准化；`ACTUAL_LOADER_SMOKE.json`验证真实数据视图。这里新增的模型检查是合成小批量，不冒称整批真实数据训练验证。

## 二、16项逐一判断

### ESPset

| 方法 | 必要适配 | 保留什么 / 目前限制 |
|---|---|---|
| Expert7 + RF | 从已清理行提取7特征；明确采用作者RSS版本；用固定val选max_features；种子11/22/33替换脚本常量 | 保留RF及专家特征。不能混用原提供特征、RSS和标准RMS；三者不是同一输入版本 |
| 度量集成 + RF | Torch输入为N×1×6100，标签五类；类均衡批次只从train取真实样本；15个网络用可追溯子种子；固定val选模型/RF参数 | 保留8维嵌入、原三种度量损失和集成。当前源码只有3个文件，缺rpdbcs、skorch_extra、balanced sampler等实现，不能称精确可运行复现。log1p是已声明的适配，不能冒称还原了缺失的D.normalize |
| InceptionTime | Keras输入N×6100×1、输出5；用我们的索引和val，绕过作者数据下载/切分入口 | 保留5成员、6层及原核大小；保留逐谱z-score主版本，不因测试效果差临时切换。原checkpoint/降学习率监控train loss，改成val监控属于另外的训练策略选择，不能无记录替换 |
| HYDRA + MultiRocket | 单变量HYDRA；MR输入N×6100；随机核与MR阈值只用train；固定val选Ridge alpha，绕过默认样本级CV | 保留两分支原值/差分特征、HYDRA SparseScaler及MR StandardScaler。Numba随机流需显式控制并保存参数指纹；仅np.random.seed不足以保证已编译函数复现。原HYDRA随机W不是buffer，直接.to(cuda)不可靠；先用原CPU路径，GPU化需完整迁移权重及中间张量 |

频谱的绝对位置与幅值可能有诊断意义，当前不额外加入平移、反转、时间扭曲或PE。逐谱z-score是否损害幅值信息，可以以后做预先命名的消融，不能先看测试结果再决定基线输入。

### ZeMA

| 方法 | 必要适配 | 保留什么 / 目前限制 |
|---|---|---|
| PEECOM特征 + RF | 用14通道122列重算，不读作者缓存替换清理数据；四目标分别训练；StandardScaler及SelectKBest50仅在train拟合 | 保留已核验的统计/物理特征、RF200。旧通用142列入口与发布148列不是同一schema；我们的all17重算已逐列匹配发布表，故主14通道列集可追溯 |
| 同特征 + CatBoost | 输入同122列、四个独立目标；类别权重只根据train统计；固定随机种子 | 不需要重写树模型，不额外标准化。保留已选300迭代/深度6等配置；这是公开强基线，不能称其分数已经在我们划分上验证。当前本地缺catboost运行依赖 |
| GCAEC | 输入N×1000×14；四目标的softmax改3/4/3/4；重构输出必须1000×14；每epoch的“test”回调改接val；现代Keras形状API适配 | 泵/冷却器/阀门/蓄能器notebook全部写死Dense(5)，需要改。解码通道原本从X_train动态读取，并非原代码写死17；只需保证传入14。保留门控卷积、时间Dense、2维瓶颈及1:1重构/分类损失 |
| König–Helmi CNN复现 | N×1000×14转N×14×1000×1；train通道max缩放；类别瓶颈及softmax均随目标取3/4；现代Keras接口适配 | 另外三个notebook证明瓶颈也按类别数设置，不只改末层。保留5个卷积块、BN、512维全连接和SGD；源码来自GCAEC作者的复现路径，不能称原论文作者代码 |

GCAEC的InstanceNormalization按“每样本、每通道、沿时间轴”归一化。若现代环境不支持TFA，用等价GroupNormalization(groups=-1, axis=-1, epsilon=1e-3)，不能随意换成BatchNorm或跨通道LayerNorm。当前CPU数值公式检查通过。

2205周期与作者某些稳定子集/随机70:30不同，这是任务协议差异；不能为了复现高分删除未稳态周期。1000点视图只复用作者重采样算子，不会使1Hz传感器产生真实100Hz信息。

### Cranfield

| 方法 | 必要适配 | 保留什么 / 目前限制 |
|---|---|---|
| InceptionTime | 数据集公开比较的tsai路径，c_in=1、c_out=13、长度400；从我们meta取标签及父记录；固定父记录val | 保留该路径单骨干/300E，不能与ESPset五成员/1500E版本混记。当前本地缺tsai，锁版本后需真实前向验证 |
| LSTM-FCN | 同N×1×400、13类；保留数据集tsai实现的分支及维度处理，不直接拼入旧Keras UCR加载器 | 不擅自新增SE/attention，也不能把“维度交换”当普通转置修掉。tsai默认结构和版本仍需安装后锁定；独立旧Keras作者仓库只作方法参考，不混成另一实现 |
| RAVEN CWT + LDA | 复用MA15、逐周期minmax和300个morl随机尺度；类别按schema对应；五周期预测合成一条记录 | 核心CWT/LDA无需改。原文件名解析和周期随机拆分入口要绕过；常量周期保护保留。概率列按classes_对齐后再平均，不能直接平均类别编号 |
| HYDRA + MultiRocket | 同400点电流及train标准化；单变量实现；核/特征缩放train拟合、固定val选alpha | Ridge没有predict_proba，父记录应平均decision_function得分再argmax，不能把原始分数冒称概率。保留HYDRA/MR核心，种子和CPU/GPU问题同ESPset |

四法均按父记录计算主准确率、macro-F1及模型选择指标。神经softmax和LDA可以平均类概率；Ridge平均类得分。所有方法的类别列统一13类顺序；正常=4。可选的位置误差+电流必须给四法共同设第二套预算，不能只给某一方法多通道。

### SKAB

| 方法 | 必要适配 | 保留什么 / 目前限制 |
|---|---|---|
| MOMENT-LP | 八通道64点左补512，mask仅最后64有效；必须embed(reduction='none')保留B×C×64patch×D；新建共享Linear(D,8)逐patch重构，去补零后仅评分末端 | 默认embed会平均通道及patch，直接使用会丢失逐点对齐。保留冻结骨干并强制eval；保留RevIN反归一化，统计必须对应同一次输入。不能缓存embedding后使用另一批的RevIN统计。真实预训练权重前向尚未验证 |
| TS2Vec-LP | 八通道正常train预训练；保持逐点表示encoding_window=None，推理mask='all_true'；冻结后新线性头输出8通道 | 保留重叠裁剪/二项遮挡。推理用仅包含截至当前点的64点窗口，末端评分；不能整段双向编码后声称无未来信息。异常val/test不参与自监督训练 |
| T-Rep-LP | 同上；显式t2v_sin、128维表示及64维时间嵌入；记录观测编号时间语义 | 默认time_embedding=None不能代表完整T-Rep。暂不把真实Δt塞入原时间损失；这会改变目标语义，应另立变体。推理return_time_embeddings=False时encode返回numpy表示；不能误把返回值当二元组拆开 |
| Conv-AE | 原末层filters=1改8；公共窗口60→64；去除seed0硬编码；不用窗口随机validation_split；损失前严格检查预测与目标形状 | 原(N,T,1)可能广播到(N,T,8)，程序不报错也不代表正确重构八通道。保留原卷积/反卷积、Dropout及MSE训练，公共MAE用于评分。早停若启用需从正常train内部按连续行隔离监控段并加窗口间隔；正常calibration保留给阈值，不代替训练数据 |

64点是共同窗口协议，非声称所有原论文都用64。它形成8个完整有效MOMENT patch；其余56个patch是padding。共同末端点MAE、正常校准阈值.999分位×4/3、共同评分行和禁用point adjustment属于比较协议变化，须在报告中写清，不能与原试验前400行训练/全窗口残差/持续报警规则下的公开成绩直接比较。

本次不追加噪声增强、插值或异常样本训练，也不统一改掉各方法有来源的内部归一化。TS2Vec/T-Rep的正常预训练预算、头训练预算、MOMENT权重revision必须在正式跑前固定，不能凭测试分数调节。

## 三、已做的适配与验证

- `adapters.py`：CNN布局；严格形状评分；按类别列对齐的记录概率/得分聚合；ZeMA GCAEC和CNN的3/4类构建器；64×8 Conv-AE构建器。没有完整训练调度器。
- `moment_adapter.py`：冻结/eval骨干、无pooling、独立线性patch头、同批RevIN反变换和padding保护。没有下载或捆绑权重。
- `verify_adapters.py`：TensorFlow 2.15.1 CPU合成小批量检查。GCAEC与CNN各3/4类均前向并检查有限梯度，Conv-AE检查8通道输出与梯度，InstanceNorm公式一致，单通道广播被拒绝，类别列对齐/父记录聚合通过。
- MOMENT仅使用API模拟骨干检查冻结、mask、输出形状及头梯度；**不是官方checkpoint前向通过**。其他方法没有在这一步完成端到端训练验证。

本次新增模型检查结果见`ADAPTER_VALIDATION.json`。来源位置和文件指纹见`SOURCE_CHECKS.json`；16项机器可读结论见`ADAPTATION_MATRIX.csv`。

## 四、正式运行前仍需补齐

1. 度量集成缺失辅助库的实现及论文/代码版本选择；不能用一个普通CNN替代后沿用原方法名称。
2. tsai、CatBoost及需要的度量学习依赖；固定版本、确认两种InceptionTime实现身份。
3. MOMENT权重下载、revision/哈希、真实输入mask与RevIN前向检查。
4. HYDRA/MR保存随机核、阈值、缩放器及Numba种子控制；固定val替代内部CV。
5. 将上述构建器接入固定协议的完整训练器，加入正常专用预训练/监控、记录级验证、统一指标和运行manifest。这些还没因本次接口检查自动完成。

建议先补齐这些接入条件，再跑基线。加PE、换损失、改变传感器预算、用真实Δt改T-Rep或重构骨干都放在后续独立命名的变体实验；当前没有结果证据支持预先改造它们。

另已核对当前scikit-learn构造签名：原MultiRocket的`RidgeClassifierCV(normalize=False)`会遇到已移除参数。适配时保留外部StandardScaler，改用固定验证集选择的RidgeClassifier，不传normalize；这同时解决版本接口和内部CV不遵守分组协议的问题。`RUNTIME_STATUS.json`只记录可用包/版本及已检查接口，不表示这些包的完整训练路径均通过。
