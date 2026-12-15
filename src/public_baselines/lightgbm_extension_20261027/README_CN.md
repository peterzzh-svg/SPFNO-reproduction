# ZeMA：LightGBM替代MVHFC

用户要求有作者公开代码的强基线，不再自行改算法。选择LightGBM：直接调用PEECOM作者在Zenodo22094342发布的scripts/compare_lightgbm_baseline.py中的fit_fixed_model函数，源码逐字节保留；官方LightGBM库版本4.6.0与作者归档manifest一致。

原脚本固定配置300棵树、learning_rate=.05、num_leaves31、min_child_samples20、colsample_bytree=.9、class_weight=balanced等全部保留。只将random_state从作者42改为用户11/22/33。n_jobs保留作者1。无新增损失、随机隐藏层、特征选择、采样、阈值、参数搜索或早停。不能把此基线称为已证实的ZeMA最新SOTA。

作者归档原分层80/20四目标准确率：冷却100%、阀98.8662%、泵99.7732%、蓄能器98.1859%；属于原148特征与作者划分，不能当作我们122特征、mixed/strict新协议的成绩。原LOBO部分目标转移很弱，亦不能以高分随机划分代替跨工况结果。

必要接入差异：继续使用用户已审计的14物理通道、作者公式生成122维统计/物理特征（原17通道148维）；使用固定mixed/strict与11/22/33三种子；四个物理部件3/4/3/4类，不预测stable_flag。输入不额外标准化，拟合只用train；val/test只在训练结束后评分，不用于择参。神经200/P15规则不套给树模型，保留作者300树。

代码来源：https://doi.org/10.5281/zenodo.22094342
论文：https://www.sciencedirect.com/science/article/pii/S2307187726004384
官方算法：https://github.com/lightgbm-org/LightGBM

来源身份、归档MD5、原始脚本SHA256、版本及参数锁在AUTHOR_LOCK.json；worker在运行时强制检查。现有基线源码和DeepFusion源码不修改。
