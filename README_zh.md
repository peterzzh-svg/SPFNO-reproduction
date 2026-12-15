# SP-FNO 复现说明

本仓库对应论文《SP-FNO：结合傅里叶神经算子编码器与语义原型对齐的电机驱动工业设备跨域故障诊断方法》。SP-FNO指完整框架，FNO指信号编码器。仓库保存代码和配置；数据、权重和数值结果在单独的资产包。

## 一条命令复现数值结果

使用Python 3.11。将5个ZIP解压到同一父目录，合并得到完整的`SPFNO_assets`文件夹。下载地址由`configs/assets.json`提供；当前URL为空表示尚未上传，不能据此下载。

```shell
python run_reproduction.py --assets-dir "D:/SPFNO_assets" --out outputs/paper --full-hash
```

该入口自动建立`.venv-reproduce`、安装锁定版本的报告依赖并运行复现；后续复用环境。首次安装需要连接PyPI；环境和资产齐备后，默认复现可离线运行，不需要GPU、PyTorch或嵌入API密钥。

默认命令会检查文件哈希，从426组原始预测重新计算指标，核对136个分类均值/标准差单元格，从原始测速样本重算3个延迟单元格，并重建图5、图6的数值图。输出包括`per_run_metrics.csv`、`table_summary.json`、`paper_table_validation.json`、`deployment_summary_from_recorded_timings.json`和`figures/`。模型推理、新训练与硬件测速分别使用inference、train和latency入口。

如果当前Python已经安装`requirements.txt`：

```shell
python reproduce.py --all --assets-dir "D:/SPFNO_assets" --out outputs/paper --full-hash
```

## 实际执行权重及新训练

按PyTorch官方安装选择器安装适合硬件的PyTorch，再安装`requirements-models.txt`。已验证的CUDA运行环境为PyTorch 2.11.0+cu128。默认报告环境与模型环境分开，避免默认命令安装GPU依赖。

```shell
python -m pip install -r requirements-models.txt
python reproduce.py --mode inference --all --method CLIP_L1_domain_symmetric --device cuda --assets-dir "D:/SPFNO_assets" --out outputs/inference
python reproduce.py --mode train --dataset Cranfield --method CLIP_L1_domain_symmetric --protocol mixed --seed 11 --device cuda --assets-dir "D:/SPFNO_assets" --out outputs/new_runs
```

`inference`逐一执行36个主模型检查点，核对原始记录级预测；Cranfield先对5个周期的概率求平均。可改为`--device cpu`，运行会更慢。`--limit 8`仅验证有限记录，输出会明确标注，不能作为完整测试成绩。

`train`按固定准备数据和其记录的随机种子启动新训练，默认batch32、lr0.001、最多200轮、早停15轮；添加`--epochs 1 --patience 1`可做训练试运行。FNO、CE_L1_domain及CLIP_L1_domain_mixed分别对应论文中的分类器、语义辅助和mixed目标消融。

## 基线、表征分析与新测速

先阅读`docs/BASELINES.md`并准备可选依赖。基线按方法调用原有工作器；`--smoke`为缩小规模的路径检查，移除此参数才使用完整配置。

```shell
python reproduce.py --mode baseline --dataset ESPset --method RF --protocol mixed --seed 11 --smoke --assets-dir "D:/SPFNO_assets" --out outputs/rf_check
python reproduce.py --mode analyses --method CLIP_L1_domain_symmetric --device cuda --assets-dir "D:/SPFNO_assets" --out outputs/analyses
python reproduce.py --mode latency --method CLIP_L1_domain_symmetric --protocol strict --seed 11 --device cuda --assets-dir "D:/SPFNO_assets" --out outputs/new_latency
```

`analyses`从冻结检查点重算表征指标；`latency`在当前机器上记录新的延迟测量。

## 实验数据与模型

保留的实验仅涉及Cranfield、ESPset和ZeMA四项任务，mixed/strict协议及种子11/22/33。源码对照哈希在`configs/source_provenance.json`，验证记录在`docs/VALIDATION.md`。

语义原型随论文实验记录提供。资产包包含归一化L1类别原型、类别编号及编码文本，类别描述和知识层级元数据位于`src/new/definitions`；加载时核对任务映射和文件哈希。Names/L2/L3训练通过`--cache`选择对应文本向量库。Mantis对照采用公开MantisV2，冻结编码器并训练分类头；模型版本、下载命令和检查点配置见`docs/BASELINES.md`。
