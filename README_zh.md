# SP-FNO 复现说明

仓库只保存论文相关的实验代码、配置和说明。权重、预处理输入、固定划分、预测与实验数值结果位于单独的 `SPFNO_assets` 资产目录。

## 网盘链接

作者尚未上传，`configs/assets.json` 中的链接和提取码暂为空。上传后更新该文件；不要把空链接写成已经公开。

下载并保留整个 `SPFNO_assets` 目录树，然后执行：

```bash
python -m pip install -r requirements.txt
python reproduce.py --all --assets-dir "你的/SPFNO_assets路径" --out outputs/paper
```

默认的一键命令从逐记录预测重新计算 426 次入稿实验的指标、核对分类表全部 136 个均值/标准差单元格，并从原始测速样本重算部署统计、重绘原型和表征分析数值图。它不是重新训练。

## 真正执行模型推理

安装与你硬件匹配的 PyTorch 后：

```bash
python reproduce.py --mode inference --all --method CLIP_L1_domain_symmetric --device cuda --assets-dir "资产路径" --out outputs/inference
```

这会加载 36 组原始主模型权重并在完整测试集上推理。已实测 19,729 条任务记录，预测变化数为 0。Cranfield 先对同一记录五个周期的 softmax 概率取平均；ZeMA 四项任务独立建模。

## 从头训练

```bash
python reproduce.py --mode train --dataset Cranfield --method CLIP_L1_domain_symmetric --protocol mixed --seed 11 --device cuda --assets-dir "资产路径" --out outputs/new_runs
```

默认最多 200 轮、早停 15 轮、batch 32、学习率 0.001。快速检查可加 `--epochs 1 --patience 1`。只使用验证集选轮次，训练不会回写原始权重或归档结果。

`FNO`、`CE_L1_domain`、`CLIP_L1_domain_mixed` 分别对应分类器、语义辅助和仅混合候选目标消融。Names/L2/L3 的原训练代码也保留，但原数值文本缓存缺失，需用 `--cache` 明确提供经过核验的缓存。

## 必须区分的复现层次

- 归档结果复核：读取原始预测，重新计算指标和统计量。
- 权重推理复核：真正执行已有模型，再与原预测逐条比较。
- 从头训练：重新优化参数，结果写入新目录；不承诺逐位恢复历史训练轨迹。
- 原型来源：L1 数值为基于验证分数方程取证恢复的归一化方向，不是原始 API 响应。完整主模型推理一致，并不能证明缺失 API 数组已恢复。
- Mantis 共享冻结骨干未包含在原存档；分类头和原结果保留，重新运行前须补齐上游骨干。

基线和表征分析命令、依赖与限制详见英文 README 及 docs。未在这次整理中重新运行全部 200 轮训练。
