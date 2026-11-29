# 只改变局部热图监督的配对四轮实验

本轮保持原37,219参数的T05 UniformK256模型和A全窗口期望推理，不添加在线模块、不训练注意力、不改变粗匹配、窗口、过滤或RANSAC。仅比较两种训练损失，采用固定第4轮最后权重，禁止按各组最佳轮挑选。

## 审计结果与边界

实际T05训练入口为`scripts/train_t03.py`调用`sglm/t02/loss.py:b0_loss`。细定位只有原图像素xy坐标的SmoothL1，每个影像对先平均有效对应及xy，再除batch大小，权重0.2；没有直接热图监督，也没有置信度/类别/难度降权。原前400步用GT窗口，之后用预测粗匹配。本轮不引入GT窗口。

坐标方向为光学源坐标经A_forward到扰动SAR；图像生成使用逆向采样。原coarse_xy是8px单元中心，细采样间距2原图像素、align_corners=False。名义真值继承原始配准残差，不能解释为真实地物精确对应。

原refiner-only训练的监督窗口用±6px矩形，加真值与源掩码及local valid。训练来源固定256对中36,834个候选，16,366条进入坐标监督，其中40条不在实际有效采样坐标凸包。为了只改变损失，保留两组原坐标监督口径，单独报告差异；新增分布监督仅用于16,326条真正有效且可达的对应，不夹边、不恢复窗外候选。

## 实验协议

固定协议见`configs/heatmap_supervision_v1.json`。两组都从SHA256为`f9ff3f377394514fce2dd72ef349d7a0a71a10d0b2d73a3bd59ce131e23efe90`的原T05第18轮开始，K256；只训练`local.project.weight`的512参数与`local.log_temperature`的1参数。所有编码器、细FPN、粗匹配与BN参数/统计均冻结。这沿用此前原refiner-only的可训练范围，故无效时不能据此判定整个网络容量不足，也不能据此判断开放细FPN后一定无效。

对照：`0.2 * SmoothL1`；实验：`0.2 * (SmoothL1 + KL(q || p))`。KL额外权重1.0。q是在原有效采样格上，以连续名义真值为中心、σ=2原图像素的高斯归一化概率；不是最近格独热标签，也不要求无条件变尖。σ是固定的一格细采样间距假设，不是已测量原配准残差，不据验证结果调参。无效/不可达真值不产生分布标签。两组坐标项完全相同。

有限窗口边界处的高斯被原有效格截断，再归一化；其离散均值不保证精确等于连续真值，因此KL与原坐标项可能有局部张力。这里检验的是这一固定软标签规则，而不是证明它是无偏的精确真实分布；不在验证集扫描宽度来抵消结果。

两组共享每batch唯一的冻结编码与粗匹配输出、候选ID/顺序/置信度/窗口/掩码。训练辅助函数只重放原局部线性投影、温度和softmax；额外返回稳定log_softmax供KL使用，逐位核对它与原forward的目标和热图一致。正常推理仍直接用原LocalCorrelation，不调用训练标签函数、不输入GT。

先固定去重训练来源256对及矩阵，其中32对作为400步可学习性检查。门槛为实验组训练KL下降、真值最近有效格3×3原概率质量上升、坐标损失下降，均超过1e-6且梯度有限非零。该检查只排除完全不学习，改善幅度需如实报告，不能当泛化证据。两组正式训练重新从T05开始，不继承预检查权重。

正式训练：7912对，原在线仿射增强分布，batch4，4epoch=每组7912更新；AdamW lr2e-4、weight_decay1e-4，无scheduler，梯度clip5，原BF16。每epoch记录共享样本/增强流SHA，所有冻结状态SHA不变；记录坐标/KL加权梯度范数、监督数量和温度，不为匹配结果调节权重。温度作为两组原有可训练参数正常更新，不做温度扫描。

## 运行与复核

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=runs/teacher_preflight_v1/.venv/lib/python3.10/site-packages:. \
 .venv/bin/python -m pytest -q tests/test_heatmap_supervision.py
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/train_heatmap_supervision.py \
 --phase preflight --root /path/to/OSDataset2.0
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/train_heatmap_supervision.py \
 --phase train --root /path/to/OSDataset2.0
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/evaluate_heatmap_supervision.py \
 --root /path/to/OSDataset2.0
```

完成后拒绝覆盖原运行。预检查/正式训练/验证日志、权重和逐对应热图存私有runs；不把热图、图像或权重发布GitHub。原T05与两个最后权重均在同952对固定验证上比较；原T05回归必须精确还原，三组拟合候选、窗口掩码、分数和源坐标与前轮缓存一致。使用原独立探针、每对重置RANSAC seed20261125，所有失败保留在952分母。真值只用于训练监督及事后诊断，不参与推理候选选择。

同时比较同45,974条实际支持命中的点误差、最大峰错误及固定3×3原概率质量，和训练来源固定256对前后表现。RMSE分位数按求解成功范围单独报告；无求解时不从SR分母删除。验证已多轮参与开发，此轮仅一个配对训练种子，不能宣布统计稳定性；只有机制有效后再考虑新增种子及未参与选型测试集。
