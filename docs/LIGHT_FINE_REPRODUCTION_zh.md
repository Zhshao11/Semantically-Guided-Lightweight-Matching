# 完整轻量精匹配器：实现、同预算训练与评价复现

本轮在固定粗匹配之后替换局部精匹配模块。模型仍为原T05编码器及UniformK256查询，原阈值/互检候选、源点坐标、候选顺序、分数、7×7目标窗口、有效掩码、过滤及完整仿射RANSAC保持不变。只有目标坐标的预测结构变化。协议在`configs/light_fine_v1.json`，实现为`sglm/light_fine.py`。

## 实际三个版本

| 版本 | 总参数 | 局部可训练参数 | 组成 |
|---|---:|---:|---|
| original | 37,219 | 513 | 原LocalCorrelation，共享16→32投影、温度、全窗A期望 |
| adapter_A | 38,307 | 1,601 | 光学/SAR独立16→16→16残差适配，再用原投影/相关/A期望 |
| complete | 48,749 | 12,043 | 相同独立适配、源3×3结构上下文、学习代价、硬位置选择和有界连续残差 |

独立适配是原细特征采样token上的轻量残差MLP，输出投影初始为零，因此适配版本初始A与原有效对应逐位一致。它不改变编码器、细FPN或目标采样坐标。

完整版本以固定光学源点为中心采样3×3细格，原图步长2px；无效特征清零，并把9位有效掩码一并输入。153→32→32网络输出上下文向量，加到源中心投影上。源坐标始终固定，邻域只提供特征信息。

目标仍为原SAR7×7采样格。q/k归一化后保留原点积/可训练局部温度，再将q、k、q*k及abs(q-k)拼接为128维，经32维隐层输出额外局部代价。上下文输出和代价输出初始化为零，不额外引入置信度过滤。

完整版本在训练与推理中都取49格最大得分位置作为离散目标位置。训练使用`onehot + (softmax - softmax.detach())`提供直通梯度；前向仍是同一个硬选择，推理没有直通计算。该梯度是优化近似，不等于argmax真实导数。本轮未加入分类、KL、排序或可靠性辅助损失。

选中位置的32维代价隐层输出9个残差权重，限制在选中格附近、原窗口内的有效3×3邻居。对有效邻居softmax，得到邻居位移的期望，再乘1/2。因此残差每轴≤1个原图像素，理想连续结果在原有效采样凸包内，不向外扩窗。原有效采样间距是2px，这里不是原图3×3像素。原窗口边界与无效邻居严格屏蔽；残差头bias中心4、其他0，初始为接近零的小残差。BF16有限精度与凸包的数值检查另报告。

## 训练固定条件

三组从原T05第18轮SHA256 `f9ff3f377394514fce2dd72ef349d7a0a71a10d0b2d73a3bd59ce131e23efe90`开始，原骨干/细FPN/粗描述子/粗温度/no-match及全部BN参数和统计冻结，仅各自完整local模块可训练。original对照只有其原有513参数；完整组的适配、上下文、代价与残差全部开放，不是513参数实验的延续。

7912对去重训练；每组4轮=7912更新，batch4、AdamW lr2e-4、weight_decay1e-4、clip5、无scheduler、BF16。三组每batch共享唯一的冻结编码及粗匹配输出，同样本顺序和在线仿射；每轮保存流SHA，独立重算验证。保留固定第4轮最后权重，不按各组最佳轮选型。

训练只有`0.2*SmoothL1(predicted_target, nominal_truth)`，原图像素xy单位，每图内先对对应及xy平均，再按batch平均。监督限定为真实有效采样支持内、源及目标影像有效的名义真值，三组监督集合完全一致；不使用GT窗口，不把窗外真值夹到边缘。为此使用此前审计的convex-support算子，结果与历史仅用±6px矩形的训练分开记录。

监督方向是原光学源坐标经A_forward映射到扰动SAR目标；图像生成仍逆向采样。该名义真值继承原始配准残差，不保证精确的物理地物重合。

## 开训前门槛

新增7项测试及全仓库回归；真实24对原候选/源点/分数/有效掩码不变、原和适配初始回归、完整残差范围检查；4个训练来源样本做4次梯度检查后丢弃权重。正式训练重新初始化，不继承预检查权重。

原K256、适配和完整未训练版本均按相同24对、独占5090、CPU uint8到RANSAC边界测量。完整初始版本中位≤15ms且峰值allocated≤128MiB，才允许启动正式训练。60%为开发精度目标，不是门槛前已达成绩，不作保证。

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=runs/teacher_preflight_v1/.venv/lib/python3.10/site-packages:. \
 .venv/bin/python -m pytest -q tests/test_light_fine.py
PYTHONPATH=. .venv/bin/python scripts/benchmark_light_fine.py --root /path/to/OSDataset2.0 \
 --stage initial --group original --round 1
# adapter_A和complete同样调用，分别新进程。
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/preflight_light_fine.py --root /path/to/OSDataset2.0
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/train_light_fine.py --root /path/to/OSDataset2.0
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. .venv/bin/python scripts/evaluate_light_fine.py --root /path/to/OSDataset2.0
PYTHONPATH=. .venv/bin/python scripts/time_light_fine.py --root /path/to/OSDataset2.0
PYTHONPATH=. .venv/bin/python scripts/verify_light_fine.py
PYTHONPATH=runs/teacher_preflight_v1/.venv/lib/python3.10/site-packages:. .venv/bin/python scripts/report_light_fine.py
```

## 精度、计时与文件边界

评价同952对固定验证、同原独立16×16有效探针；全部952保留SR分母，求解失败计失败，RMSE中位/P90只对求解成功对计算并单独注明。拟合只用预测对应；GT在模型预测与拟合完成后才用于评价和事后诊断。同45974条实际支持命中集合用于定位分布比较。每对每组重置原RANSAC seed20261125，各自独立计算内点。

正式计时另外重测原T05 K256和三个最后权重，各3轮、同24对/每对预热3/重复5，每组每轮新进程仅加载一个模型，随机化组别运行顺序，独占同一物理5090。边界包含CPU常驻uint8到H2D、归一化、完整编码/匹配/精化、坐标D2H和原RANSAC；不含磁盘I/O/GT。无hook无特征缓存，CUDA前后同步，峰值allocated含实际单模型全流程，reserved另记。输入哈希一致，原候选数一致；不把原53.90MiB当硬上限，不因FHReg耗时放宽15ms。

公开报告、逐对指标与配置在reports/light_fine_v1，训练权重、原热图和逐对应数组仅保留私有runs/light_fine_v1并同步本地。最终交付副本位于本地outputs。没有启动语义、动态预算、额外模型种子或测试集评价；验证集已多轮用于开发，当前单种子结果不是独立最终测试。
