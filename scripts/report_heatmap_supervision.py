"""Report the fixed contrast without selecting hyperparameters or adding experiments."""
import csv,json
from pathlib import Path
import numpy as np
from sglm.t03.runner import atomic_json


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=json.loads(Path('configs/heatmap_supervision_v1.json').read_text());out=Path(p['report'])
    r=json.loads((out/'evaluation_acceptance.json').read_text());gate=json.loads((out/'learning_gate.json').read_text());audit=json.loads((out/'supervision_audit.json').read_text())
    training=json.loads((out/'training_acceptance.json').read_text());s={x['group']:x for x in r['summaries']}
    validation_distribution=json.loads((out/'validation_distributions.json').read_text())
    epoch_rows=list(csv.DictReader((out/'training_epochs.csv').open()))
    gradient_rows=list(csv.DictReader((out/'gradient_audit.csv').open()))
    names={'T05':'原T05，未微调','coordinate':'对照：原坐标损失','coordinate_distribution':'实验：坐标＋热图KL'}
    control=s['coordinate'];experimental=s['coordinate_distribution'];train=r['training_diagnostic256']
    sr_gain=experimental['success_rate@5px']>control['success_rate@5px'];local_gain=experimental['inside_mean_error_px']<control['inside_mean_error_px']
    mass_gain=experimental['inside_truth3x3_mass']>control['inside_truth3x3_mass']
    promising=sr_gain and local_gain and mass_gain
    decision=('当前单种子结果同时改善最终SR、窗口内定位及真值附近质量，可作为后续配对种子复核的候选，尚不能宣布稳定收益。' if promising else
              '当前固定监督对照未同时改善最终SR、窗口内定位与真值附近质量，暂不将热图KL纳入主方法，也不追加验证集参数扫描；保留原A读出与T05基线。')
    lines=['# 原结构、只改变局部热图监督：配对四轮对照','',decision,'',
           '本轮没有新增推理模块、改读出、改候选或更换RANSAC。两组模型均37,219参数，仅共享局部投影512参数和原温度1参数可训练；所有编码器、细FPN、粗分支及BN状态冻结。未解冻细FPN是本轮明确边界，结果不能用来断言网络太小，或断言所有定位监督都无效。','',
           '## 1. 先核查现有监督','',
           'T05实际训练为b0_loss：细定位只用原图像素xy上的SmoothL1，权重0.2，无直接热图分布监督、无按置信度/难度降权。每影像对先对有效对应和xy平均，再除batch大小，故影像内每条权重相同，但有效对应多的影像单条权重较低。预测窗外位置不监督，细定位问题最严重的粗误匹配因此根本不进入细损失；这是监督范围，不是未发现的置信度加权。原400步GT窗口bootstrap之后使用预测粗候选；本轮不使用GT窗口。','',
           '坐标方向为光学源到扰动SAR：truth=A_forward(source)；细格间距2原图像素、像素中心xy、align_corners=False，坐标损失没有额外除窗口半径或图像尺寸。图像生成仍逆采样。名义几何监督继承原配准残差，σ并非经人工GT校准的残差估计。','',
           f"固定训练256对候选{audit['counts']['candidates']:,}条；原坐标监督{audit['counts']['coordinate']:,}条，新增KL可用{audit['counts']['distribution']:,}条；其中{audit['counts']['coordinate_outside_support']}条只通过旧±6px矩形，未落在原有效采样格凸包。本轮为保持原坐标对照不变，坐标项两组都保留旧口径，KL只监督真实可达有效支持；该差异单独披露，没有把无效位置夹到边缘。",'',
           '## 2. 预先固定标签和训练配置','',
           '- 对照：0.2×原坐标SmoothL1；实验：0.2×(原坐标SmoothL1＋KL(q∥p))，KL权重1.0。',
           '- q以连续名义真值为中心，在原有效采样位置上归一化高斯，σ=2原图像素（一细格）。该宽度承认未知配准残差，是训练前固定假设，不是测量结果；没有最近格独热，也不无条件追求尖峰。',
           '- 同T05第18轮初始化、同7912对去重训练、同在线仿射流、K256、batch4、lr2e-4、AdamW weight_decay1e-4、clip5、无调度、BF16。',
           '- 两组各4epoch=7912更新，固定最后第4轮；共享冻结编码、粗候选、分数、窗口和掩码。学习检查权重不进入正式训练。',
           '- 源检查点SHA256：'+p['checkpoint_sha256']+'。执行代码版本：'+training['git_revision']+'。','',
           '四轮训练逐候选呈现计数（包含跨epoch重复，不是独立场景数）：候选'+str(sum(int(x['candidates']) for x in epoch_rows))+'，坐标监督'+str(sum(int(x['coordinate']) for x in epoch_rows))+'，热图监督'+str(sum(int(x['distribution']) for x in epoch_rows))+'；旧矩形通过但实际不可达'+str(sum(int(x['coordinate_outside_support']) for x in epoch_rows))+'。逐轮数量和数据流SHA见training_epochs.csv。','',
           '| 组别 | 更新 | 加权坐标梯度范数 | 加权KL梯度范数 | 原局部温度 |','|---|---:|---:|---:|---:|']
    for x in gradient_rows:
        if int(x['step']) in [1,7912]:
            lines.append(f"| {x['group']} | {x['step']} | {float(x['weighted_coordinate_gradient_norm']):.6f} | {float(x['weighted_distribution_gradient_norm']):.6f} | {float(x['temperature']):.6f} |")
    lines+=['','对照组的KL梯度只是同批事后量级审计，不加入其反向更新；实验组两项都实际更新相同513参数。量级不同照实报告，未为接近成绩而调整权重。','',
           '## 3. 小样本能否学习','',
           '| 32对固定训练、400步 | 坐标损失 | KL | 窗口内平均误差(px) | 真值邻域原概率质量 |','|---|---:|---:|---:|---:|']
    for group,value in [('初始化',gate['before']),('仅坐标',gate['after']['coordinate']),('坐标＋KL',gate['after']['coordinate_distribution'])]:
        lines.append(f"| {group} | {value['coordinate_loss']:.6f} | {value['KL']:.6f} | {value['mean_error_px']:.6f} | {value['truth3x3_mass']:.6f} |")
    lines+=['','门槛通过但改善很小，仅证明训练路径存在；预检查实验组并未全面胜过坐标对照，不能将“能学习”等同机制有效。两种损失梯度均非零有限；真实数值在learning_gate.json与gradient_audit.csv，未为接近某组成绩单独改权重。','',
            '## 4. 全952对固定验证结果','',
            '| 版本 | SR@3px | SR@5px | 探针RMSE中位/P90(px) | 未达5px | 求解失败 |','|---|---:|---:|---:|---:|---:|']
    for g,v in s.items():lines.append(f"| {names[g]} | {100*v['success_rate@3px']:.2f}% | {100*v['success_rate@5px']:.2f}% | {v['solved_median_rmse_px']:.3f} / {v['probe_RMSE_P90_px']:.3f} | {v['failures5']} | {v['failed_pairs']} |")
    lines+=['','SR严格以独立探针RMSE<阈值判断，分母始终952；求解失败计失败。RMSE中位/P90只对求解成功影像对统计，不限于达到SR阈值的子集。原T05本轮精确回归，不套用其他微调模型历史成绩。','',
            '| 比较 | 阈值 | 失败→成功 | 成功→失败 | 仍失败 | 仍成功 | 净SR变化 |','|---|---:|---:|---:|---:|---:|---:|']
    for c in r['paired_changes']:lines.append(f"| {c['experiment']} vs {c['control']} | {c['threshold_px']}px | {c['failure_to_success']} | {c['success_to_failure']} | {c['both_failure']} | {c['both_success']} | {100*c['delta_SR']:+.3f}个百分点 |")
    lines+=['','## 5. 同45,974条窗口命中对应：定位和概率质量','',
            '| 版本 | 定位均值/中位/P90(px) | 真值邻域质量均值 | 最大峰<3px | 竞争峰比例 | 归一化熵 |','|---|---:|---:|---:|---:|---:|']
    for g,v in s.items():lines.append(f"| {names[g]} | {v['inside_mean_error_px']:.3f} / {v['inside_median_error_px']:.3f} / {v['inside_P90_error_px']:.3f} | {v['inside_truth3x3_mass']:.4f} | {100*v['inside_peak_within3px']:.2f}% | {100*v['inside_competing_fraction']:.2f}% | {validation_distribution[g]['entropy']['mean']:.4f} |")
    lines+=['','真值附近质量沿用上一轮固定定义：名义GT最近的原有效采样格为中心3×3有效细格，累加原全窗口概率；不局部重新归一化。竞争峰沿用主峰3×3之外有效局部峰/主峰≥0.5，只作事后解释。不同读出、阈值、热图温度或评价子集均未扫描。完整分位数在validation_distributions.json。','',
            '## 6. 训练来源固定256对前后，检查迁移','',
            '| 版本 | 坐标损失 | KL | 窗口内平均误差(px) | 真值邻域质量 | 最大峰均距(px) | 归一化熵 |','|---|---:|---:|---:|---:|---:|---:|']
    for g,v in train.items():lines.append(f"| {names[g]} | {v['coordinate_loss']:.5f} | {v['KL']:.5f} | {v['mean_error_px']:.5f} | {v['truth3x3_mass']:.5f} | {v['peak_error_px']:.5f} | {v['normalized_entropy']:.5f} |")
    lines+=['','固定256对全部来自训练集，样本、仿射与候选不变，正式训练可能再次见过这些影像；不是训练外泛化集。训练损失按每图平均，表中定位/概率质量按对应池化，两者权重不相同，不可混用。训练流在线扰动；training_epochs.csv的四轮均值不能当同一固定样本损失曲线，固定256对前后才是相同样本/矩阵的检查。','',
            '当前实际表现并非“训练集定位大幅改善、只在验证域失效”：固定训练256对实验组KL从0.98977降至0.97599，定位均值却仅从3.34364到3.34180px，真值邻域质量从0.28259降至0.27567，熵从0.91604升至0.92702。相比坐标对照，实验组定位也略差。KL下降不能等价为正确位置响应更可靠，当前设置主要改变了分布形态，没有达到研究目的。','',
            '在主要5px标准下，实验组相对坐标对照救回23对、损失36对，净减少13对（-1.366个百分点）；3px净增4对，属于不同阈值下的取舍。P90略降不能抵消主指标退化。本轮不宣布有益，也不直接归因于网络容量或泛化：应先保留这些证据，检查目标分布、坐标项张力及只开放513参数的优化范围，再决定下一项实验。','',
            '## 7. 验收与后续界限','',
            '软标签在有限有效窗口边界被截断再归一化，其离散均值不保证正好等于连续名义真值，可能与原坐标项局部冲突；σ也未用独立配准残差校准。因此本轮只检验这一固定分布监督，不将其解释为无偏真实概率。没有用验证集扫描宽度或改权重来抵消这一限制。','',
            '新增6项针对测试及全仓库167项回归测试通过（4条现有依赖弃用警告）。原结构和在线接口不变，主干及BN冻结哈希一致，样本增强流共享，热图可训练513参数梯度有限；正常推理调用原LocalCorrelation，无标签/GT输入。原T05回归、全952候选/窗口/过滤/分数一致、独立探针及配对RANSAC均通过评价断言。final_verification.json另从私有输出重算三组拟合和探针，并独立重算四轮训练流。','',
            decision,'',
            '若训练改善而验证无收益，应优先核查泛化和名义配准残差，不立刻堆注意力；若仅质量/KL改善却SR无收益，也不能宣布配准机制有效。当前只检验一个软标签宽度、一个KL权重和局部513参数范围，不能把阴性结果推广为所有热图监督都无效。','',
            '本轮没有新增种子、未运行测试集，也未测真值辅助缓存耗时或宣称整网加速。952验证已多轮用于开发，单种子正差也不代表稳定泛化；只有固定机制值得继续时再补配对种子，最终固定配置用未参与选择测试集检验。','',
            '[训练曲线](training_curves.png) · [同集合定位和概率质量分布](validation_distributions.png)','']
    (out/'实验报告.md').write_text('\n'.join(lines))
    atomic_json(out/'decision.json',dict(promising_on_all_three_prespecified_dimensions=promising,SR5_improved=sr_gain,localization_improved=local_gain,truth_mass_improved=mass_gain,
        message=decision,no_new_training_or_test_launched_by_report=True))
    steps=list(csv.DictReader((out/'training_steps.csv').open()));fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for group in p['groups']:
        rs=[x for x in steps if x['group']==group]
        for ax,key in zip(axes,['coordinate_loss','KL','total']):
            x=[float(rs[min(i+49,len(rs)-1)]['step']) for i in range(0,len(rs),100)]
            y=[np.mean([float(r[key]) for r in rs[i:i+100]]) for i in range(0,len(rs),100)]
            ax.plot(x,y,label=group);ax.set_xlabel('paired update');ax.set_ylabel(key);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('Four epochs, online training: 100-update means, not fixed-example curves')
    fig.savefig(out/'training_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    private=Path(p['run'])/'validation_predictions';errors={g:[] for g in s};masses={g:[] for g in s}
    for file in sorted(private.glob('*.npz')):
        c=np.load(file);hit=c['hit']
        for group in s:errors[group].extend(c[group+'_error'][hit].tolist());masses[group].extend(c[group+'_truth_mass'][hit].tolist())
    for g in s:
        e=np.sort(errors[g]);mass=np.sort(masses[g]);y=np.arange(1,len(e)+1)/len(e)
        axes[0].plot(e,y,label=g);axes[1].plot(mass,y,label=g)
    axes[0].set_xlim(0,16);axes[0].set_xlabel('Correspondence error (original px)');axes[1].set_xlabel('Original probability mass near nominal GT')
    for ax in axes:ax.set_ylabel('Cumulative fraction');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same 45,974 actual-support correspondences, correlated within 952 pairs');fig.savefig(out/'validation_distributions.png',dpi=160);plt.close(fig)
    print(decision)


if __name__=='__main__':main()
