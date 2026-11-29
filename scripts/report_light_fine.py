"""Objective tables for the frozen three-group fine matcher experiment."""
import csv,json
from pathlib import Path
import numpy as np
from sglm.experiment_io import write_csv
from sglm.t03.runner import atomic_json


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=json.loads(Path('configs/light_fine_v1.json').read_text());out=Path(p['report']);run=Path(p['run'])
    ev=json.loads((out/'evaluation_acceptance.json').read_text());ver=json.loads((out/'final_verification.json').read_text());assert ev['passed'] and ver['passed']
    env=json.loads((out/'training_environment.json').read_text());training=json.loads((out/'training_acceptance.json').read_text());arch=json.loads((out/'actual_architecture.json').read_text())
    labels={'T05':'原T05 K256','original':'原精匹配同预算续训','adapter_A':'双模态适配＋A读出','complete':'完整轻量精匹配器'}
    distributions=json.loads((out/'validation_distributions.json').read_text())
    timings=[];paired=[];reference_counts=None;all_raw=[]
    for stage,groups in [('baseline',['original']),('trained',p['groups'])]:
        for group in groups:
            rows=[];summaries=[]
            for rd in range(1,4):
                summaries.append(json.loads((out/f'{stage}_{group}_round{rd}.json').read_text()))
                rows.extend(list(csv.DictReader((out/f'{stage}_{group}_round{rd}.csv').open())))
            assert all(x['input_hashes']==summaries[0]['input_hashes'] for x in summaries)
            counts={int(row['pair_index']):(int(row['refinements']),int(row['matches'])) for row in rows}
            if reference_counts is None:reference_counts=counts
            else:assert counts==reference_counts,'Timing correspondence budgets changed'
            all_raw.extend([dict(row,comparison_group='T05' if stage=='baseline' else group) for row in rows])
            med=float(np.median([float(r['latency_ms']) for r in rows]));peak=max(float(r['peak_allocated_MiB']) for r in rows)
            timings.append(dict(group='T05' if stage=='baseline' else group,stage=stage,median_ms=med,peak_allocated_MiB=peak,
                                 round_medians_ms=[s['median_ms'] for s in summaries],parameters=summaries[0]['parameters'],local_parameters=summaries[0]['local_parameters']))
            for idx in sorted(set(int(r['pair_index']) for r in rows)):
                paired.append(dict(group='T05' if stage=='baseline' else group,pair_index=idx,median_ms=float(np.median([float(r['latency_ms']) for r in rows if int(r['pair_index'])==idx]))))
    all_hashes=[json.loads((out/f"{t['stage']}_{'original' if t['group']=='T05' else t['group']}_round1.json").read_text())['input_hashes'] for t in timings]
    assert all(x==all_hashes[0] for x in all_hashes)
    previous=json.loads(Path('reports/fhreg_result_audit_v1/T05_Full_timing_round1.json').read_text())['sameCPUinput_hashes']
    assert {x['pair_id']:x['sha256'] for x in all_hashes[0]}=={x['pair_id']:x['CPU_input_sha256'] for x in previous}
    accuracy={r['group']:r for r in ev['summaries']};table=[]
    for t in timings:
        a=accuracy[t['group']];table.append(dict(**t,SR3=a['success_rate@3px'],SR5=a['success_rate@5px'],RMSE_median_px=a['solved_median_rmse_px'],RMSE_P90_px=a['probe_RMSE_P90_px'],
            failures5=a['failures5'],solver_failures=a['failed_pairs'],inside_mean_error_px=a['inside_mean_error_px'],
            latency_within_budget=t['median_ms']<=15,memory_within_budget=t['peak_allocated_MiB']<=128,SR5_target_reached=a['success_rate@5px']>=.6))
    write_csv(out/'accuracy_cost.csv',table);write_csv(out/'timing_pair_medians.csv',paired)
    differences=[]
    for index in sorted(reference_counts):
        row=dict(pair_index=index)
        for g in ['T05',*p['groups']]:row[g+'_median_ms']=next(t['median_ms'] for t in paired if t['pair_index']==index and t['group']==g)
        row['adapter_minus_original_ms']=row['adapter_A_median_ms']-row['original_median_ms']
        row['complete_minus_original_ms']=row['complete_median_ms']-row['original_median_ms']
        row['complete_minus_adapter_ms']=row['complete_median_ms']-row['adapter_A_median_ms'];differences.append(row)
    write_csv(out/'timing_paired_differences.csv',differences)
    lines=['# 轻量精匹配器：三组同预算训练与精度—成本结果','',
        '本轮完成完整轻量精匹配器、开关控制的三组对照、坐标/掩码/梯度/候选检查、未训练资源测量、三组4轮训练、全952对评价及统一测速。','',
        '在完整匹配流程中的位置：冻结编码器与K256粗匹配 → 本轮局部精匹配 → 原过滤 → 原完整仿射RANSAC → 独立探针评价。源坐标、粗候选ID/顺序、窗口、置信度、阈值和RANSAC不变，改变目标坐标的预测。','',
        '## 实际结构与三组对照','',
        '| 组别 | 总参数 | 可训练局部参数 | 定位结构 |','|---|---:|---:|---|']
    descriptions={'original':'原共享投影与温度、孤立源点/7×7目标相关、A期望','adapter_A':'光学/SAR独立残差MLP适配、原相关及A期望','complete':'独立适配＋源3×3上下文＋可训练局部代价＋离散目标选择＋每轴≤1px连续残差'}
    for g in p['groups']:lines.append(f"| {labels[g]} | {arch[g]['parameters']:,} | {arch[g]['local_parameters']:,} | {descriptions[g]} |")
    lines+=['','完整版本光学源邻域仅提供上下文，不更新源坐标；SAR仍只搜索原7×7细格，步长2px。两种模态分别使用16→16→16残差MLP。源3×3的16维特征与9位有效mask拼接后153→32→32；局部代价使用q、k、逐元素乘积及绝对差的128维输入，经32维隐层输出残差得分，叠加原归一化点积/温度。','',
        '完整版本选择最大得分位置，训练和推理均是硬位置前向；训练时只用softmax直通梯度，不把真值注入选择。选中位置的32维代价特征输出9个局部残差权重，仅在该位置原窗口内有效3×3邻居归一化，取邻居位移期望的一半；每轴残差≤1原图像素，不扩窗。不是前轮只切换现成热图的读出实验：适配、源上下文、代价和残差均参与训练。','',
        '适配器输出初始化为零残差，adapter_A初始A读出与原T05在有效候选上逐位一致；完整版本初始使用硬位置，故不要求其初始预测等同A。完整模块不包含可靠性过滤、多轮迭代、语义或动态预算。实际逐层结构和参数形状在actual_architecture.json。','',
        '## 训练与检查','',
        '三组同原T05第18轮初始化、7912对去重训练、共享样本与在线仿射流，batch4、AdamW lr2e-4、weight_decay1e-4、clip5、BF16，无scheduler；各4轮=7912更新，只评价固定最后第4轮。所有编码器/粗分支/BN冻结，只训练各自完整local模块。','',
        '仅使用0.2×原图像素xy的SmoothL1，每图先平均对应及xy，再按batch平均；三个版本使用同一批原候选中、名义真值位于原有效采样支持且影像有效的监督，不夹窗外真值，不用GT窗口，不叠加KL/排序/可靠性损失。此处统一实际支持口径，与历史±6px矩形监督的实验分开，不能混用历史微调结果。名义仿射监督继承原始配准残差，不等于物理地物精确GT。','',
        '执行训练代码版本：'+training['git_revision']+'；源T05 SHA256：'+p['checkpoint_sha256']+'。三组配对训练墙钟合计'+f"{training['wall_seconds']/60:.2f}"+'分钟，不是单个模型推理耗时。逐步损失、四轮增强流SHA和梯度在training_steps.csv、training_epochs.csv、gradient_audit.csv。','',
        '新增7项测试覆盖恒等适配、人工已知峰值x/y与像素单位、坐标/真实有效支持、非矩形掩码、硬前向一致与梯度、全无效/空窗口、源坐标不变；真实24对检查通过。全仓库174项回归测试通过，4条现有依赖弃用警告。独立重放952对四组RANSAC和探针，重算四轮训练流；候选/分数/掩码与原缓存逐项一致。','',
        '## 未训练资源检查','',
        '| 版本 | 首轮端到端中位(ms) | 峰值allocated(MiB) |','|---|---:|---:|']
    for g in p['groups']:
        t=json.loads((out/f'initial_{g}_round1.json').read_text());lines.append(f"| {labels[g]} | {t['median_ms']:.3f} | {t['peak_allocated_MiB']:.2f} |")
    lines+=['','该首轮测量用于开训资源门槛；完整版本位于15ms/128MiB内后才启动训练。下面最终表使用三轮正式统一测量，不混用这次首轮数字。','',
        '## 同952对精度与单卡成本','',
        '| 版本 | SR@3px | SR@5px | 探针RMSE中位/P90(px) | 未达5px / 求解失败 | 中位延迟(ms) | 峰值allocated(MiB) |','|---|---:|---:|---:|---:|---:|---:|']
    for t in table:lines.append(f"| {labels[t['group']]} | {t['SR3']*100:.2f}% | {t['SR5']*100:.2f}% | {t['RMSE_median_px']:.3f} / {t['RMSE_P90_px']:.3f} | {t['failures5']} / {t['solver_failures']} | {t['median_ms']:.3f} | {t['peak_allocated_MiB']:.2f} |")
    lines+=['','全部SR保留952分母，求解失败计失败；RMSE中位/P90统计全部成功求解对，不只统计SR成功子集。原T05 K256本轮精确回归。','',
        '测速沿用相同24对、预热3次、每轮每对5次、3轮；原T05重测并纳入同表。单张空闲RTX5090，每组每轮新进程，只加载一个模型；无hook、无特征缓存、CUDA前后同步。边界为CPU常驻uint8影像和mask，经H2D/归一化、完整编码/匹配/精化、坐标D2H及原仿射RANSAC，不含磁盘I/O或GT。峰值为PyTorch allocated，reserved另存原始表。所有方法CPU输入哈希和对应预算一致，24对输入哈希也与最近FHReg/T05统一测速一致；此处重测的是K256，不混用旧Full成本。逐影像对中位耗时差在timing_paired_differences.csv。','',
        '首遍3轮计时与固定热图例图的Matplotlib导出有短暂CPU重叠，原记录完整保留私有timing_pass_with_plot_export；图表导出结束后按同一顺序、同一协议重新完成全部3轮，本表只使用后一次完整测量，不按耗时挑选轮次。原因存timing_remeasurement_reason.json。','',
        '| 实验对照 | 阈值 | 失败→成功 | 成功→失败 | 仍失败 | 仍成功 | 净变化 |','|---|---:|---:|---:|---:|---:|---:|']
    for c in ev['paired_changes']:lines.append(f"| {c['experiment']} vs {c['control']} | {c['threshold_px']}px | {c['failure_to_success']} | {c['success_to_failure']} | {c['both_failure']} | {c['both_success']} | {100*c['delta_SR']:+.3f}个百分点 |")
    lines+=['','## 相同45,974条窗口命中对应的定位','',
        '| 版本 | 均值/中位/P90(px) | 最大峰<3px | 真值附近原概率质量 | 归一化熵 | 竞争峰比例 |','|---|---:|---:|---:|---:|---:|']
    for group,a in accuracy.items():lines.append(f"| {labels[group]} | {a['inside_mean_error_px']:.3f} / {a['inside_median_error_px']:.3f} / {a['inside_P90_error_px']:.3f} | {a['inside_peak_within3px']*100:.2f}% | {a['inside_truth3x3_mass']:.4f} | {distributions[group]['entropy']['mean']:.4f} | {a['inside_competing_fraction']*100:.2f}% |")
    lines+=['','真值附近质量仍为最近原有效细格周围3×3原全窗口概率之和，只作事后解释；竞争峰沿用主峰3×3外有效局部峰/主峰≥0.5，均不用于选择或过滤。热图诊断、逐点目标与误差保留私有runs，逐对评价公开在per_pair.csv。固定六对/每对第一条拟合对应的热图例图存私有examples，清单为visualization_manifest.json，不按效果挑例。','',
        '## 预算记录与实验边界','',
        '| 版本 | SR@5达到60% | 中位≤15ms | allocated≤128MiB |','|---|---|---|---|']
    for t in table:lines.append(f"| {labels[t['group']]} | {'是' if t['SR5_target_reached'] else '否'} | {'是' if t['latency_within_budget'] else '否'} | {'是' if t['memory_within_budget'] else '否'} |")
    lines+=['','60%为本阶段精度目标，65.44%为既有FHReg长期参照；没有把它们描述为已达成绩。未因FHReg延迟放宽15ms预算，也未把旧53.90MiB作为硬上限。预算判断只基于本轮实际测量。','',
        f"完整版本残差每轴实测最大{ver['complete_max_residual_axis_px']:.6f}px；原有效采样凸包外输出数（1e-5px数值容差）为{ver['complete_outputs_outside_original_convex_support_tolerance1e5']}。BF16有限精度与理想连续支持的差别单独记录，不扩大窗口。",'',
        '本轮为一个固定训练种子、固定4轮预算，尚未做稳定性种子复核或未参与选型的测试集。952验证已多轮用于开发，不能当独立最终测试。当前仅陈述该固定协议下的精度、成本和配对变化，不据单种子结果推断长期效果。','',
        '[训练曲线](training_curves.png) · [定位误差分布](localization_CDF.png) · [实际层结构](actual_architecture.json)','']
    (out/'实验报告.md').write_text('\n'.join(lines))
    atomic_json(out/'budget_results.json',dict(targets=p['budget'],results=table,no_test=True))
    steps=list(csv.DictReader((out/'training_steps.csv').open()));fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    for group in p['groups']:
        rows=[r for r in steps if r['group']==group];x=[float(rows[min(i+49,len(rows)-1)]['step']) for i in range(0,len(rows),100)];y=[np.mean([float(r['loss']) for r in rows[i:i+100]]) for i in range(0,len(rows),100)]
        ax.plot(x,y,label=group)
    ax.set(xlabel='paired update',ylabel='coordinate SmoothL1 (original px)',title='Same online sample stream, 100-update means');ax.grid(alpha=.2);ax.legend();fig.savefig(out/'training_curves.png',dpi=160);plt.close(fig)
    values={g:[] for g in accuracy}
    for path in sorted((run/'validation_predictions').glob('*.npz')):
        c=np.load(path)
        for g in values:values[g].extend(c[g+'_error'][c['hit']].tolist())
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    for g,v in values.items():v=np.sort(v);ax.plot(v,np.arange(1,len(v)+1)/len(v),label=g)
    ax.set(xlim=(0,16),xlabel='Correspondence error (original px)',ylabel='Cumulative fraction',title='Same 45,974 actual-support correspondences, correlated within 952 pairs');ax.grid(alpha=.2);ax.legend();fig.savefig(out/'localization_CDF.png',dpi=160);plt.close(fig)
    print(json.dumps(table,indent=2))


if __name__=='__main__':main()
