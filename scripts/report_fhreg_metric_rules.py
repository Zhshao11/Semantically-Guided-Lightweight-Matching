"""Objective tables, keeping paper formulas, release scores and probes separate."""
import csv,json
from pathlib import Path


def main():
    p=json.loads(Path('configs/fhreg_metric_recheck_v1.json').read_text());out=Path(p['output'])
    a=json.loads((out/'acceptance.json').read_text());assert a['passed']
    labels={'T05':'原T05 K256','original':'原精匹配同预算续训','adapter_A':'双模态适配＋A','complete':'完整轻量精匹配器'}
    s={(r['group'],r['stage']):r for r in a['summaries']};fsc='official_FSC_affine3';old='original_affine_RANSAC_inliers'
    lines=['# FHReg评价规则用于我们的方法：固定952对离线重算','',
           '本轮完成论文/发布脚本口径说明、指标实现、原预测缓存重用、作者原FSC处理、四版本全部952对统计和一致性核对。没有训练、重新推理、更换数据/仿射或读取测试集。','',
           '在完整匹配流程中的位置：原编码/粗匹配/精化输出已固定 → 复用原RANSAC输出或使用作者FSC → 本轮对应指标与独立探针评价。改变的是后处理及评价口径，不是匹配网络能力。','',
           '完整规则见[FHReg论文与官方评价规则](../../docs/FHREG_EVALUATION_RULES_zh.md)。论文式17规定5px阈值但未完全明示逐对registration error计算；发布zero-shot脚本实际用GT筛<3px后RMSE<3。本报告不会将脚本SR命名为“精确复现论文SR@5”。','',
           '## 1. 官方zero-shot发布代码口径：原FSC＋GT筛点统计','',
           '| 我们的方法版本 | 脚本SR（<3px） | 成功对数/952 | 平均NCM | Recall | Precision | 脚本平均RMSE(px) |','|---|---:|---:|---:|---:|---:|---:|']
    for g in p['groups']:
        r=s[g,fsc];lines.append(f"| {labels[g]} | {r['released_SR3']*100:.2f}% | {r['released_success_count']}/952 | {r['released_NCM_mean']:.2f} | {r['released_recall_macro']*100:.2f}% | {r['released_precision_macro']*100:.2f}% | {r['released_RMSE_mean_px']:.3f} |")
    lines+=['','该表逐行执行官方zero_shot_msaw_os.py的指标逻辑：FSC affine阈值3、内部seed0/2000次迭代；GT筛E<3、目标坐标去重，至少3个保留点才计算其RMSE，否则赋5；最终以RMSE<3计SR，各图比率/RMSE按952算术平均。四版本均无FSC失败，失败处理代码和测试仍保留。','',
           '该脚本SR在本轮全部影像上都与“FSC后至少有3个GT正确且目标去重对应”完全一致。它不等于预测变换在独立位置上的误差达标比例。GT筛点只用于计分，从未将GT筛点结果用于重估模型部署变换。','',
           '## 2. 相同FSC预测矩阵在独立探针上的结果','',
           '| 版本 | 独立探针SR@3 | 独立探针SR@5 | 探针RMSE中位/P90(px) | 求解失败 |','|---|---:|---:|---:|---:|']
    for g in p['groups']:
        r=s[g,fsc];lines.append(f"| {labels[g]} | {r['independent_probe_SR3']*100:.2f}% | {r['independent_probe_SR5']*100:.2f}% | {r['independent_probe_RMSE_median_px']:.3f} / {r['independent_probe_RMSE_P90_px']:.3f} | {r['independent_probe_solver_failures']} |")
    lines+=['','这些是FSC直接从预测对应估计的矩阵，之后在相同不参与拟合的16×16有效探针评价，GT不参与拟合。SR分母仍为952；RMSE中位/P90按全部成功求解对计算。','',
           '## 3. 只换指标、与同时换后处理的区别','',
           '| 版本 | 原RANSAC＋脚本SR | FSC＋脚本SR | 原RANSAC＋探针SR@5 | FSC＋探针SR@5 |','|---|---:|---:|---:|---:|']
    for g in p['groups']:
        x=s[g,old];y=s[g,fsc];lines.append(f"| {labels[g]} | {100*x['released_SR3']:.2f}% | {100*y['released_SR3']:.2f}% | {100*x['independent_probe_SR5']:.2f}% | {100*y['independent_probe_SR5']:.2f}% |")
    lines+=['','原RANSAC独立探针结果与历史全部逐对完全重现。以原T05 K256为例，只把原RANSAC内点按作者脚本计分，SR就从原探针51.68%变成脚本83.19%；再换原FSC，脚本SR为83.51%、独立探针SR@5为54.10%。前一差值来自评价定义，后一差值还包含后处理变化，不是训练带来的提升。','',
           '## 4. 论文式18–21的明确公式：同FSC输出对应','',
           '| 版本 | 式18平均NCM | 式19Recall（初始总点数解释） | 式20Precision | 式21全点截断池化RMSE(px) |','|---|---:|---:|---:|---:|']
    for g in p['groups']:
        r=s[g,fsc];lines.append(f"| {labels[g]} | {r['paper_eq18_NCM']:.2f} | {100*r['paper_eq19_recall_fraction']:.2f}% | {100*r['paper_eq20_precision_fraction']:.2f}% | {r['paper_eq21_clipped_pooled_RMSE_px']:.3f} |")
    lines+=['','式19这里遵循正文NIM为“初始匹配数”的字面解释：sum(NCM)/sum(NIM)。发布脚本Recall分母则为初始GT正确且目标去重的数量，并且逐图算比率后平均；不是这张表的同一个值。式21使用全部FSC输出点，误差先min(E,5)，跨图池化平方均值开根；发布脚本先GT筛点再对图RMSE平均。因此原T05的论文公式RMSE为3.385px、脚本RMSE为2.388px，两者都保留、不混列。','',
           '| 版本 | 全部初始点数 | FSC输出点数 | 输出中E<3点数 |','|---|---:|---:|---:|']
    for g in p['groups']:
        r=s[g,fsc];lines.append(f"| {labels[g]} | {r['raw_matches']} | {r['output_matches']} | {round(r['paper_eq18_NCM']*952)} |")
    lines+=['','## 5. 论文SR逐对误差未明示：只列有标签的实现假设','',
           '| 版本 | 假设以每对截断对应RMSE<5计SR | 补充：每对未截断对应RMSE<5 |','|---|---:|---:|']
    for g in p['groups']:
        r=s[g,fsc];lines.append(f"| {labels[g]} | {100*r['paper_SR5_clipped_correspondence_assumption']:.2f}% | {100*r['SR5_untruncated_correspondence_supplement']:.2f}% |")
    lines+=['','这两列不是已经确认的论文表6SR实现。尤其“截断后<5”可能只要求错误集合中掺有少量小于5的点，使约97%的影像对计成功；不能把这列当作本项目配准准确率。主交付只将阈值5及论文公式作为已确认事实，逐对SR实现假设明确标注。','',
           '## 6. 数据与训练边界','',
           '- 本轮为原256尺寸952对固定OS验证与原扰动。论文OS为662原对×2扰动=1324测试输入，清单和分母不同。',
           '- 我们T05曾在OS去重7912训练对上训练，另三组在相同训练来源微调；论文47.81%为GUSO训练→OS零样本，训练域不同。',
           '- 本轮扰动旋转±10°、尺度0.9–1.1、平移±16px及剪切±5°；论文旋转±30°、尺度0.5–2.0、平移±30，几何难度不同。',
           '- K256原始查询最多256个，四组同候选预算，无法输出FHReg每对上千个对应；NCM原始数也不构成同预算公平比较。',
           '- 因此83.51%不能写成超过论文47.81%；它只能称为“我们的固定952验证上、作者发布脚本口径的计分结果”。没有进行新的OS测试集评价或选模。','',
           '## 7. 验证与文件','',
           f"全部952对×4版本×2输出阶段保留。官方compute_rmse_and_inliers原函数体一致性核对{a['official_clean_function_parity_calls']:,}次通过；GT不进入FSC，原预测/ID/坐标哈希与缓存核对通过；原RANSAC独立探针逐对完全回归。离线CPU计算墙钟{a['wall_seconds']:.2f}秒，不是模型推理时延。",'',
           '新增6项测试验证坐标方向、严格3px边界、GT先筛点的SR含义、目标坐标去重、失败分母、池化与宏平均区别；全仓库180项测试通过，4条现有依赖弃用警告。final_verification.json独立重算8行汇总，核对所有952输入哈希及FSC输出是原预测点的未修改子集。','',
           '- summary.csv：4版本×2阶段的全部汇总。',
           '- per_pair.csv / pair_results.json：逐对指标、独立探针与FSC矩阵、失败原因。',
           '- freeze.json / prediction_manifest.json：规则、源码及输入预测的哈希。',
           '- runs/fhreg_metric_recheck_v1/FSC_outputs：私有逐对FSC坐标，不发布原热图或影像。','']
    (out/'结果说明.md').write_text('\n'.join(lines))
    print(out/'结果说明.md')


if __name__=='__main__':main()
