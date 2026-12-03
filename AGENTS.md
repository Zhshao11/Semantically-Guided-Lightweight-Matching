# 本项目后续实验规则

- 新方法、消融和外部参照默认使用 `docs/UNIFIED_REGISTRATION_EVALUATION_PROTOCOL_v1_zh.md` 与 `configs/unified_registration_evaluation_v1.json`，协议编号 `SGLM-REG-AFFINE-v1.0`；用户明确指定的独立实验另行登记。
- 开发验证沿用952对固定清单及仿射，主指标为独立探针SR@5、次指标SR@3；完整仿射公共RANSAC与失败分母不得临时修改。GT筛点后的论文脚本指标只放补充表。
- 新方法先填写 `reports/unified_evaluation_v1/method_registration_template.json` 的独立副本，再通过坐标、有效性、失败分母和模型eval检查。所有已知协议差异必须披露。
- 延迟及显存采用 `SGLM-E2E-CPU-v1.0` 的24对、独占5090、CPU输入至RANSAC完整边界。旧测速不能直接贴上本版标签；对照需按相同新配置重测。
- 冻结文件不原位改数值；修改评价定义则另开版本。保留历史结果，不覆盖或改称新协议结果。
- 测试不用于开发选型；最终评价先冻结候选与测试计划并核对历史暴露。OS没有人工语义GT，外部教师结果只能称软伪标签。
- 对用户报告按“完成的工作、在匹配链路中的位置、客观结果与限制”简述，不将诊断或资源目标写成已实现效果。
