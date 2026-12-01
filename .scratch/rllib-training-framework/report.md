# Hydra → RLlib 配置适配器工作报告

Status: ready-for-human

## 本次范围

- 新增独立的 Hydra PPO 配置树与结构化配置解析入口。
- 新增按环境、模型、采集、学习、资源分组的 PPOConfig builders。
- 区分 RLlib 资源请求和 CLI 运行/保存预算。
- 对 `supermimic` 显式拒绝；未创建环境、Algorithm 或远程组件。
- 添加简短使用文档。

## 未做 / 限制

- 按最新要求未新增测试、未运行验证、未安装依赖，也未做进一步的上游源码核对。
- 配置字段与 RLlib 2.60.1 的逐项签名兼容性尚未验证；详见文档中的 TODO。
- 环境注册、训练 CLI、运行预算执行、SuperMimic 和真实训练闭环均不在本次实现范围。
