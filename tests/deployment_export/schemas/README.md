# Runtime contract snapshots

测试快照来自 lowlevel-runtime 提交 5ed1958a7bf02a6e29ab574321bd70806ff937a3 的
contracts/schema/motion.schema.json 和 runtime.schema.json，保持原文件字节。
分别对应 motion.v3 / runtime.v2，包格式为 package.v4。

这是历史快照：上游 1f44641 已不提供 JSON Schema，新增的 motion.reference 与帧号绑定
不在该快照内。目前仅用它回归未改变的站立包；普通动作通过实际资产、声明默认值与绑定
一致性回归，并单独使用新版 native 加载器验收。不要把历史 Schema 当作当前协议源。
JSON Schema 检查不代替 C++ 加载、训练数值一致性或实机验收。
