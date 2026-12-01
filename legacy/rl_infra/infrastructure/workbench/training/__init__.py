"""本地训练看板：多服务器、分页分栏的网页/终端监控（只读 `metrics.jsonl`）。

模块划分：`config` 读本地看板配置、`sources` 增量取数（本地或 SSH）、
`series` 解析曲线并按日志分组选指标、`render` 出页面、`server` 提供 HTTP 服务。
"""
