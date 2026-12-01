"""网页工作台：一个页面挂多个功能模块（训练看板、轨迹浏览器…），方便继续扩展。

- `rl_infra/infrastructure/workbench/app.py`：壳（导航、路由、静态片段）
- `rl_infra/infrastructure/workbench/modules/`：各功能模块；加新功能 = 加一个文件 + 在 `modules.BUILTIN` 登记
"""
