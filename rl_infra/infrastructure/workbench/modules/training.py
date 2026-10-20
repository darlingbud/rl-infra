"""训练看板模块：多服务器、多 run 的分页/分栏监控（数据层在 `rl_infra.infrastructure.workbench.training`）。

页面逻辑放在 `rl_infra.infrastructure.workbench.training.render`（样式 + ES 模块脚本 + 片段），
这里只做三件事：把看板配置读进来、提供 `/api/training/state` 与 `/api/training/refresh`、
按 `refresh_seconds` 在后台增量取数。
"""
import json
import threading
from pathlib import Path

from rl_infra.infrastructure.workbench.training import render
from rl_infra.infrastructure.workbench.training.config import load_dashboard
from rl_infra.infrastructure.workbench.training.state import DashboardState


class TrainingModule:
    slug = 'training'
    title = '训练看板'
    nav_label = '训练'

    def __init__(self, root, options=None):
        options = options or {}
        config_path = options.get('dashboard_config')
        self.config = load_dashboard(root, path=Path(config_path) if config_path else None)
        self.state = DashboardState(self.config)
        self._lock = threading.Lock()
        self._worker = None

    # ---- 片段、样式与前端脚本 ----
    def html(self):
        return render.fragment()

    def css(self):
        return render.css()

    def js(self):
        return render.SCRIPT

    # ---- 接口 ----
    def api_get(self, path, query):
        if path in ('', '/', '/state'):
            self._ensure_worker()
            # 首屏绝不能被远端 SSH 阻塞：立即用本地增量缓存组装页面，后台线程负责刷新。
            # RunSource 以完整对象赋值更新 last，payload 即使恰逢刷新也只会看到新旧来源混合的
            # 一个可用快照，下个轮询周期自然收敛，不值得为强一致性卡住整个网页几十秒。
            payload = self.state.payload()
            # allow_nan=False：状态里绝不允许出现 NaN/Infinity（前端绘图要有限值），
            # 真出现了就在这里报错，而不是把一个 NaN 悄悄发到浏览器。
            return 200, 'application/json; charset=utf-8', json.dumps(
                payload, ensure_ascii=False, allow_nan=False)
        return 404, 'application/json; charset=utf-8', '{"error":"not found"}'

    def api_post(self, path, query):
        if path in ('/refresh', '/refresh/'):
            threading.Thread(target=self._refresh_now, daemon=True).start()
            return 202, 'application/json; charset=utf-8', '{"status":"refreshing"}'
        return 404, 'application/json; charset=utf-8', '{"error":"not found"}'

    def _refresh_now(self):
        with self._lock:
            self.state.refresh()

    def _ensure_worker(self):
        """后台按 refresh_seconds 增量取数（首次访问时启动，只启一次）。"""
        if self._worker is not None:
            return
        interval = max(1, int(self.config['refresh_seconds']))

        def loop():
            while True:
                try:
                    self._refresh_now()
                except Exception:
                    pass        # 单次失败不影响下一次；错误信息已挂在各栏状态上
                threading.Event().wait(interval)

        self._worker = threading.Thread(target=loop, daemon=True, name='training-refresh')
        self._worker.start()
