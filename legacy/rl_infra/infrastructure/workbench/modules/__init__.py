"""内置模块登记表。

**加一个新功能**：在本目录加 `xxx.py`，实现模块接口（`slug` / `title` / `nav_label`
/ `html()` / `js()` / `api_get` / `api_post`，可选 `media` / `unmount`），
然后把它登记到下面的 `_REGISTRY`，并在 `configs/infrastructure/webapp.yaml` 的 `pages` 里放行。
壳与其它模块都不用改。

模块**按需导入**：只放行哪个就只导入哪个，所以某个模块的依赖（例如训练页需要 PyYAML）
缺失时不会影响别的模块——轨迹页在只有标准库的 python3 上也能跑。
"""
import importlib

_REGISTRY = {
    'training': ('rl_infra.infrastructure.workbench.modules.training', 'TrainingModule'),
    'tensorboard': ('rl_infra.infrastructure.workbench.modules.tensorboard', 'TensorBoardModule'),
    'motions': ('rl_infra.infrastructure.workbench.modules.motions', 'MotionsModule'),
}


def slugs():
    """全部已登记模块的 slug，按登记顺序。"""
    return list(_REGISTRY)


def load(slug):
    """按 slug 导入并返回模块类；未登记或导入失败时抛 ValueError（消息里带原因）。"""
    if slug not in _REGISTRY:
        raise ValueError(f'未知模块 {slug!r}；已登记: {slugs()}')
    module_name, class_name = _REGISTRY[slug]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:                  # 例如缺 PyYAML
        raise ValueError(f'模块 {slug} 加载失败（依赖缺失？）: {exc}') from exc
    return getattr(module, class_name)
