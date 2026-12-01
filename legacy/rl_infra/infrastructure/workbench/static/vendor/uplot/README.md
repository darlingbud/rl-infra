# uPlot（vendored）

训练看板的曲线用它渲染：每 10 秒刷新、几十张小图、多机叠加的场景下，
当前副本为 v1.6.32，保留原许可证。**没有 CDN 依赖**：文件就在本目录，离线/内网也能看。

| 文件 | 说明 | sha256（前 16 位） |
| --- | --- | --- |
| `uPlot.iife.min.js` | 主库，`window.uPlot` | `19c8d4c6ad88929a` |
| `uPlot.min.css` | 默认样式 | `df630c6a8d6f8eea` |
| `LICENSE` | MIT（leeoniya/uPlot） | — |

- 版本：**v1.6.32**
- 来源：`https://unpkg.com/uplot@1.6.32/dist/{uPlot.iife.min.js,uPlot.min.css}`

## 升级步骤

```bash
V=<新版本>
cd rl_infra/infrastructure/workbench/static/vendor/uplot
curl -sSL -o uPlot.iife.min.js "https://unpkg.com/uplot@$V/dist/uPlot.iife.min.js"
curl -sSL -o uPlot.min.css    "https://unpkg.com/uplot@$V/dist/uPlot.min.css"
curl -sSL -o LICENSE          "https://unpkg.com/uplot@$V/LICENSE"
sha256sum uPlot.iife.min.js uPlot.min.css   # 更新本文档里的校验值
```

升级后确认看板页面仍能出图（`bash scripts/webapp.sh serve`），并跑 `tests/workbench`。
