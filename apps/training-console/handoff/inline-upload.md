# 轨迹内联上传：最终对接约定（v1.3，2026-10-26）

**部署状态：2026-10-26 已部署到网关实际发布目录，公网两种格式预检验证通过。**

看板可直接向 `https://82.157.24.47/api/integrations/v1/actions/{action_id}/training-preview` 提交文件，无需让训练平台反向访问办公室内网。Bearer 鉴权、默认配置、preview_id 提交、训练、产物交付与回执流程不变。

## 1. 消除原提案的歧义

原说明的整体目标清楚，按以下规则落地：

1. **不是严格互斥二选一**：至少有一个来源；存在 `data_base64` 字段时只走内联，完全忽略 download_url，包括不解析、不校验、不下载该 URL。
2. data_base64=null、空字符串、非字符串、非法 base64、大小或摘要错误，均返回 422，**不回退 URL**。仅在 data_base64 字段完全不存在时使用下载方式。
3. 内联上限在**服务端强制**执行：原始文件 1 字节～16 MiB（含边界），不是 base64 字符数；编码最大 22,369,624 字符。整个 JSON 请求仍不超过 32 MiB。下载方式原始文件上限仍为 256 MiB。
4. `sha256` 为解码后原始文件的 SHA256（64 位小写十六进制），`size_bytes` 为原始字节数，不能对 base64 文本计算。必须使用标准 base64，无换行、空白或 data: URI 前缀。
5. 两种既有格式均支持内联：`keyframe_studio_npz_v1` 和 `rl_infra_motion_bundle_zip_v1`，不新增轨迹格式。NPZ 安全检查、Go2/50Hz/单次轨迹及模板检查不放宽。
6. 校验、转换或预览保存失败时清理本次临时输入目录；成功预览保留冻结输入供后续训练使用。
7. 内联不使用轨迹下载白名单；URL 方式仍检查 allowed_asset_hosts。网页 allowed_hosts 是另一项配置，不能将 localhost 在网页白名单中理解成允许下载 localhost。
8. 真实部署使用独立发布目录；仅拉 Git 或重启但没有切换到含改动的发布目录，不代表功能已上线。worker 无需更改，因为它仍接收网关转换后的冻结 bundle。

## 2. 请求示例

```json
{
  "display_name": "动作示例",
  "trajectory_revision": "immutable_revision_001",
  "template_id": "mimic_action_delivery_v1",
  "trajectory": {
    "format": "keyframe_studio_npz_v1",
    "sha256": "<原始文件SHA256，64位小写hex>",
    "size_bytes": 83822,
    "data_base64": "<标准base64编码的原始NPZ>"
  }
}
```

以上为字段说明，不是可直接训练的数据；请用真实文件生成请求：

```bash
export TRAINING_BASE_URL='https://82.157.24.47'
python3 examples/make_inline_request.py examples/fixtures/keyframe-studio.npz \
  --revision inline_fixture_v1 > inline-request.json
python3 examples/client.py preview inline_fixture_action inline-request.json > preview.json
```

工具不读取 Token，不上传文件，不启动训练。预检命令需从环境注入 TRAINING_INTEGRATION_TOKEN；预检成功后展示默认配置，用户确认再使用原 submit 命令，使用固定幂等键防止重复训练。

等价调用：

```bash
curl --fail-with-body --silent --show-error \
  -X POST "$TRAINING_BASE_URL/api/integrations/v1/actions/inline_fixture_action/training-preview" \
  -H "Authorization: Bearer $TRAINING_INTEGRATION_TOKEN" \
  -H 'Content-Type: application/json' \
  --data-binary @inline-request.json
```

正确响应仍为 201，compatible=true，包含 preview_id、冻结配置及摘要；没有新增任务或默认训练参数覆盖。

## 3. 错误与联调

- 非法 base64：422 / ASSET_SOURCE_REJECTED。
- 来源缺失、类型、大小、摘要或内联预算错误：422 / INVALID_INPUT，fields 指向对应字段。
- NPZ/ZIP 不安全或转换失败：422，返回既有格式校验/转换错误。
- 整体 JSON 超过 32 MiB：413 / CLIP_TOO_LARGE，沿用现有请求体错误码。
- 同动作同轨迹版本变更内容：409 / TRAJECTORY_REVISION_CONFLICT；换新版本，不复用旧 revision。

对方设置页选“内联上传”，先做体检和预检，再提交训练。看板 mock 的全链路测试不等于真实训练平台已完成训练交付验收；真实预检与提交、导入回执需分别确认。接口鉴权仍然存在，401 只代表网络已通但凭据未通过。
