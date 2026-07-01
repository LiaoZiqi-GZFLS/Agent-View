Agent-Controller 自包含包
==========================

1. 解压 zip 到任意目录（路径不要含中文或空格）。
2. 首次运行：双击 agent-controller.cmd
   - 会自动执行 conda-unpack（只跑一次，落标记文件 env\.unpacked）。
   - 会复制 .env.example -> .env；请编辑 .env 填入 LLM_API_KEY。
3. 再次双击 agent-controller.cmd 即可使用：
      agent-controller "打开计算器，计算 1+1"
      agent-controller chat
4. GPU 全量包如需本地视觉模型：
   - 先运行 start-vision.cmd（后台起 :8000 UI-TARS 和 :8001 Kimi-VL）。
   - 确认 .env 中 VISION_BASE_URL / GROUNDING_UITARS_BASE_URL 指向 localhost。
5. 如需 Florence-2 图标描述，确保 env-caption/ 目录存在并设置 OMNIPARSER_ENABLE_CAPTION=true。

注意：
- 不要把真实密钥的 .env 打包进分发产物；随包只有 .env.example。
- 搜索类工具（duckduckgo/open_websearch）需要目标机联网。

Offline use of bundled MCP servers
----------------------------------
The bundle pre-warms the npm cache for the pinned versions of the external
MCP servers (open-websearch and firecrawl-mcp). At runtime the manager uses
"npx --prefer-offline -y <pkg>@<version>" so it will use the warmed cache
when possible. If a transitive dependency or npm metadata is not present in
the cache, npx may fall back to the network; fully air-gapped targets should
smoke-test the bundle before deployment.
