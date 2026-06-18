# Agent-Controller

> 实习项目：构建多平台 AI Agent 自动化控制系统

## 项目目标

驱动 AI Agent 完成三类自动化任务：
- **知乎网页**：登录 → 写文章 → 生成配图 → 发布 → 搜索 → 评论 → 点赞/收藏
- **WPS 客户端**：打开 → 新建文档 → 写文章 → 样式设置 → 保存 → 导出 PDF
- **微信客户端**：打开 → 搜索服务号 → 关注 → 发送私信

核心优化方向：解决 **慢、错、贵、无进步** 四大问题。

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置

```bash
copy .env.example .env
# 编辑 .env 填入你的配置
```

### 3. 运行基线测试

```bash
python -m tests.baseline.zhihu_baseline
python -m tests.baseline.wps_baseline
python -m tests.baseline.wechat_baseline
```

## 项目结构

```
Agent-Controller/
├── src/
│   ├── core/           # 任务编排、状态机、配置
│   ├── adapters/       # 各平台适配器
│   ├── image_engine/   # 配图生成
│   ├── optimizer/      # 性能优化
│   ├── error_recovery/ # 错误恢复
│   ├── action_memory/  # 动作记忆/学习
│   ├── extensibility/  # 扩展框架
│   ├── workflows/      # 完整工作流
│   └── templates/      # 任务模板
├── tests/              # 测试
├── scripts/            # 工具脚本
├── docs/               # 文档产出
└── data/               # 运行时数据
```

## 文档

- [项目描述文档](项目描述文档.md)
- [执行计划](plan.md)
- [系统设计文档](docs/系统设计文档.md) - Stage 1 产出

## 技术栈

- Python 3.11+
- Kimi WebBridge（网页自动化）
- uiautomation / pyautogui（桌面自动化）
- Pillow（图像生成）
- 自研状态机 + 动作记忆层

## 许可证

本项目为实习项目，仅供学习和研究使用。
