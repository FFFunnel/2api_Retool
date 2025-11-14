# Retool OpenAI API Adapter

Retool的2api，不知道为什么有点慢

## ✨ 特性

- 🚀 **OpenAI API 兼容** - 完全兼容 OpenAI `/v1/chat/completions` 接口格式
- 🌊 **流式响应支持** - 支持 Server-Sent Events (SSE) 流式输出
- 🔄 **多账户管理** - 支持多个 Retool 账户，自动负载均衡和故障转移
- 🔐 **API 密钥认证** - 支持客户端 API 密钥验证
- 🛠️ **CLI 模式** - 提供命令行工具，便于快速测试和排障
- 📊 **模型聚合** - 自动聚合多个账户的 Agents，按模型系列分组
- ⚡ **异步处理** - 基于 FastAPI，支持高并发请求


## 🔧 安装

### 环境要求

- Python 3.9+
- Retool 账户和 Agent 配置


## ⚙️ 配置

### 1. 配置 Retool 账户

复制示例配置文件并修改：

```bash
cp retool.json.example retool.json
```

编辑 `retool.json` 文件：

```json
[
  {
    "domain_name": "your-domain.retool.com",
    "x_xsrf_token": "your-xsrf-token",
    "accessToken": "your-access-token"
  }
]
```

**如何获取这些信息：**

1. **domain_name**: 你的 Retool 实例域名（不含 `https://`）
2. **x_xsrf_token**: 从浏览器开发者工具中获取，在请求头 `x-xsrf-token` 中
3. **accessToken**: 从浏览器 Cookie 中获取 `accessToken` 的值

### 2. 配置客户端 API 密钥

复制示例配置文件并修改：

```bash
cp client_api_keys.json.example client_api_keys.json
```

编辑 `client_api_keys.json` 文件：

```json
[
  "sk-example-1234567890abcdef",
  "sk-demo-abcdef1234567890"
]
```

客户端在请求时需要携带 `Authorization: Bearer <your-api-key>` 头。

**注意：** 这些配置文件包含敏感信息，已添加到 `.gitignore`，不会被提交到 Git 仓库。

### 3. 首次运行

首次运行时会自动创建示例配置文件（如果不存在）：

```bash
python api_server.py
```

## 🚀 使用方法

### 服务器模式（默认）

启动 API 服务器：

```bash
python api_server.py
```

默认监听 `0.0.0.0:8000`，可以通过参数自定义：

```bash
python api_server.py --host 127.0.0.1 --port 9000
```

### CLI 模式

快速测试配置：

```bash
# 使用默认模型和提示
python api_server.py --cli

# 指定提示词
python api_server.py --cli --prompt "介绍一下 Python"

# 指定模型和提示词
python api_server.py --cli --model-id claude-sonnet-4 --prompt "你好"
```

### 命令行参数

```bash
python api_server.py [OPTIONS]

选项:
  --cli              以 CLI 模式发送一次请求
  --prompt PROMPT    CLI 模式下的自定义提示词
  --model-id ID     指定使用的模型 ID
  --host HOST       FastAPI 监听地址 (默认: 0.0.0.0)
  --port PORT       FastAPI 监听端口 (默认: 8000)
  -h, --help        显示帮助信息
```

## 📚 API 文档

### 端点列表

| 端点 | 方法 | 认证 | 说明 |
|------|------|------|------|
| `/v1/models` | GET | ✅ | 获取模型列表（需认证） |
| `/models` | GET | ❌ | 获取模型列表（无需认证） |
| `/v1/chat/completions` | POST | ✅ | 聊天补全接口（需认证） |
| `/debug` | GET | ❌ | 动态切换调试模式 |