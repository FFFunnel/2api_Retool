"""
Retool API 服务器模块。

整合 Retool 账户管理、Agent 调用、日志轮询与 FastAPI OpenAI 兼容接口，
既可作为 CLI 工具发送单次请求，也可运行为 /v1/chat/completions 兼容服务。
"""

import asyncio
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Union

import requests
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

# HTTP 请求超时时间（秒）
REQUEST_TIMEOUT = 30

# 日志轮询间隔（秒）
LOG_POLL_INTERVAL = 2

# 日志轮询超时时间（秒）
LOG_POLL_TIMEOUT = 180

# 每次获取日志条目的数量上限
LOG_FETCH_LIMIT = 100

# 账户最大错误计数
MAX_ERROR_COUNT = 3

# 错误冷却时间（秒）
ERROR_COOLDOWN = 300

# Retool 账户配置文件路径
RETOOL_CONFIG_PATH = Path("retool.json")

# 客户端 API Key 存放路径
CLIENT_KEYS_PATH = Path("client_api_keys.json")


class RetoolAgentContext(BaseModel):
    """Retool Agent 及线程上下文信息。"""

    base_url: str = Field(default="https://example.retool.com")
    agent_id: str = Field(default="00000000-0000-0000-0000-000000000000")
    thread_id: str = Field(default="00000000-0000-0000-0000-000000000000")
    timezone: str = Field(default="Asia/Hong_Kong")
    default_prompt: str = Field(default="")

    def message_url(self) -> str:
        """返回发送消息的 API URL。"""
        return f"{self.base_url}/api/agents/{self.agent_id}/threads/{self.thread_id}/messages"

    def logs_url(self, run_id: str) -> str:
        """返回轮询日志的 API URL。"""
        return f"{self.base_url}/api/agents/{self.agent_id}/logs/{run_id}"

    def build_payload(self, prompt: Optional[str] = None) -> Dict[str, str]:
        """构建发送消息的请求负载。"""
        text = prompt or self.default_prompt
        return {"type": "text", "text": text, "timezone": self.timezone}


class RetoolCredential(BaseModel):
    """Retool 认证头部封装。"""

    cookie: str
    xsrf_token: str
    user_agent: str = Field(
        default="Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
    )
    client_version: str = Field(default="3.305.0-0843c64 (Build 288592)")
    accept_language: str = Field(default="zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6")

    def build_headers(self, base_url: str) -> Dict[str, str]:
        """拼装完整的 HTTP 请求头。"""
        origin = base_url
        referer = f"{base_url}/"
        return {
            "accept": "application/json",
            "accept-encoding": "gzip, deflate, br, zstd",
            "accept-language": self.accept_language,
            "content-type": "application/json",
            "origin": origin,
            "referer": referer,
            "sec-ch-ua": '"Chromium";v="142", "Not_A Brand";v="99"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "user-agent": self.user_agent,
            "x-retool-client-version": self.client_version,
            "x-xsrf-token": self.xsrf_token,
            "Cookie": self.cookie,
        }


class LogPollingConfig(BaseModel):
    """日志轮询配置。"""

    interval: int = Field(default=LOG_POLL_INTERVAL)
    timeout: int = Field(default=LOG_POLL_TIMEOUT)
    limit: int = Field(default=LOG_FETCH_LIMIT)


class RetoolAccount(BaseModel):
    """Retool 账号及状态。"""

    domain_name: str
    x_xsrf_token: str
    access_token: str
    is_valid: bool = True
    last_used: float = 0.0
    error_count: int = 0
    agents: List[Dict[str, Any]] = Field(default_factory=list)
    selected_agent_id: Optional[str] = None

    def base_url(self) -> str:
        """返回账号基础 URL。"""
        return f"https://{self.domain_name}"

    def build_headers(self) -> Dict[str, str]:
        """依据账号凭据生成请求头。"""
        credential = RetoolCredential(
            cookie=f"accessToken={self.access_token}",
            xsrf_token=self.x_xsrf_token,
        )
        return credential.build_headers(self.base_url())


class ChatMessage(BaseModel):
    """OpenAI ChatCompletion 消息。"""

    role: str
    content: Union[str, List[Dict[str, Any]]]


class ChatCompletionRequest(BaseModel):
    """ChatCompletion 请求体。"""

    model: str
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None


class ModelInfo(BaseModel):
    """模型描述信息。"""

    id: str
    object: str = "model"
    created: int
    owned_by: str
    name: Optional[str] = None


class ModelList(BaseModel):
    """模型列表响应。"""

    object: str = "list"
    data: List[ModelInfo]


class ChatCompletionChoice(BaseModel):
    """ChatCompletion choice。"""

    message: ChatMessage  # 完整的消息对象（包含 role 和 content）
    index: int = 0  # 选择项的索引（通常为 0，因为一般只有一个选择）
    finish_reason: str = "stop"  # 完成原因，常见值："stop"（正常结束）、"length"（达到长度限制）


class ChatCompletionResponse(BaseModel):
    """ChatCompletion 响应体。"""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    # ↑ 自动生成唯一响应 ID，格式：chatcmpl-xxxxxxxxxxxx

    object: str = "chat.completion"
    # ↑ 固定值，标识这是聊天补全响应

    created: int = Field(default_factory=lambda: int(time.time()))
    # ↑ 自动生成时间戳（Unix 时间戳）

    model: str
    # ↑ 使用的模型名称（如 "claude-sonnet-4"）

    choices: List[ChatCompletionChoice]
    # ↑ 选择项列表（通常只有一个）

    usage: Dict[str, int] = Field(default_factory=lambda: {
        "prompt_tokens": 0,  # 输入 token 数
        "completion_tokens": 0,  # 输出 token 数
        "total_tokens": 0,  # 总 token 数
    })
    # ↑ Token 使用统计（这里默认都是 0，因为 Retool 不提供 token 统计）


class StreamChoice(BaseModel):
    """SSE 流式分片。"""

    delta: Dict[str, Any] = Field(default_factory=dict)
    # ↑ 增量数据，包含本次分片的内容
    #   例如：{"role": "assistant"} 或 {"content": "你好"}

    index: int = 0
    # ↑ 选择项索引

    finish_reason: Optional[str] = None
    # ↑ 完成原因，只在最后一个分片时设置（如 "stop"）


class StreamResponse(BaseModel):
    """SSE 响应。"""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    # ↑ 响应 ID（所有分片共享同一个 ID）

    object: str = "chat.completion.chunk"
    # ↑ 固定值，标识这是流式分片

    created: int = Field(default_factory=lambda: int(time.time()))
    # ↑ 时间戳

    model: str
    # ↑ 模型名称

    choices: List[StreamChoice]
    # ↑ 选择项列表（每个分片一个）


# 全局状态
VALID_CLIENT_KEYS: Set[str] = set()
# ↑ 存储有效的客户端 API 密钥集合
#   用于验证请求的 Authorization 头

RETOOL_ACCOUNTS: List[RetoolAccount] = []
# ↑ 所有加载的 Retool 账户列表
#   每个账户包含认证信息和可用 Agents

AVAILABLE_MODELS: List[Dict[str, Any]] = []
# ↑ 聚合后的可用模型系列列表
#   格式：[{"id": "claude-sonnet-4", "model_name": "...", "agents": [...]}, ...]

log_config = LogPollingConfig()
# ↑ 日志轮询配置对象
#   包含轮询间隔、超时时间等参数

account_rotation_lock = threading.Lock()
# ↑ 账户轮询锁，确保多线程环境下账户选择的线程安全
#   防止并发请求时选择同一个账户

DEBUG_MODE = os.environ.get("DEBUG_MODE", "false").lower() == "true"
# ↑ 调试模式标志
#   从环境变量读取，启用后会打印详细的调试信息

# FastAPI 应用
app = FastAPI(title="Retool OpenAI API Adapter")
security = HTTPBearer(auto_error=False)


def log_debug(message: str) -> None:
    """统一的调试输出。"""
    if DEBUG_MODE:
        print(f"[DEBUG] {message}")


def load_client_api_keys(config_path: Path = CLIENT_KEYS_PATH) -> None:
    """加载客户端 API Key。"""
    global VALID_CLIENT_KEYS
    try:
        if not config_path.exists():
            print(f"警告: {config_path} 未找到，客户端鉴权会失败")
            VALID_CLIENT_KEYS = set()
            return
        keys = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(keys, list):
            VALID_CLIENT_KEYS = {k for k in keys if isinstance(k, str)}
        else:
            VALID_CLIENT_KEYS = set()
            print("警告: client_api_keys.json 格式应为字符串数组")
        print(f"成功加载 {len(VALID_CLIENT_KEYS)} 个客户端 API 密钥")
    except Exception as exc:
        print(f"加载 {config_path} 时出错: {exc}")
        VALID_CLIENT_KEYS = set()


def load_retool_accounts_from_file(config_path: Path = RETOOL_CONFIG_PATH) -> List[RetoolAccount]:
    """从配置文件加载 Retool 账号列表。"""
    if not config_path.exists():
        print(f"提示: {config_path} 未找到，无法加载 Retool 账户")
        return []
    try:
        raw_accounts = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"解析 {config_path} 失败: {exc}")
        return []

    accounts: List[RetoolAccount] = []
    if not isinstance(raw_accounts, list):
        print("警告: retool.json 须为数组")
        return accounts

    for item in raw_accounts:
        domain = item.get("domain_name")
        xsrf = item.get("x_xsrf_token")
        token = item.get("accessToken")
        if domain and xsrf and token:
            accounts.append(
                RetoolAccount(
                    domain_name=domain,
                    x_xsrf_token=xsrf,
                    access_token=token,
                )
            )
    print(f"成功加载 {len(accounts)} 个 Retool 账户")
    return accounts


def query_agents_for_account(session: requests.Session, account: RetoolAccount) -> List[Dict[str, Any]]:
    """调用 Retool API 获取账号下的 Agents。"""
    url = f"{account.base_url()}/api/agents"
    response = session.get(url, headers=account.build_headers(), timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    agents = data.get("agents") if isinstance(data, dict) else data
    if not isinstance(agents, list):
        raise ValueError("agents 字段不是列表")
    return agents


def build_available_models(accounts: List[RetoolAccount]) -> List[Dict[str, Any]]:
    """基于 Agent 配置聚合模型系列。"""
    series_map: Dict[str, Dict[str, Any]] = {}
    print(accounts)
    for account in accounts:
        for agent in account.agents:
            agent_id = agent.get("id")
            if not agent_id:
                continue
            model_name = agent.get("data", {}).get("model") or "unknown"
            series_parts = model_name.split("-")[0:3]
            model_series = "-".join(series_parts) or model_name
            owned_by = "anthropic" if "claude" in model_name.lower() else "openai"
            entry = series_map.setdefault(
                model_series,
                {
                    "id": model_series,
                    "name": agent.get("name") or "Unknown Agent",
                    "model_name": model_name,
                    "owned_by": owned_by,
                    "agents": [],
                },
            )
            entry["agents"].append(agent_id)
    return list(series_map.values())


def initialize_retool_environment() -> None:
    """加载账户并刷新模型列表。"""
    global RETOOL_ACCOUNTS, AVAILABLE_MODELS
    accounts = load_retool_accounts_from_file()
    if not accounts:
        RETOOL_ACCOUNTS = []
        AVAILABLE_MODELS = []
        return

    session = create_session()
    for account in accounts:
        try:
            account.agents = query_agents_for_account(session, account)
            print(f"账号 {account.domain_name} 加载 Agents: {len(account.agents)}")
        except Exception as exc:
            account.agents = []
            print(f"账号 {account.domain_name} 加载 Agents 失败: {exc}")
    RETOOL_ACCOUNTS = accounts
    AVAILABLE_MODELS = build_available_models(RETOOL_ACCOUNTS)
    print(f"可用模型系列: {len(AVAILABLE_MODELS)}")


def get_best_account(model_id: str) -> Optional[RetoolAccount]:
    """根据模型选择最优账户并打上 selected_agent_id。"""
    with account_rotation_lock:
        now = time.time()
        supported_agents: List[str] = []
        for model in AVAILABLE_MODELS:
            if model["id"] == model_id:
                supported_agents = model["agents"]
                break
        if not supported_agents:
            return None

        valid_accounts: List[RetoolAccount] = []
        for account in RETOOL_ACCOUNTS:
            target_agent_id: Optional[str] = None
            for agent in account.agents:
                if agent.get("id") in supported_agents:
                    target_agent_id = agent.get("id")
                    break
            if not target_agent_id:
                continue

            cooled_down = now - account.last_used > ERROR_COOLDOWN
            if account.error_count >= MAX_ERROR_COUNT and cooled_down:
                account.error_count = 0
            is_available = account.is_valid and (account.error_count < MAX_ERROR_COUNT or cooled_down)
            if not is_available:
                continue

            account.selected_agent_id = target_agent_id
            valid_accounts.append(account)

        if not valid_accounts:
            return None

        valid_accounts.sort(key=lambda acc: (acc.last_used, acc.error_count))
        chosen = valid_accounts[0]
        chosen.last_used = now
        return chosen


def create_session() -> requests.Session:
    """创建 requests Session。"""
    session = requests.Session()
    session.trust_env = False
    return session


def create_thread(
        session: requests.Session,  # HTTP 会话对象
        account: RetoolAccount,  # Retool 账户信息
        agent_id: str,  # Agent 的唯一标识符
        headers: Dict[str, str],  # HTTP 请求头（包含认证信息）
        timezone: str = "Asia/Hong_Kong",  # 时区设置
) -> str:  # 返回新创建的 thread_id
    """创建 Retool Thread。"""
    url = f"{account.base_url()}/api/agents/{agent_id}/threads"
    payload = {"name": "", "timezone": timezone}
    response = session.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    thread_id = data.get("id")
    if not thread_id:
        raise ValueError("Thread ID 缺失")
    return thread_id


def send_message(
        session: requests.Session,  # HTTP 会话对象
        context: RetoolAgentContext,  # 包含 Agent、Thread 信息的上下文
        headers: Dict[str, str],  # HTTP 请求头
        payload: Dict[str, Any],  # 消息负载（包含消息内容和类型）
) -> requests.Response:  # 返回 HTTP 响应对象
    """发送用户消息。"""
    return session.post(
        context.message_url(),
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )


def fetch_agent_logs(
        session: requests.Session,  # HTTP 会话对象
        context: RetoolAgentContext,  # 包含 Agent 信息的上下文
        agent_run_id: str,  # Agent 运行的 ID（从 send_message 响应中获取）
        log_cfg: LogPollingConfig,  # 日志查询配置（包含 limit 等）
        headers: Dict[str, str],  # HTTP 请求头
        start_after_uuid: Optional[str] = None,  # 分页参数（可选）
) -> Dict[str, Any]:  # 返回日志数据字典
    """分页拉取 Agent 日志。"""
    url = context.logs_url(agent_run_id)
    params: Dict[str, Any] = {"limit": log_cfg.limit}
    if start_after_uuid:
        params["startAfterUUID"] = start_after_uuid
    response = session.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def extract_text_from_content(content: Any) -> Optional[str]:
    """从嵌套结构中提取文本。
    # 情况 1: 有 "text" 字段
    extract_text_from_content({"text": "Hello"})
    # → "Hello"

    # 情况 2: 有 "value" 字段
    extract_text_from_content({"value": "World"})
    # → "World"

    # 情况 3: 有 "content" 字段
    extract_text_from_content({"content": "Test"})
    # → "Test"

    # 情况 4: 有 "parts" 数组（嵌套结构）
    extract_text_from_content({
        "parts": [
            {"text": "First"},
            {"text": "Second"}
        ]
    })
    # → "First" (返回第一个找到的文本)"""
    if isinstance(content, str):
        text = content.strip()
        return text or None
    if isinstance(content, dict):
        if isinstance(content.get("text"), str) and content["text"].strip():
            return content["text"].strip()
        if isinstance(content.get("value"), str) and content["value"].strip():
            return content["value"].strip()
        if isinstance(content.get("content"), str):
            candidate = content["content"].strip()
            if candidate:
                return candidate
        if "parts" in content and isinstance(content["parts"], list):
            for part in content["parts"]:
                text = extract_text_from_content(part)
                if text:
                    return text
    if isinstance(content, list):
        for item in content:
            text = extract_text_from_content(item)
            if text:
                return text
    return None


def wait_for_agent_log_answer(
        session: requests.Session,  # HTTP 会话
        context: RetoolAgentContext,  # Agent 上下文
        agent_run_id: str,  # Agent 运行 ID（从 send_message 响应获取）
        log_cfg: LogPollingConfig,  # 轮询配置（间隔、超时等）
        headers: Dict[str, str],  # HTTP 请求头
) -> Dict[str, Any]:  # 返回包含答案的日志条目
    """轮询日志直到拿到 ANSWER。"""
    seen_log_ids: Set[str] = set()  # 已处理的日志 ID 集合（去重）
    last_log_uuid: Optional[str] = None  # 分页标记（用于获取新日志）
    deadline = time.time() + log_cfg.timeout  # 超时时间点
    while time.time() < deadline:
        payload = fetch_agent_logs(
            session,
            context,
            agent_run_id,
            log_cfg,
            headers,
            start_after_uuid=last_log_uuid,
        )
        trace = payload.get("trace") or []
        pagination = payload.get("pagination") or {}
        if pagination.get("lastLogUUID"):
            last_log_uuid = pagination["lastLogUUID"]
        elif trace:
            last_log_uuid = trace[-1].get("id") or last_log_uuid
        for entry in trace:
            log_id = entry.get("id")

            # 跳过已处理的日志（去重）
            if log_id and log_id in seen_log_ids:
                continue

            # 记录已处理的日志 ID
            if log_id:
                seen_log_ids.add(log_id)

            # 只处理 AGENT_END 类型的日志
            if entry.get("spanType") != "AGENT_END":
                continue

            # 只处理 decision=ANSWER 的日志
            data = entry.get("data") or {}
            if data.get("decision") != "ANSWER":
                continue
            content_payload = (data.get("data") or {}).get("content")
            parsed = extract_text_from_content(content_payload)
            entry["parsedText"] = parsed or content_payload
            return entry
        status = payload.get("status")
        if isinstance(status, str) and status.upper() in {"FAILED", "CANCELLED", "ERROR"}:
            raise RuntimeError(f"Agent run {agent_run_id} 状态异常: {status}")
        time.sleep(log_cfg.interval)
    raise TimeoutError("日志轮询超时未获得 ANSWER")


def mark_account_error(account: RetoolAccount, error: Exception) -> None:
    """记录账户错误并视情况设为无效。"""
    account.error_count += 1
    if isinstance(error, requests.HTTPError):
        status_code = error.response.status_code if error.response else None
        if status_code in {401, 403}:
            account.is_valid = False
            print(f"账号 {account.domain_name} 因 {status_code} 被标记为无效")


def format_messages_for_retool(
        messages: List[ChatMessage]  # OpenAI 格式的消息列表
) -> str:  # Retool 格式的文本字符串
    """把 OpenAI 消息格式转换为 Retool 文本。"""
    formatted = ""
    # print("OpenAI 消息格式:",messages)
    for msg in messages:
        # 转换角色名称
        role = "Human" if msg.role == "user" else "Assistant"

        # 处理内容（可能是字符串或复杂对象）
        content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, ensure_ascii=False)

        # 拼接格式：\n\nHuman: 内容 或 \n\nAssistant: 内容
        formatted += f"\n\n{role}: {content}"
    if messages and messages[-1].role == "assistant":
        formatted += "\n\nHuman: "
    return formatted.strip()


def get_models_list_response() -> ModelList:
    """把 AVAILABLE_MODELS 转换为 ModelList。"""
    model_infos = [
        ModelInfo(
            id=model.get("id", "unknown"),
            name=f"{model.get('name', 'Unknown')} ({model.get('model_name', 'unknown')})",
            created=int(time.time()),
            owned_by=model.get("owned_by", "anthropic"),
        )
        for model in AVAILABLE_MODELS
    ]
    return ModelList(data=model_infos)


async def retool_stream_generator(full_message: str, model_id: str) -> AsyncGenerator[str, None]:
    """把完整回复拆成 SSE 分片。"""
    stream_id = f"chatcmpl-{uuid.uuid4().hex}"
    created_time = int(time.time())
    first_chunk = StreamResponse(
        id=stream_id,
        created=created_time,
        model=model_id,
        choices=[StreamChoice(delta={"role": "assistant"})],
    )
    yield f"data: {first_chunk.json()}\n\n"
    chunk_size = 5
    for i in range(0, len(full_message), chunk_size):
        chunk = full_message[i: i + chunk_size]
        response = StreamResponse(
            id=stream_id,
            created=created_time,
            model=model_id,
            choices=[StreamChoice(delta={"content": chunk})],
        )
        yield f"data: {response.json()}\n\n"
        await asyncio.sleep(0.01)
    last_chunk = StreamResponse(
        id=stream_id,
        created=created_time,
        model=model_id,
        choices=[StreamChoice(delta={}, finish_reason="stop")],
    )
    yield f"data: {last_chunk.json()}\n\n"
    yield "data: [DONE]\n\n"


async def error_stream_generator(error_detail: str, status_code: int) -> AsyncGenerator[str, None]:
    """SSE 错误流。
    data: {"error": {"message": "模型不存在或未启用", "code": 404}}

    data: [DONE]"""
    yield f'data: {json.dumps({"error": {"message": error_detail, "code": status_code}})}\n\n'
    yield "data: [DONE]\n\n"


def ensure_sample_files() -> None:
    """缺省时生成示例配置文件。"""
    if not RETOOL_CONFIG_PATH.exists():
        print("警告: retool.json 不存在，创建示例文件")
        dummy_data = [
            {
                "domain_name": "your-domain.retool.com",
                "x_xsrf_token": "your-xsrf-token",
                "accessToken": "your-access-token",
            }
        ]
        RETOOL_CONFIG_PATH.write_text(json.dumps(dummy_data, indent=4, ensure_ascii=False), encoding="utf-8")
    if not CLIENT_KEYS_PATH.exists():
        print("警告: client_api_keys.json 不存在，创建示例文件")
        dummy_key = f"sk-dummy-{uuid.uuid4().hex}"
        CLIENT_KEYS_PATH.write_text(json.dumps([dummy_key], indent=2), encoding="utf-8")
        print(f"示例客户端密钥: {dummy_key}")


def perform_chat_completion(model_id: str, prompt_text: str) -> str:
    """执行一次 Retool 调用并返回文本。"""
    if not AVAILABLE_MODELS:
        raise HTTPException(status_code=503, detail="暂无可用模型，请先初始化 Retool 账户")
    if not RETOOL_ACCOUNTS:
        raise HTTPException(status_code=503, detail="没有可用的 Retool 账户")
    if not any(model["id"] == model_id for model in AVAILABLE_MODELS):
        raise HTTPException(status_code=404, detail=f"模型 '{model_id}' 不存在或未启用")
    attempts = len(RETOOL_ACCOUNTS)  # 最多尝试次数 = 账户数量
    last_error: Optional[Exception] = None  # 记录最后一次错误

    for _ in range(attempts):
        account = get_best_account(model_id)
        if not account or not account.selected_agent_id:
            break
        headers = account.build_headers()
        session = create_session()
        try:
            thread_id = create_thread(session, account, account.selected_agent_id, headers)
            context = RetoolAgentContext(
                base_url=account.base_url(),
                agent_id=account.selected_agent_id,
                thread_id=thread_id,
                default_prompt=prompt_text or "",
            )
            payload = context.build_payload(prompt_text)
            response = send_message(session, context, headers, payload)
            if not response.ok:
                log_debug(f"发送消息失败: {response.status_code} {response.text[:200]}")
                response.raise_for_status()

            try:
                response_data = response.json()
            except ValueError as exc:
                raise RuntimeError("Retool 返回结果不是有效 JSON") from exc

            run_id: Optional[str] = None
            content_block = response_data.get("content")
            if isinstance(content_block, dict):
                run_id = content_block.get("runId")
            if not run_id:
                raise RuntimeError("Retool 返回缺少 runId，无法轮询日志")

            log_entry = wait_for_agent_log_answer(session, context, run_id, log_config, headers)
            message = log_entry.get("parsedText")
            if not isinstance(message, str) or not message.strip():
                message = extract_text_from_content(log_entry.get("data"))
            if not isinstance(message, str) or not message.strip():
                message = extract_text_from_content(log_entry)
            if not isinstance(message, str) or not message.strip():
                message = json.dumps(log_entry, ensure_ascii=False)
            return message.strip()
        except Exception as exc:
            last_error = exc
            mark_account_error(account, exc)
            log_debug(f"Retool 请求出错: {exc}")
    detail = "所有 Retool 请求均失败" if last_error else "没有可用的 Retool 账户"
    raise HTTPException(status_code=503, detail=detail)


async def authenticate_client(
        auth: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> None:
    """Bearer 鉴权。"""
    if not VALID_CLIENT_KEYS:
        raise HTTPException(status_code=503, detail="API 密钥未加载")
    if not auth or not auth.credentials:
        raise HTTPException(
            status_code=401,
            detail="缺少 Authorization 头",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if auth.credentials not in VALID_CLIENT_KEYS:
        raise HTTPException(status_code=403, detail="客户端 API 密钥无效")


@app.on_event("startup")
async def startup() -> None:
    """FastAPI 启动钩子：加载密钥与 Retool 配置。"""
    print("Retool OpenAI API Adapter 正在启动...")
    load_client_api_keys()  # 同步函数：加载客户端 API 密钥
    await asyncio.to_thread(initialize_retool_environment)  # 异步执行：初始化 Retool 环境

"""
# 获取模型列表
curl http://localhost:8000/models

# 发送聊天请求
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-your-custom-api-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ],
    "stream": true
  }'
"""


"""
Python 客户端示例
import openai

client = openai.OpenAI(
    api_key="sk-your-custom-api-key-here",
    base_url="http://localhost:8000/v1"
)

response = client.chat.completions.create(
    model="claude-sonnet-4",
    messages=[
        {"role": "user", "content": "Hello!"}
    ]
)

print(response.choices[0].message.content)
"""

@app.get("/v1/models", response_model=ModelList)
async def list_v1_models(_: None = Depends(authenticate_client)) -> ModelList:
    """带鉴权的模型列表。"""
    print("带鉴权的模型列表:", get_models_list_response())
    return get_models_list_response()


@app.get("/models", response_model=ModelList)
async def list_models_no_auth() -> ModelList:
    """无需鉴权的模型列表。"""
    print("无需鉴权的模型列表:", get_models_list_response())
    return get_models_list_response()


@app.get("/debug")
async def toggle_debug(enable: Optional[bool] = Query(None)) -> Dict[str, Any]:
    """动态切换 DEBUG_MODE。"""
    global DEBUG_MODE
    if enable is not None:
        DEBUG_MODE = enable
    return {"debug_mode": DEBUG_MODE}


@app.post("/v1/chat/completions")
async def chat_completions(
        request: ChatCompletionRequest,
        _: None = Depends(authenticate_client),
):
    """OpenAI 兼容的聊天补全接口。"""
    if not AVAILABLE_MODELS:
        raise HTTPException(status_code=503, detail="模型尚未初始化")
    if not any(model["id"] == request.model for model in AVAILABLE_MODELS):
        raise HTTPException(status_code=404, detail=f"模型 '{request.model}' 不存在或未启用")
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")

    formatted_message = format_messages_for_retool(request.messages)
    log_debug(f"目标模型: {request.model}")
    log_debug(f"格式化消息: {formatted_message[:100]}...")

    try:
        # asyncio.to_thread()：在线程池中执行同步函数，避免阻塞事件循环
        message = await asyncio.to_thread(
            perform_chat_completion,  # 函数对象
            request.model,  # 参数 1: "claude-sonnet-4"
            formatted_message  # 参数 2: "Human: 你好\n\n"
        )
    except HTTPException as exc:
        if request.stream:
            return StreamingResponse(
                error_stream_generator(str(exc.detail), exc.status_code),
                media_type="text/event-stream",
                status_code=exc.status_code,
            )
        raise

    if request.stream:
        return StreamingResponse(
            retool_stream_generator(message, request.model),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=ChatMessage(role="assistant", content=message),
            )
        ],
    )


def run_cli_prompt(prompt: Optional[str] = None, model_id: Optional[str] = None) -> None:
    """命令行模式下发送单次请求，便于快速排障。"""
    if not RETOOL_ACCOUNTS:
        initialize_retool_environment()
    if not AVAILABLE_MODELS:
        print("无可用模型，请检查 retool.json 配置")
        return
    target_model = model_id or AVAILABLE_MODELS[0]["id"]
    text = prompt or "你好，请回答一个问题。"
    print(f"使用模型: {target_model}")
    try:
        answer = perform_chat_completion(target_model, text)
    except HTTPException as exc:
        print(f"调用失败: {exc.detail}")
        return
    print("Retool 回复：")
    print(answer)


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Retool API 服务器模块")
    parser.add_argument("--cli", action="store_true", help="以 CLI 模式发送一次请求")
    parser.add_argument("--prompt", type=str, help="CLI 模式下的自定义提示词")
    parser.add_argument("--model-id", type=str, help="指定使用的模型 ID")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="FastAPI 监听地址")
    parser.add_argument("--port", type=int, default=8000, help="FastAPI 监听端口")
    args = parser.parse_args()

    ensure_sample_files()
    load_client_api_keys()
    initialize_retool_environment()

    print("\n--- Retool OpenAI API 适配层 ---")
    print(f"调试模式: {DEBUG_MODE}")
    print("端点:")
    print("  GET  /v1/models (需客户端 API 密钥)")
    print("  GET  /models (无需鉴权)")
    print("  POST /v1/chat/completions (需客户端 API 密钥)")
    print("  GET  /debug?enable=true|false")
    print(f"\n客户端 API 密钥: {len(VALID_CLIENT_KEYS)}")
    if RETOOL_ACCOUNTS:
        print(f"Retool 账户: {len(RETOOL_ACCOUNTS)}")
        for account in RETOOL_ACCOUNTS:
            print(f"  - {account.domain_name}: {len(account.agents)} 个 Agents")
    else:
        print("Retool 账户: 未加载")
    if AVAILABLE_MODELS:
        models = sorted(model.get("id", "unknown") for model in AVAILABLE_MODELS)
        print(f"可用模型系列: {len(AVAILABLE_MODELS)}")
        print(f"模型列表: {', '.join(models)}")
    else:
        print("可用模型: 未加载")
    print("------------------------------------")

    if args.cli:
        run_cli_prompt(prompt=args.prompt, model_id=args.model_id)
    else:
        uvicorn.run(app, host=args.host, port=args.port)
