import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
from pydantic import BaseModel, Field

REQUEST_TIMEOUT = 30
LOG_POLL_INTERVAL = 2
LOG_POLL_TIMEOUT = 180
LOG_FETCH_LIMIT = 100
MAX_ERROR_COUNT = 3
ERROR_COOLDOWN = 300
RETOOL_CONFIG_PATH = Path("retool.json")


class RetoolAgentContext(BaseModel):
    """描述 Retool 代理及线程信息，并提供常用工具方法。"""

    base_url: str = Field(default="https://sunn61676.retool.com")
    agent_id: str = Field(default="a086c3d2-5375-4f49-b01c-c7abb0e89d15")
    thread_id: str = Field(default="f256b36d-08bc-4b6b-9554-bb33c7be141c")
    timezone: str = Field(default="Asia/Hong_Kong")
    default_prompt: str = Field(default="二加二等于几呢")

    def message_url(self) -> str:
        return f"{self.base_url}/api/agents/{self.agent_id}/threads/{self.thread_id}/messages"

    def logs_url(self, run_id: str) -> str:
        return f"{self.base_url}/api/agents/{self.agent_id}/logs/{run_id}"

    def build_payload(self, prompt: Optional[str] = None) -> Dict[str, str]:
        text = prompt or self.default_prompt
        return {"type": "text", "text": text, "timezone": self.timezone}


class RetoolCredential(BaseModel):
    """封装认证/头部信息，集中管理 Cookie 与 UA。"""

    cookie: str
    xsrf_token: str
    user_agent: str = Field(
        default="Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36 Edg/142.0.0.0"
    )
    client_version: str = Field(default="3.305.0-0843c64 (Build 288592)")
    accept_language: str = Field(default="zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6")

    def build_headers(self, base_url: str) -> Dict[str, str]:
        origin = base_url
        referer = f"{base_url}/"
        return {
            "accept": "application/json",
            "accept-encoding": "gzip, deflate, br, zstd",
            "accept-language": self.accept_language,
            "content-type": "application/json",
            "origin": origin,
            "referer": referer,
            "sec-ch-ua": '"Chromium";v="142", "Microsoft Edge";v="142", "Not_A Brand";v="99"',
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
    """日志轮询参数模型，便于统一调节。"""

    interval: int = Field(default=LOG_POLL_INTERVAL)
    timeout: int = Field(default=LOG_POLL_TIMEOUT)
    limit: int = Field(default=LOG_FETCH_LIMIT)


class RetoolAccount(BaseModel):
    """Retool 账号配置及状态。"""

    domain_name: str
    x_xsrf_token: str
    access_token: str
    is_valid: bool = True
    last_used: float = 0.0
    error_count: int = 0
    agents: List[Dict[str, Any]] = Field(default_factory=list)
    selected_agent_id: Optional[str] = None

    def base_url(self) -> str:
        return f"https://{self.domain_name}"

    def build_headers(self) -> Dict[str, str]:
        credential = RetoolCredential(
            cookie=f"accessToken={self.access_token}",
            xsrf_token=self.x_xsrf_token,
        )
        return credential.build_headers(self.base_url())


RETOOL_ACCOUNTS: List[RetoolAccount] = []
AVAILABLE_MODELS: List[Dict[str, Any]] = []
log_config = LogPollingConfig()


def load_retool_accounts_from_file(config_path: Path = RETOOL_CONFIG_PATH) -> List[RetoolAccount]:
    if not config_path.exists():
        print(f"⚠️ 未找到 {config_path}，请先配置 Retool 账户")
        return []
    try:
        raw_accounts = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"⚠️ 解析 {config_path} 失败: {exc}")
        return []

    accounts: List[RetoolAccount] = []
    if not isinstance(raw_accounts, list):
        print("⚠️ retool.json 内容应为账户对象列表")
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
    print(f"✅ 从 {config_path} 加载 {len(accounts)} 个 Retool 账户")
    return accounts


def query_agents_for_account(session: requests.Session, account: RetoolAccount) -> List[Dict[str, Any]]:
    url = f"{account.base_url()}/api/agents"
    response = session.get(url, headers=account.build_headers(), timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    agents = data.get("agents") if isinstance(data, dict) else data
    if not isinstance(agents, list):
        raise ValueError("返回的 agents 数据格式异常")
    return agents


def build_available_models(accounts: List[RetoolAccount]) -> List[Dict[str, Any]]:
    series_map: Dict[str, Dict[str, Any]] = {}
    for account in accounts:
        for agent in account.agents:
            agent_id = agent.get("id")
            if not agent_id:
                continue
            model_name = agent.get("data", {}).get("model") or "unknown"
            series_parts = model_name.split("-")[0:3]
            model_series = "-".join(series_parts) or model_name
            owned_by = "anthropic" if "claude" in model_name.lower() else "openai"

            if model_series not in series_map:
                series_map[model_series] = {
                    "id": model_series,
                    "name": agent.get("name") or "Unknown Agent",
                    "model_name": model_name,
                    "owned_by": owned_by,
                    "agents": [agent_id],
                }
            else:
                series_map[model_series]["agents"].append(agent_id)
    return list(series_map.values())


def initialize_retool_environment() -> None:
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
            print(f"🧩 账户 {account.domain_name} 可用 Agents: {len(account.agents)}")
        except Exception as exc:
            account.agents = []
            print(f"⚠️ 查询账户 {account.domain_name} Agents 失败: {exc}")
    RETOOL_ACCOUNTS = accounts
    AVAILABLE_MODELS = build_available_models(RETOOL_ACCOUNTS)
    print(f"📦 聚合模型系列: {len(AVAILABLE_MODELS)}")
    for model in AVAILABLE_MODELS:
        print(
            f"  - {model['id']} ({model['model_name']}), 支持 Agents: {len(model['agents'])}"
        )


def get_best_account(model_id: str) -> Optional[RetoolAccount]:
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
        has_agent = False
        for agent in account.agents:
            if agent.get("id") in supported_agents:
                account.selected_agent_id = agent.get("id")
                has_agent = True
                break
        if not has_agent:
            continue

        cooled_down = now - account.last_used > ERROR_COOLDOWN
        if account.error_count >= MAX_ERROR_COUNT and cooled_down:
            account.error_count = 0
        is_available = account.is_valid and (account.error_count < MAX_ERROR_COUNT or cooled_down)
        if is_available:
            valid_accounts.append(account)

    if not valid_accounts:
        return None

    valid_accounts.sort(key=lambda acc: (acc.last_used, acc.error_count))
    chosen = valid_accounts[0]
    chosen.last_used = now
    return chosen


def create_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # 禁止自动读取系统代理，避免 ProxyError
    return session


def create_thread(
    session: requests.Session,
    account: RetoolAccount,
    agent_id: str,
    headers: Dict[str, str],
    timezone: str = "Asia/Hong_Kong",
) -> str:
    url = f"{account.base_url()}/api/agents/{agent_id}/threads"
    payload = {"name": "", "timezone": timezone}
    response = session.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    thread_id = data.get("id")
    if not thread_id:
        raise ValueError("创建线程失败，未返回 thread ID")
    return thread_id


def send_message(
    session: requests.Session,
    context: RetoolAgentContext,
    headers: Dict[str, str],
    payload: Dict[str, Any],
) -> requests.Response:
    """
    向指定线程发送文本消息。
    """
    return session.post(
        context.message_url(),
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )


def fetch_agent_logs(
    session: requests.Session,
    context: RetoolAgentContext,
    agent_run_id: str,
    log_cfg: LogPollingConfig,
    headers: Dict[str, str],
    start_after_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    url = context.logs_url(agent_run_id)
    params: Dict[str, Any] = {"limit": log_cfg.limit}
    if start_after_uuid:
        params["startAfterUUID"] = start_after_uuid
    response = session.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def extract_text_from_content(content: Any) -> Optional[str]:
    """
    尝试从 content 结构中提取文本，兼容字符串、字典与列表。
    """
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
    session: requests.Session,
    context: RetoolAgentContext,
    agent_run_id: str,
    log_cfg: LogPollingConfig,
    headers: Dict[str, str],
) -> Dict[str, Any]:
    """轮询日志接口，直到捕获 AGENT_END 且 decision=ANSWER 的条目。"""
    seen_log_ids: Set[str] = set()
    last_log_uuid: Optional[str] = None
    deadline = time.time() + log_cfg.timeout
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
            if log_id and log_id in seen_log_ids:
                continue
            if log_id:
                seen_log_ids.add(log_id)
            if entry.get("spanType") != "AGENT_END":
                continue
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
    raise TimeoutError("日志轮询超时，未获取 ANSWER。")


def mark_account_error(account: RetoolAccount, error: Exception) -> None:
    account.error_count += 1
    if isinstance(error, requests.HTTPError):
        status_code = error.response.status_code if error.response else None
        if status_code in {401, 403}:
            account.is_valid = False
            print(f"⚠️ 账户 {account.domain_name} 因 {status_code} 被标记为无效")


def main(prompt: Optional[str] = None, model_id: Optional[str] = None) -> None:
    if not RETOOL_ACCOUNTS:
        initialize_retool_environment()
    if not AVAILABLE_MODELS:
        print("⚠️ 未找到可用模型，无法发送请求。")
        return

    target_model = model_id or AVAILABLE_MODELS[0]["id"]
    account = get_best_account(target_model)
    if not account or not account.selected_agent_id:
        print(f"⚠️ 没有可用账户支持模型 {target_model}")
        return

    headers = account.build_headers()
    session = create_session()
    try:
        thread_id = create_thread(session, account, account.selected_agent_id, headers)
    except Exception as exc:
        mark_account_error(account, exc)
        print(f"⚠️ 创建线程失败: {exc}")
        return

    context = RetoolAgentContext(
        base_url=account.base_url(),
        agent_id=account.selected_agent_id,
        thread_id=thread_id,
        default_prompt=prompt or "二加二等于几呢",
    )
    message_payload = context.build_payload(prompt)
    print("目标消息路由:", context.message_url())
    print("请求负载:", message_payload)

    try:
        response = send_message(session, context, headers, message_payload)
    except requests.RequestException as exc:
        mark_account_error(account, exc)
        print(f"⚠️ 消息发送失败: {exc}")
        return

    print("消息发送状态码:", response.status_code)
    if not response.ok:
        print("消息发送失败，响应体:", response.text)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            mark_account_error(account, exc)
        return
    print("消息发送成功，响应体:", response.text)

    run_id: Optional[str] = None
    try:
        response_data = response.json()
    except ValueError:
        response_data = None
    if isinstance(response_data, dict):
        content = response_data.get("content")
        if isinstance(content, dict):
            run_id = content.get("runId")

    if not run_id:
        print("⚠️ 无法从响应中解析 runId，跳过日志轮询。")
        return

    try:
        log_entry = wait_for_agent_log_answer(session, context, run_id, log_config, headers)
        print("🧾 日志捕获的答案:")
        print(log_entry.get("parsedText") or log_entry)
    except TimeoutError as exc:
        print("⚠️ 日志轮询超时:", exc)
    except RuntimeError as exc:
        print("⚠️ 日志轮询失败:", exc)


if __name__ == "__main__":
    main()
