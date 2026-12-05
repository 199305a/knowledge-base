from config.lm_config import lm_config
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
_llm_client_cache = {}
def get_llm_client(model: str | None = None, json_mode: bool = False) -> ChatOpenAI:
    """
    获取 LangChain ChatOpenAI 客户端实例
    - model: 允许不同节点使用不同模型
    - json_mode: True 时要求输出 JSON
    """
    m = model or lm_config.llm_model
    key = (m, json_mode)
    if key in _llm_client_cache :
        return _llm_client_cache[key]
    extra_body = {"enable_thinking": False}

    model_kwargs = {}

    if json_mode:

        model_kwargs["response_format"] = {"type": "json_object"}
    client = ChatOpenAI(
        model=m,
        temperature=lm_config.llm_temperature,
        api_key=SecretStr(lm_config.api_key),
        extra_body=extra_body,
        base_url=lm_config.base_url,
        model_kwargs=model_kwargs,
    )
    _llm_client_cache[key] = client
    return client