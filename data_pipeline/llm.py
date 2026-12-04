"""千问（DashScope OpenAI 兼容接口）客户端配置。

API key 等配置从环境变量或项目根目录的 .env 读取（见 .env.example）。
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-flash"
PLACEHOLDER = "your-api-key-here"


def load_dotenv(path: str = os.path.join(ROOT, ".env")):
    """极简 .env 解析：KEY=VALUE，已存在的环境变量优先。"""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def default_model() -> str:
    load_dotenv()
    return os.environ.get("QWEN_MODEL", DEFAULT_MODEL)


def get_client():
    from openai import OpenAI

    load_dotenv()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key or key == PLACEHOLDER:
        raise SystemExit("请在 .env 中填写 DASHSCOPE_API_KEY（参考 .env.example）")
    return OpenAI(api_key=key, base_url=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
