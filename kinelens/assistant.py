"""Chat with any OpenAI-compatible model; it may ask the app to run safe actions."""
import json, os, re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen, build_opener
from .research import NoRedirect
from .i18n import t

SYSTEM = """You are KineAI inside KineLens, a chemical kinetics app. Reply in the user's language.
Never invent results; use only the CONTEXT numbers. To operate the app, end the reply with one block:
```action
{"reactions": "A + B -> C\\n...", "run": "fit" | "compare" | "simulate"}
```
Both keys are optional. Reaction syntax: A -> B + C, A <-> B, 2 A -> B, "; order A=0.5", "; mm S"."""


def is_local(url):
    return urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")


def settings():
    """Configured server, or a running local Ollama."""
    url, model = os.getenv("KINELENS_URL", ""), os.getenv("KINELENS_MODEL", "")
    if not url:
        try:
            with urlopen("http://localhost:11434/api/tags", timeout=3) as r:
                model = model or json.load(r)["models"][0]["name"]
            url = "http://localhost:11434/v1/chat/completions"
        except (URLError, OSError, KeyError, IndexError):
            raise ValueError(t("Ollama پیدا نشد. آن را اجرا کن یا در «تنظیمات مدل» آدرس سرویس را وارد کن.", "Ollama not found. Start it or enter a server in Model settings."))
    if not (url.startswith("https://") or (url.startswith("http://") and is_local(url))):
        raise ValueError(t("URL باید https یا localhost باشد", "URL must be https or localhost"))
    if not model:
        raise ValueError(t("اسم مدل را در «تنظیمات مدل» وارد کن", "Enter the model name in Model settings"))
    return url, model


def chat(history, context):
    url, model = settings()
    messages = [{"role": "system", "content": SYSTEM + "\n\nCONTEXT:\n" + context[:6000]}, *history[-10:]]
    headers = {"Content-Type": "application/json"}
    if os.getenv("KINELENS_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["KINELENS_KEY"]
    body = json.dumps({"model": model, "messages": messages}).encode()
    try:
        with build_opener(NoRedirect()).open(Request(url, body, headers), timeout=300) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    except HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace")
        raise ValueError(t(f"سرویس خطای {e.code} داد (اسم مدل و کلید را بررسی کن): {detail}", f"Server error {e.code} (check model name and key): {detail}"))
    except (URLError, TimeoutError) as e:
        raise ValueError(t(f"اتصال به {url} برقرار نشد یا پاسخ دیر شد: {e}", f"Could not reach {url} or it timed out: {e}"))


def split_action(reply):
    hit = re.search(r"```action\s*(\{.*?\})\s*```", reply, re.S)
    if not hit:
        return reply, {}
    try:
        action = json.loads(hit[1])
    except ValueError:
        return reply, {}
    return (reply[: hit.start()] + reply[hit.end() :]).strip(), action
