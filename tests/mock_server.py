"""A stand-in for the vLLM OpenAI-compatible server, for testing the reading loop without a GPU.

Memory update: the reply keeps the lines of the memory being rewritten and adds every line of the section that
mentions a "secret code". Final answer: "Therefore, the answer is <code>" if the memory states a code.
Every request body is recorded. A request whose problem contains a word listed in `fail_words` gets HTTP 500.
"""
import asyncio
import re
import threading

from aiohttp import web

_CODE = re.compile(r"secret code of \w+ is (\w+)")


def _between(text, start, end):
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i + len(start))
    return text[i + len(start):j].strip("\n")


def reply(msg):
    if "<section>" in msg:
        part = re.search(r"Updated memory part (\d+):\n$", msg)
        if part:
            h = part.group(1)
            old = _between(msg, f"<memory_{h}>\n", f"</memory_{h}>")
        else:
            old = _between(msg, "<memory>\n", "</memory>")
        section = _between(msg, "<section>\n", "</section>")
        lines = [l for l in old.splitlines() if "secret code" in l]
        lines += [l for l in section.splitlines() if "secret code" in l and l not in lines]
        return "\n".join(lines) or "Nothing relevant yet."
    m = _CODE.search(msg)
    return f"Therefore, the answer is {m.group(1) if m else 'unknown'}."


class MockServer:
    def __init__(self, port):
        self.port = port
        self.requests = []
        self.fail_words = set()
        self._loop = None
        self._runner = None

    async def _handle(self, request):
        body = await request.json()
        self.requests.append(body)
        msg = body["messages"][0]["content"]
        problem = _between(msg, "<problem> \n", "\n</problem>") or ""
        if any(w in problem for w in self.fail_words):
            return web.json_response({"error": "injected failure"}, status=500)
        out = reply(msg)
        return web.json_response({
            "choices": [{"message": {"role": "assistant", "content": out}}],
            "usage": {"prompt_tokens": len(msg) // 4, "completion_tokens": len(out) // 4},
        })

    def start(self):
        ready = threading.Event()

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            app = web.Application(client_max_size=64 * 1024 * 1024)
            app.router.add_post("/v1/chat/completions", self._handle)
            self._runner = web.AppRunner(app)
            self._loop.run_until_complete(self._runner.setup())
            self._loop.run_until_complete(web.TCPSite(self._runner, "127.0.0.1", self.port).start())
            ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        ready.wait(10)
        return self

    def stop(self):
        async def _stop():
            await self._runner.cleanup()
        asyncio.run_coroutine_threadsafe(_stop(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)
