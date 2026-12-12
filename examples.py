"""Every code example shown in Python_Agentic_AI_Prep.html, with tests.

Run: python examples.py   (Python 3.11+, standard library only)
Blocks between '# >>> name' and '# <<<' are copied into the HTML page by build.py,
so the page always shows code that passed these tests.
"""
import asyncio
import contextlib
import functools
import inspect
import json
import math
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field

# >>> mutable_default
def add_item_bad(item, bucket=[]):      # the [] is created ONCE, when def runs
    bucket.append(item)
    return bucket

def add_item(item, bucket=None):        # fix: None sentinel, new list per call
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket
# <<<

# >>> late_binding
handlers_bad = [lambda: i for i in range(3)]      # all read i when CALLED -> 2, 2, 2
handlers = [lambda i=i: i for i in range(3)]      # default arg captures i NOW -> 0, 1, 2
# <<<

# >>> generators
def read_lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:                  # one line in memory at a time
            yield line.rstrip("\n")

def chunk_words(words, size, overlap):
    """Split a word list into overlapping chunks (RAG ingestion)."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield words[start:start + size]

# pipeline: nothing runs until something iterates it
# chunks = (" ".join(c) for c in chunk_words(text.split(), 200, 40))
# <<<

# >>> retry
def retry(times=3, base=0.5, retry_on=(TimeoutError, ConnectionError), sleep=time.sleep):
    """Retry with exponential backoff + full jitter. For 429/5xx from an LLM API."""
    def decorator(fn):
        @functools.wraps(fn)            # keep fn.__name__ / docstring for logs and tracing
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except retry_on:
                    if attempt == times - 1:
                        raise           # out of attempts: let the caller see the real error
                    sleep(random.uniform(0, base * 2 ** attempt))
        return wrapper
    return decorator

@retry(times=4)
def call_model(prompt):
    ...
# <<<

# >>> context_manager
@contextlib.contextmanager
def timed(label, log):
    start = time.perf_counter()
    try:
        yield
    finally:                            # runs even if the body raises
        log.append((label, round(time.perf_counter() - start, 3)))

# with timed("llm_call", log):
#     answer = call_model(prompt)
# <<<

# >>> dataclass
@dataclass
class Message:
    role: str
    content: str
    tokens: int = 0

@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)   # not = [] (shared!)

    @property
    def total_tokens(self) -> int:
        return sum(m.tokens for m in self.messages)

    def __len__(self):
        return len(self.messages)
# <<<

# >>> bounded_gather
async def bounded_gather(coros, limit):
    """Run coroutines concurrently, at most `limit` at once; results keep input order."""
    sem = asyncio.Semaphore(limit)

    async def run(coro):
        async with sem:
            return await coro

    return await asyncio.gather(*(run(c) for c in coros))

async def ask_all(prompts, call, limit=5, timeout=30):
    async def one(p):
        async with asyncio.timeout(timeout):          # Python 3.11+
            return await call(p)
    return await bounded_gather([one(p) for p in prompts], limit)
# <<<

# >>> tool_registry
TOOLS = {}
PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}

def tool(fn):
    """Register fn as an LLM tool; build the JSON schema from its type hints."""
    sig = inspect.signature(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        props[name] = {"type": PY_TO_JSON[p.annotation]}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    TOOLS[fn.__name__] = {
        "fn": fn,
        "schema": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or "",
            "input_schema": {"type": "object", "properties": props, "required": required},
        },
    }
    return fn

@tool
def get_order_status(order_id: str) -> str:
    """Look up the shipping status of an order by its id."""
    return json.dumps({"order_id": order_id, "status": "shipped"})
# <<<

# >>> agent_loop
def run_agent(client, model, user_msg, system="", max_steps=8):
    """Minimal agent loop on the Anthropic Messages API shape:
    call model -> if it asks for tools, run them -> send results back -> repeat."""
    messages = [{"role": "user", "content": user_msg}]
    schemas = [t["schema"] for t in TOOLS.values()]
    for _ in range(max_steps):                         # hard cap: no infinite loops
        resp = client.messages.create(
            model=model, max_tokens=1024, system=system, tools=schemas, messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            entry = TOOLS.get(block.name)
            try:
                if entry is None:
                    raise KeyError(f"unknown tool {block.name}")
                output, is_error = entry["fn"](**block.input), False
            except Exception as e:                     # tell the model; let it recover
                output, is_error = f"error: {e}", True
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    raise RuntimeError("agent hit max_steps without finishing")
# <<<

# >>> memory_trim
def approx_tokens(text):
    return math.ceil(len(text) / 4)                    # shortcut: ~4 chars/token; use the API's token counter for billing-grade numbers

def trim_history(messages, budget):
    """Keep the newest messages that fit in `budget` tokens; always keep the first (task) message."""
    first, rest = messages[0], messages[1:]
    used = approx_tokens(first["content"])
    kept = []
    for m in reversed(rest):
        t = approx_tokens(m["content"])
        if used + t > budget:
            break
        kept.append(m)
        used += t
    return [first] + kept[::-1]
# <<<

# >>> vector_store
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

class VectorStore:
    def __init__(self, embed):
        self.embed = embed                              # text -> list[float] (an embeddings API)
        self.items = []                                 # (vector, text, metadata)

    def add(self, text, **meta):
        self.items.append((self.embed(text), text, meta))

    def search(self, query, k=3, where=None):
        q = self.embed(query)
        hits = [(cosine(q, v), t, m) for v, t, m in self.items
                if not where or all(m.get(key) == val for key, val in where.items())]
        return sorted(hits, key=lambda h: h[0], reverse=True)[:k]
# <<<

# >>> lru
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)                     # mark as most recently used
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)              # evict least recently used
# <<<

# >>> token_bucket
class TokenBucket:
    """Allow `rate` requests/sec with bursts up to `capacity`. Clock is injectable for tests."""
    def __init__(self, rate, capacity, clock=time.monotonic):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.tokens, self.last = capacity, clock()

    def allow(self, cost=1):
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
# <<<

# >>> circuit_breaker
class CircuitBreaker:
    """After `threshold` failures in a row, fail fast for `cooldown` seconds, then try once."""
    def __init__(self, threshold=3, cooldown=30, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.opened_at = 0, None

    def call(self, fn, *args, **kwargs):
        if self.opened_at is not None:
            if self.clock() - self.opened_at < self.cooldown:
                raise RuntimeError("circuit open: use fallback model")
            self.opened_at = None                      # half-open: allow one trial call
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = self.clock()
            raise
        self.failures = 0
        return result
# <<<

# >>> stream_tokens
async def fake_llm_stream(text):
    for word in text.split():
        await asyncio.sleep(0)                         # a real client awaits the network here
        yield word + " "

async def collect(stream, on_token):
    parts = []
    async for tok in stream:
        on_token(tok)                                  # e.g. write an SSE event to the client
        parts.append(tok)
    return "".join(parts)                              # full text to save and log
# <<<


# ----------------------------------------------------------------- tests
def _tests():
    # mutable default
    assert add_item_bad(1) == [1] and add_item_bad(2) == [1, 2]
    assert add_item(1) == [1] and add_item(2) == [2]
    # late binding
    assert [h() for h in handlers_bad] == [2, 2, 2]
    assert [h() for h in handlers] == [0, 1, 2]
    # chunking
    words = list(range(10))
    assert list(chunk_words(words, 4, 1)) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert list(chunk_words([1, 2], 4, 1)) == [[1, 2]]
    assert list(chunk_words([], 4, 1)) == [[]]
    # retry
    calls = {"n": 0}
    @retry(times=3, sleep=lambda s: None)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError
        return "ok"
    assert flaky() == "ok" and calls["n"] == 3 and flaky.__name__ == "flaky"
    @retry(times=2, sleep=lambda s: None)
    def always():
        raise ConnectionError("down")
    try:
        always(); raise AssertionError
    except ConnectionError:
        pass
    # context manager
    log = []
    try:
        with timed("x", log):
            raise ValueError
    except ValueError:
        pass
    assert log and log[0][0] == "x"
    # dataclass
    c, d = Conversation(), Conversation()
    c.messages.append(Message("user", "hi", 3))
    assert c.total_tokens == 3 and len(d) == 0 and len(c) == 1
    # bounded gather: order kept, peak concurrency <= limit
    state = {"now": 0, "peak": 0}
    async def work(i):
        state["now"] += 1; state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01 * (5 - i % 5))
        state["now"] -= 1
        return i * i
    assert asyncio.run(bounded_gather([work(i) for i in range(10)], 3)) == [i * i for i in range(10)]
    assert state["peak"] == 3
    async def echo(p):
        await asyncio.sleep(0); return p.upper()
    assert asyncio.run(ask_all(["a", "b"], echo)) == ["A", "B"]
    async def slow(p):
        await asyncio.sleep(1)
    try:
        asyncio.run(ask_all(["a"], slow, timeout=0.01)); raise AssertionError
    except TimeoutError:
        pass
    # tool registry
    s = TOOLS["get_order_status"]["schema"]
    assert s["input_schema"] == {"type": "object", "properties": {"order_id": {"type": "string"}},
                                 "required": ["order_id"]}
    assert s["description"].startswith("Look up")
    # agent loop with a fake client shaped like the SDK
    class B:
        def __init__(self, **kw): self.__dict__.update(kw)
    class FakeClient:
        def __init__(self): self.calls = []; self.messages = self
        def create(self, **kw):
            self.calls.append(json.loads(json.dumps(kw["messages"], default=lambda o: o.__dict__)))
            if len(self.calls) == 1:
                return B(stop_reason="tool_use", content=[
                    B(type="text", text="Checking."),
                    B(type="tool_use", id="t1", name="get_order_status", input={"order_id": "42"}),
                    B(type="tool_use", id="t2", name="nope", input={})])
            return B(stop_reason="end_turn", content=[B(type="text", text="Order 42 has shipped.")])
    fc = FakeClient()
    assert run_agent(fc, "m", "Where is order 42?") == "Order 42 has shipped."
    results = fc.calls[1][-1]["content"]
    assert results[0]["tool_use_id"] == "t1" and '"shipped"' in results[0]["content"] and not results[0]["is_error"]
    assert results[1]["is_error"] and "unknown tool" in results[1]["content"]
    class Looper(FakeClient):
        def create(self, **kw):
            return B(stop_reason="tool_use", content=[B(type="tool_use", id="x", name="get_order_status", input={"order_id": "1"})])
    try:
        run_agent(Looper(), "m", "hi", max_steps=3); raise AssertionError
    except RuntimeError:
        pass
    # memory trim
    msgs = [{"role": "user", "content": "task" * 10}] + [{"role": "user", "content": "x" * 40} for _ in range(5)]
    out = trim_history(msgs, 10 + 25)
    assert out[0] is msgs[0] and len(out) == 3 and out[-1] is msgs[-1]
    # vector store with a toy embedding
    vocab = ["refund", "shipping", "password"]
    vs = VectorStore(lambda t: [t.lower().count(w) for w in vocab])
    vs.add("Refund takes 5 days. Refund to card.", team="billing")
    vs.add("Shipping is free over 500.", team="logistics")
    vs.add("Reset your password from settings.", team="auth")
    assert vs.search("how long for a refund", k=1)[0][1].startswith("Refund")
    assert vs.search("refund", where={"team": "auth"})[0][2]["team"] == "auth"
    assert cosine([0, 0], [1, 1]) == 0.0
    # LRU
    lru = LRUCache(2); lru.put("a", 1); lru.put("b", 2); lru.get("a"); lru.put("c", 3)
    assert lru.get("b") is None and lru.get("a") == 1 and lru.get("c") == 3
    # token bucket
    t = [0.0]
    tb = TokenBucket(rate=1, capacity=2, clock=lambda: t[0])
    assert tb.allow() and tb.allow() and not tb.allow()
    t[0] = 1.0
    assert tb.allow() and not tb.allow()
    # circuit breaker
    t = [0.0]
    cb = CircuitBreaker(threshold=2, cooldown=10, clock=lambda: t[0])
    def boom(): raise ConnectionError
    for _ in range(2):
        try: cb.call(boom)
        except ConnectionError: pass
    try:
        cb.call(lambda: "ok"); raise AssertionError
    except RuntimeError:
        pass
    t[0] = 11
    assert cb.call(lambda: "ok") == "ok" and cb.failures == 0
    # streaming
    seen = []
    assert asyncio.run(collect(fake_llm_stream("hello big world"), seen.append)) == "hello big world "
    assert seen == ["hello ", "big ", "world "]
    # puzzles from the page
    grid = [[0] * 3] * 3; grid[0][0] = 1
    assert grid == [[1, 0, 0]] * 3
    g = (x for x in range(3)); list(g)
    assert list(g) == []
    def f():
        try: return "try"
        finally: return "finally"
    assert f() == "finally"
    a = [1, 2]; b = a; b += [3]
    assert a == [1, 2, 3]
    t1 = (1, 2); t2 = t1; t2 += (3,)
    assert t1 == (1, 2)
    assert 0.1 + 0.2 != 0.3 and math.isclose(0.1 + 0.2, 0.3)
    print("all examples passed")


if __name__ == "__main__":
    _tests()
