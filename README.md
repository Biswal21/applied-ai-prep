# Applied AI prep

Visual study notes for working on LLM-powered products. Each page is a single HTML file with animated SVG diagrams; open it in a browser.

| Page | What's in it |
|---|---|
| [Applied_AI_Fundamentals.html](Applied_AI_Fundamentals.html) | How LLMs work, vocabulary, model selection, prompting, RAG vs fine-tuning vs long context, tool use and agents, cost and latency, evals, safety, production checklist, streaming chat UI, a ChatGPT-style token streaming design (SSE backend + React hook), new-joiner questions and interview answers. |
| [Python_Agentic_AI_Prep.html](Python_Agentic_AI_Prep.html) | Python fundamentals (objects, closures, generators, decorators, context managers, OOP/MRO, GIL and asyncio, typing/Pydantic, InterviewBit rapid-fire, tricky outputs) and agentic AI (agent anatomy, tools from type hints, agent loop from scratch, memory, RAG, workflow patterns, MCP, frameworks, reliability, evals and safety), LLD machine coding, project designs, classic AI/ML basics and interview answers. |
| [examples.py](examples.py) | Every tested code block on the Python page, with asserts. Run: `python examples.py` (Python 3.11+, standard library only). |
| [sse.test.mjs](sse.test.mjs) | The SSE parser from the streaming design, with a test that splits events across network chunks. Run: `node sse.test.mjs` (Node 18+). |

**View the pages:** enable GitHub Pages for this repo, or clone it and open the HTML file locally.

Model names, prices and context sizes change often; check the provider's docs before quoting numbers.
