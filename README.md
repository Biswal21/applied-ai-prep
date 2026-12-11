# Applied AI prep

Visual study notes for working on LLM-powered products. Each page is a single HTML file with animated SVG diagrams; open it in a browser.

| Page | What's in it |
|---|---|
| [Applied_AI_Fundamentals.html](Applied_AI_Fundamentals.html) | How LLMs work, vocabulary, model selection, prompting, RAG vs fine-tuning vs long context, tool use and agents, cost and latency, evals, safety, production checklist, streaming chat UI, a ChatGPT-style token streaming design (SSE backend + React hook), new-joiner questions and interview answers. |
| [sse.test.mjs](sse.test.mjs) | The SSE parser from the streaming design, with a test that splits events across network chunks. Run: `node sse.test.mjs` (Node 18+). |

**View the pages:** enable GitHub Pages for this repo, or clone it and open the HTML file locally.

Model names, prices and context sizes change often; check the provider's docs before quoting numbers.
