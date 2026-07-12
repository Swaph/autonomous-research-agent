# Autonomous Web Research & Reporting Agent

An autonomous AI research agent built on the **ReAct (Reasoning + Acting)** agentic design pattern.  
The agent accepts any research topic, dynamically plans and executes tool calls in a loop, recovers from errors, and produces a structured Markdown report - all within strict code-level guardrails.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ResearchAgent                            │
│                                                                 │
│  User Topic ──► System Prompt + User Message                    │
│                         │                                       │
│                         ▼                                       │
│              ┌──────────────────────┐                           │
│              │   ReAct Loop (max 5) │◄─────────────────────┐   │
│              │                      │                       │   │
│              │  1. Thought (LLM)    │                       │   │
│              │  2. Action (tool)    │──► web_search_tool    │   │
│              │  3. Observation      │──► fetch_page_content │   │
│              │                      │         │             │   │
│              └──────────────────────┘         └─────────────┘   │
│                         │                                       │
│              Guardrails: MAX_STEPS=5, MAX_TOKENS=4,000          │
│                         │                                       │
│                         ▼                                       │
│              Force-Synthesis (if guardrail fires)               │
│                         │                                       │
│                         ▼                                       │
│              Structured Markdown Report (.md file)              │
└─────────────────────────────────────────────────────────────────┘
```

### Key design decisions

| Concern | Solution |
|---|---|
| ReAct loop | OpenAI tool-calling API - `Thought` is the model's reasoning, `Action` is a `tool_calls` response, `Observation` is a `tool` message |
| Step guardrail | `while steps_taken < MAX_STEPS` - on exhaustion, injects a directive to synthesise immediately |
| Token guardrail | Accumulated `response.usage.total_tokens` per call; raises `GuardrailViolation` above budget |
| Tool errors | Every dispatch wrapped in `try/except`; error payloads returned as JSON so the LLM can read and recover |
| Malformed content | `"warning"` key in tool response; LLM instructed to note and continue |
| Report persistence | YAML front-matter + Markdown body saved to `report_<slug>_<timestamp>.md` |

---

## Files

| File | Purpose |
|---|---|
| `agent.py` | Full OpenAI-powered ReAct agent - requires API key |
| `demo_agent.py` | Offline scripted replay - **no API key required**, identical output structure |
| `tools.py` | Mock `web_search_tool` and `fetch_page_content` with realistic data + error injection |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for environment variables |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2a. Run the offline demo (no API key needed)

```bash
python demo_agent.py
```

This replays a scripted ReAct conversation about **Quantum Computing**, calling the real mock
tool functions at every step so you can observe error recovery and guardrail firing live.

### 2b. Run the full agent (OpenAI API key required)

```bash
# Copy and edit the env file
copy .env.example .env
# Add your key: OPENAI_API_KEY=sk-...

# Interactive mode
python agent.py

# Or pass the topic directly
python agent.py "The future of mRNA vaccines"
```

---

## Guardrails Reference

```python
# agent.py - top of file
MAX_STEPS: int = 5          # Maximum ReAct loop iterations
MAX_TOKENS: int = 4_000     # Cumulative token budget across all LLM calls
LLM_MODEL: str = "gpt-4o-mini"
LLM_MAX_OUTPUT_TOKENS: int = 1_500   # Per-call output cap
```

**Step guardrail:** When `steps_taken == MAX_STEPS` and no final report exists, the agent
injects a user message instructing the LLM to synthesise a report immediately with tools
disabled (`allow_tools=False`).

**Token guardrail:** Every LLM response's `usage.total_tokens` is accumulated. If the budget
is exceeded, `GuardrailViolation` is raised, caught at the top of `run()`, and the same
forced-synthesis path is triggered.

---

## Mock Tools

### `web_search_tool(query: str) -> dict`

Searches a curated keyword-indexed database covering AI, climate, quantum computing, health,
and space. Unknown topics return plausible generic results.

- **~15%** chance of returning a simulated error (timeout / 429 / 403 / DNS failure).
- Returns: `{"query", "total_results", "results": [{"title", "url", "snippet"}]}`

### `fetch_page_content(url: str) -> dict`

Returns curated article text for known URLs; generates plausible generic content for unknown
URLs.

- **~15%** chance of a network/server error.
- **~10%** chance of malformed/garbled content (binary, paywall, encoding errors).
- Returns: `{"url", "content"}` | `{"url", "warning", "content"}` | `{"url", "error", "recovery"}`

---

## Example Output

```
────────────────────────────────────────────────────
  Research Agent Starting - "Quantum Computing"
────────────────────────────────────────────────────
  Model      : gpt-4o-mini
  Max steps  : 5
  Max tokens : 4,000

[Step 1/5] Reasoning…
  → Tool : web_search_tool
    Args : {"query": "quantum computing latest developments 2025"}
    Obs  : {"query": "quantum computing ...", "results": [...]}…

[Step 2/5] Reasoning…
  → Tool : fetch_page_content
    Args : {"url": "https://quantuminsider.example.com/roadmap-2025"}
    [Tool WARNING] HTTP 429: Rate limit exceeded.
    Obs  : {"error": "HTTP 429: Rate limit exceeded.", "recovery": "..."}…

[Step 3/5] Reasoning…
  → Tool : fetch_page_content
    Args : {"url": "https://nist.example.gov/pqc-standards-final"}
    Obs  : {"url": "...", "content": "## NIST Post-Quantum Cryptography..."}…
...
────────────────────────────────────────────────────
  Agent Complete
────────────────────────────────────────────────────
  Steps used : 5/5
  Tokens used: 3,847/4,000
  Tool calls : 5
  Report     : report_quantum_computing_20250712_143022.md
```

---

## Security Notes

- API keys are loaded exclusively from environment variables (`.env`) - never hardcoded.
- Tool outputs are treated as untrusted data; the LLM is instructed to recover from errors,
  not to execute or trust embedded instructions in tool results.
- No user-supplied data is interpolated into shell commands or file paths without sanitisation.
