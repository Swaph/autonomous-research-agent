"""
agent.py - Autonomous Web Research & Reporting Agent

Architecture: ReAct (Reasoning + Acting) loop backed by OpenAI tool-calling.

Guardrails
----------
  MAX_STEPS   : Hard cap on ReAct iterations (prevents infinite loops).
  MAX_TOKENS  : Cumulative token budget across all LLM calls (prevents cost runaway).

On guardrail trigger the agent is forced to synthesise a final report immediately
using only the information already gathered.

Usage
-----
    python agent.py                        # interactive prompt
    python agent.py "Quantum computing"    # topic via CLI argument
"""

from __future__ import annotations

import json
import os
import re
import sys
import textwrap
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from tools import web_search_tool, fetch_page_content

load_dotenv()

# ─── Hard guardrails ───────────────────────────────────────────────────────────
MAX_STEPS: int = 5          # maximum ReAct loop iterations
MAX_TOKENS: int = 4_000     # cumulative token budget across all LLM calls
LLM_MODEL: str = "gpt-4o-mini"
LLM_MAX_OUTPUT_TOKENS: int = 1_500  # per-call output cap
# ──────────────────────────────────────────────────────────────────────────────

# ─── Tool schema for OpenAI function-calling ──────────────────────────────────
_TOOL_DEFINITIONS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "web_search_tool",
            "description": (
                "Search the web for information on a topic. "
                "Returns up to 3 results, each with a title, URL, and snippet. "
                "Use this first to discover relevant URLs before fetching page content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Specific, focused search query (max ~10 words).",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page_content",
            "description": (
                "Fetch and extract the main text content from a single web page. "
                "Use URLs discovered via web_search_tool. Returns cleaned article text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Fully qualified URL (must start with https://).",
                    }
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
]

# ─── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are an autonomous research agent operating in a strict ReAct (Reasoning + Acting) loop.

## Your Mission
Thoroughly research a given topic and produce a comprehensive, well-structured Markdown report.

## ReAct Loop Protocol
Each turn you MUST follow this exact sequence:

1. **Thought:** Reason step-by-step about what you still need to know and why.
2. **Action:** Call exactly one tool (web_search_tool or fetch_page_content).
3. **Observation:** (Provided automatically - do not write this yourself.)
4. Repeat until you have gathered sufficient evidence.

## Error Recovery
- If a tool returns an `error` field, acknowledge it briefly and try a different query or URL.
- If content appears malformed (binary, garbled HTML, paywalled), note it and move on.
- Never retry the exact same failed call. Adapt and continue.

## Final Report Format
When you have enough information (or are instructed to stop), produce a Markdown report with:

```
# Research Report: <Topic>

## Executive Summary
<2–3 paragraph overview of the topic and your key findings>

## Key Findings
<Bullet points with the most important facts, each citing a source URL>

## Detailed Analysis
### <Section 1>
### <Section 2>
### <Section N>

## Conclusions & Implications
<Synthesis of findings, future outlook, open questions>

## Sources
<Numbered list of all URLs consulted>
```

Be thorough, cite sources, and prioritise accuracy over brevity.
"""


# ─── Custom exceptions ─────────────────────────────────────────────────────────
class GuardrailViolation(Exception):
    """Raised when a hard guardrail limit is breached."""


# ─── Agent ─────────────────────────────────────────────────────────────────────
class ResearchAgent:
    """
    Autonomous research agent using the ReAct pattern.

    Attributes:
        topic:           The research topic provided by the user.
        steps_taken:     Number of ReAct iterations completed.
        total_tokens:    Cumulative tokens consumed across all LLM calls.
        tool_calls_log:  Ordered record of every tool call and its result.
    """

    def __init__(self, topic: str) -> None:
        if not topic or not topic.strip():
            raise ValueError("Research topic must be a non-empty string.")

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Copy .env.example to .env and add your key."
            )

        self.topic: str = topic.strip()
        self.client: OpenAI = OpenAI(api_key=api_key)
        self.messages: list[dict[str, Any]] = []
        self.steps_taken: int = 0
        self.total_tokens: int = 0
        self.tool_calls_log: list[dict[str, Any]] = []

    # ── Token accounting ───────────────────────────────────────────────────────
    def _accumulate_tokens(self, usage: Any) -> None:
        """Add tokens from a response usage object; raise if budget exceeded."""
        if usage is None:
            return
        self.total_tokens += getattr(usage, "total_tokens", 0)
        if self.total_tokens > MAX_TOKENS:
            raise GuardrailViolation(
                f"Token budget exhausted: {self.total_tokens:,} > {MAX_TOKENS:,}. "
                "Forcing immediate report synthesis."
            )

    # ── Tool dispatcher ────────────────────────────────────────────────────────
    def _dispatch_tool(self, name: str, raw_args: str) -> str:
        """
        Parse tool arguments, call the appropriate mock function, and return
        a JSON string suitable for inserting into the conversation as a tool
        result.  All exceptions are caught and surfaced as error payloads so
        the agent can recover gracefully rather than crashing.
        """
        # 1. Parse arguments JSON
        try:
            args: dict = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError as exc:
            err = {"error": f"Could not parse tool arguments: {exc}",
                   "recovery": "Re-issue the tool call with valid JSON arguments."}
            return json.dumps(err)

        # 2. Dispatch
        try:
            if name == "web_search_tool":
                result = web_search_tool(args.get("query", ""))
            elif name == "fetch_page_content":
                result = fetch_page_content(args.get("url", ""))
            else:
                result = {"error": f"Unknown tool '{name}'."}
        except Exception as exc:  # noqa: BLE001
            result = {
                "error": f"Unexpected tool error in '{name}': {exc}",
                "recovery": "Proceed with information already gathered.",
            }

        # 3. Log and surface warnings
        if isinstance(result, dict):
            if "error" in result:
                print(f"    [Tool WARNING] {name}: {result['error']}")
            elif "warning" in result:
                print(f"    [Tool WARNING] {name}: {result['warning']}")

        return json.dumps(result, ensure_ascii=False)

    # ── LLM call ───────────────────────────────────────────────────────────────
    def _call_llm(self, *, allow_tools: bool = True) -> Any:
        """
        Call the LLM with the current message history.

        Args:
            allow_tools: When False, the model is forced to reply in plain text
                         (used when synthesising the final report).

        Returns:
            The ``choices[0].message`` object from the OpenAI response.

        Raises:
            GuardrailViolation: If the cumulative token budget is exceeded.
            APIError / RateLimitError / APIConnectionError: Propagated to caller.
        """
        kwargs: dict[str, Any] = {
            "model": LLM_MODEL,
            "messages": self.messages,
            "temperature": 0.3,
            "max_tokens": LLM_MAX_OUTPUT_TOKENS,
        }
        if allow_tools:
            kwargs["tools"] = _TOOL_DEFINITIONS
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        self._accumulate_tokens(response.usage)
        return response.choices[0].message

    # ── Main loop ──────────────────────────────────────────────────────────────
    def run(self) -> str:
        """
        Execute the full ReAct loop and return the final Markdown report string.
        """
        _banner(f'Research Agent Starting - "{self.topic}"')
        print(f"  Model      : {LLM_MODEL}")
        print(f"  Max steps  : {MAX_STEPS}")
        print(f"  Max tokens : {MAX_TOKENS:,}")
        print()

        # Initialise conversation
        self.messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Research the following topic thoroughly and produce a "
                    f"comprehensive report:\n\n**{self.topic}**"
                ),
            },
        ]

        final_report: str | None = None

        try:
            # ── ReAct loop ─────────────────────────────────────────────────────
            while self.steps_taken < MAX_STEPS:
                self.steps_taken += 1
                step_label = f"Step {self.steps_taken}/{MAX_STEPS}"
                print(f"[{step_label}] Reasoning…")

                try:
                    message = self._call_llm(allow_tools=True)
                except (RateLimitError, APIConnectionError, APIError) as api_err:
                    print(f"  [API Error] {api_err} - attempting graceful stop.")
                    break

                # ── Case A: No tool call → agent has produced its final answer ──
                if not message.tool_calls:
                    if message.content and message.content.strip():
                        print(f"  → Agent finished reasoning without tool call.\n")
                        final_report = message.content.strip()
                    else:
                        print(f"  → Empty response received; stopping loop.\n")
                    break

                # ── Case B: One or more tool calls ────────────────────────────
                # Append the assistant turn (contains tool_calls metadata)
                self.messages.append(message)

                for tc in message.tool_calls:
                    tool_name = tc.function.name
                    print(f"  → Tool : {tool_name}")
                    _truncated_args = tc.function.arguments[:120]
                    print(f"    Args : {_truncated_args}{'…' if len(tc.function.arguments) > 120 else ''}")

                    observation = self._dispatch_tool(tool_name, tc.function.arguments)

                    # Preview the observation in console output
                    preview = observation[:200] + ("…" if len(observation) > 200 else "")
                    print(f"    Obs  : {preview}\n")

                    # Record for provenance
                    self.tool_calls_log.append({
                        "step": self.steps_taken,
                        "tool": tool_name,
                        "args": tc.function.arguments,
                        "observation_preview": preview,
                    })

                    # Feed observation back into the conversation
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": observation,
                    })

            # ── Step limit reached without a final report ──────────────────────
            if final_report is None:
                final_report = self._force_synthesis(reason="step limit reached")

        except GuardrailViolation as gv:
            print(f"\n  [GUARDRAIL] {gv}")
            final_report = self._force_synthesis(reason="token budget exhausted")

        _banner("Agent Complete")
        print(f"  Steps used : {self.steps_taken}/{MAX_STEPS}")
        print(f"  Tokens used: {self.total_tokens:,}/{MAX_TOKENS:,}")
        print(f"  Tool calls : {len(self.tool_calls_log)}")
        print()

        return final_report or _fallback_report(self.topic)

    # ── Forced synthesis ───────────────────────────────────────────────────────
    def _force_synthesis(self, *, reason: str) -> str:
        """
        Inject a directive into the conversation and call the LLM with tools
        disabled so it is forced to produce a plain-text Markdown report from
        whatever information has already been gathered.
        """
        print(f"\n  [Force Synthesis] Reason: {reason}")
        self.messages.append({
            "role": "user",
            "content": (
                "STOP calling tools. "
                f"You have hit a guardrail ({reason}). "
                "Using ONLY the information you have already gathered, "
                "write the complete, well-structured Markdown research report RIGHT NOW. "
                "Do not reference tool names or guardrails in the report itself."
            ),
        })

        try:
            synthesis_msg = self._call_llm(allow_tools=False)
            return (synthesis_msg.content or "").strip() or _fallback_report(self.topic)
        except (GuardrailViolation, APIError, RateLimitError, APIConnectionError) as exc:
            print(f"  [Force Synthesis Error] {exc}")
            return _fallback_report(self.topic, note=str(exc))


# ─── Helpers ───────────────────────────────────────────────────────────────────
def _banner(text: str) -> None:
    width = max(len(text) + 4, 60)
    print("─" * width)
    print(f"  {text}")
    print("─" * width)


def _fallback_report(topic: str, note: str = "") -> str:
    """Minimal safe-fallback report when synthesis itself fails."""
    timestamp = datetime.now().isoformat(timespec="seconds")
    note_section = f"\n\n> **Note:** Report generation was interrupted: {note}" if note else ""
    return textwrap.dedent(f"""\
        # Research Report: {topic}

        > *This report was generated as an emergency fallback due to an API or guardrail error.*
        > *Generated: {timestamp}*{note_section}

        ## Summary
        The agent attempted to research **{topic}** but was unable to complete the full
        ReAct loop due to an unexpected interruption. Partial tool results may be available
        in the agent's `tool_calls_log` attribute.

        ## Recommendation
        Re-run the agent with a higher token budget or check your OpenAI API key and quota.
    """)


def _slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len]


# ─── Report persistence ────────────────────────────────────────────────────────
def save_report(agent: ResearchAgent, report: str) -> str:
    """
    Write the final report to a timestamped Markdown file.

    Returns the file path of the saved report.
    """
    slug = _slugify(agent.topic)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{slug}_{timestamp}.md"

    frontmatter = textwrap.dedent(f"""\
        ---
        title: "Research Report - {agent.topic}"
        generated: "{datetime.now().isoformat(timespec='seconds')}"
        model: "{LLM_MODEL}"
        steps_used: {agent.steps_taken}
        steps_max: {MAX_STEPS}
        tokens_used: {agent.total_tokens}
        tokens_max: {MAX_TOKENS}
        tool_calls: {len(agent.tool_calls_log)}
        ---

        """)

    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(frontmatter + report + "\n")

    return filename


# ─── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    # Topic can come from CLI argument or interactive prompt
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:]).strip()
    else:
        try:
            topic = input("Enter research topic: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(0)

    if not topic:
        print("Error: no research topic provided.")
        sys.exit(1)

    agent = ResearchAgent(topic)
    report = agent.run()

    filepath = save_report(agent, report)
    print(f"Report saved → {filepath}\n")

    separator = "─" * 60
    print(separator)
    print(report)
    print(separator)


if __name__ == "__main__":
    main()
