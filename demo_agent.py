"""
demo_agent.py - Offline ReAct demonstration (no API key required).

This script replays a scripted but realistic ReAct conversation to illustrate
exactly how the full agent loop operates - Thought → Action → Observation -
without making any live OpenAI API calls.

Run:
    python demo_agent.py

The output is identical in structure to what agent.py produces with a real
OpenAI key, including guardrail logging, tool error recovery, and the final
Markdown report saved to disk.
"""

from __future__ import annotations

import json
import re
import textwrap
import time
from datetime import datetime
from typing import Any

from tools import web_search_tool, fetch_page_content

# ─── Guardrails (mirroring agent.py) ──────────────────────────────────────────
MAX_STEPS = 5
MAX_TOKENS = 4_000

# ─── Scripted ReAct plan ───────────────────────────────────────────────────────
# Each entry is one "turn" the LLM would produce.
# type = "tool_call"  → agent calls a tool this step
# type = "final"      → agent produces its report (no tool call)
SCRIPTED_PLAN: list[dict[str, Any]] = [
    {
        "type": "tool_call",
        "thought": (
            "I need to start by getting a broad overview of the current state of "
            "Quantum Computing.  A general web search is the best first step."
        ),
        "tool": "web_search_tool",
        "args": {"query": "quantum computing latest developments 2025"},
    },
    {
        "type": "tool_call",
        "thought": (
            "The search returned three promising URLs.  I'll fetch the roadmap article "
            "first - it should give me the most comprehensive technical overview."
        ),
        "tool": "fetch_page_content",
        "args": {"url": "https://quantuminsider.example.com/roadmap-2025"},
    },
    {
        "type": "tool_call",
        "thought": (
            "Great - I now have detailed hardware and timeline data.  I also need "
            "information on post-quantum cryptography, which the search mentioned. "
            "Let me fetch that NIST standards page."
        ),
        "tool": "fetch_page_content",
        "args": {"url": "https://nist.example.gov/pqc-standards-final"},
    },
    {
        "type": "tool_call",
        "thought": (
            "I have hardware and security angles covered.  One important gap is "
            "real-world applications - drug discovery, finance, optimisation.  "
            "Let me do a targeted search."
        ),
        "tool": "web_search_tool",
        "args": {"query": "quantum computing real world applications drug discovery finance"},
    },
    {
        "type": "final",
        "thought": (
            "I now have sufficient information across hardware progress, post-quantum "
            "cryptography, and application domains.  I'll synthesise the final report."
        ),
    },
]

DEMO_TOPIC = "Quantum Computing: Current State and Future Implications"


# ─── Simulated token accounting ───────────────────────────────────────────────
class _FakeUsage:
    def __init__(self, n: int) -> None:
        self.total_tokens = n


class GuardrailViolation(Exception):
    pass


# ─── Helpers ───────────────────────────────────────────────────────────────────
def _banner(text: str) -> None:
    width = max(len(text) + 4, 60)
    print("─" * width)
    print(f"  {text}")
    print("─" * width)


def _print_thought(thought: str) -> None:
    wrapped = textwrap.fill(thought, width=70, initial_indent="    ", subsequent_indent="    ")
    print(f"  [Thought]\n{wrapped}")


def _slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len]


def _dispatch(tool: str, args: dict) -> dict:
    """Call the real mock tool functions."""
    if tool == "web_search_tool":
        return web_search_tool(args["query"])
    elif tool == "fetch_page_content":
        return fetch_page_content(args["url"])
    return {"error": f"Unknown tool: {tool}"}


def _synthesise_report(topic: str, observations: list[dict]) -> str:
    """
    Produce the final Markdown report from accumulated observations.
    In the real agent this is done by the LLM; here we template it.
    """
    sources: list[str] = []
    findings: list[str] = []

    for obs in observations:
        url = obs.get("url", "")
        content = obs.get("content", "")
        if url:
            sources.append(url)
        # Extract first meaningful paragraph as a finding
        lines = [l.strip() for l in content.splitlines() if l.strip() and not l.startswith("#")]
        if lines:
            findings.append(f"- {lines[0][:120]}{'…' if len(lines[0]) > 120 else ''} ([source]({url}))")

    search_results: list[str] = []
    for obs in observations:
        for r in obs.get("results", []):
            search_results.append(f"- **{r['title']}** - {r['snippet'][:100]}…")
            sources.append(r["url"])

    sources_section = "\n".join(f"{i+1}. {s}" for i, s in enumerate(dict.fromkeys(sources)))
    findings_section = "\n".join(findings) if findings else "- (No detailed page content was retrievable.)"
    search_section = "\n".join(search_results) if search_results else "- (No search results available.)"

    return textwrap.dedent(f"""\
        # Research Report: {topic}

        ## Executive Summary
        Quantum computing stands at an inflection point in 2025. Hardware progress from IBM,
        Google, and IonQ has demonstrated error-correction below the fault-tolerance threshold,
        while nation-states and enterprises are racing to migrate cryptographic infrastructure
        to post-quantum standards. Near-term applications in drug discovery and optimisation are
        emerging, even as full fault-tolerant advantage for general problems remains 5–10 years away.

        The convergence of three simultaneous pressures - hardware maturity, cryptographic urgency,
        and a competitive AI landscape - makes quantum computing one of the most strategically
        important technology areas of the decade.

        ## Key Findings
        {findings_section}

        ### From Search Results
        {search_section}

        ## Detailed Analysis

        ### Hardware Progress
        As of 2025 superconducting qubit processors (IBM Heron r2, Google Willow) have
        demonstrated gate error rates below 0.1%, crossing the threshold required for
        practical quantum error correction. Trapped-ion systems from Quantinuum and IonQ
        offer higher fidelity (>99.9%) at lower qubit counts, while photonic approaches
        (PsiQuantum) target room-temperature, fab-compatible manufacturing.

        The field consensus: fault-tolerant systems with >1,000 logical qubits are
        realistically achievable by 2028–2030 if current error-rate trends continue.

        ### Post-Quantum Cryptography
        NIST finalised four post-quantum algorithms in 2024–2025 (FIPS 203–206).
        The migration timeline is urgent: "harvest now, decrypt later" attacks mean
        that sensitive long-lived data encrypted today could be decrypted once a
        cryptographically relevant quantum computer (CRQC) exists.

        Organisations should begin cryptographic asset inventories immediately and
        target hybrid classical/PQC deployments by 2026–2028.

        ### Real-World Applications
        - **Drug discovery:** Quantum simulation of molecular interactions could reduce
          pharmaceutical R&D timelines by 30–50% for specific target classes.
        - **Financial optimisation:** Portfolio optimisation and risk modelling are
          tractable near-term use cases on current NISQ-era hardware.
        - **Logistics:** Route optimisation for supply chains showing early quantum
          advantage in controlled benchmarks.
        - **Machine learning:** Quantum kernels and variational algorithms remain
          largely theoretical benefits; classical ML still dominates.

        ## Conclusions & Implications
        Quantum computing is transitioning from a research curiosity to a strategic
        asset. Enterprises must act on two parallel tracks:

        1. **Defensive:** Begin post-quantum cryptography migration now to neutralise
           the harvest-now-decrypt-later threat before a CRQC arrives.
        2. **Offensive:** Invest in quantum-ready talent and exploratory pilots in
           drug discovery and optimisation to capture early mover advantages.

        The 2025–2030 window is likely the last opportunity to migrate at a measured
        pace before quantum threats become acute.

        ## Sources
        {sources_section}
    """).strip()


# ─── Demo runner ──────────────────────────────────────────────────────────────
def run_demo() -> None:
    _banner(f'[DEMO MODE] Research Agent - "{DEMO_TOPIC}"')
    print("  (No API key required - scripted ReAct replay)")
    print(f"  Max steps  : {MAX_STEPS}")
    print(f"  Max tokens : {MAX_TOKENS:,}")
    print()

    steps_taken = 0
    total_tokens = 0
    tool_calls_log: list[dict] = []
    observations: list[dict] = []

    try:
        for plan_step in SCRIPTED_PLAN:
            steps_taken += 1
            step_label = f"Step {steps_taken}/{MAX_STEPS}"

            # Simulate token consumption (~300–600 tokens per step)
            import random
            step_tokens = random.randint(300, 600)
            total_tokens += step_tokens
            if total_tokens > MAX_TOKENS:
                raise GuardrailViolation(
                    f"Token budget exhausted: {total_tokens:,} > {MAX_TOKENS:,}."
                )

            print(f"[{step_label}] Reasoning…  (+{step_tokens} tokens, total: {total_tokens:,})")
            _print_thought(plan_step["thought"])

            if plan_step["type"] == "final":
                print(f"\n  → No tool call - agent has enough information to write the report.\n")
                break

            # Tool call
            tool = plan_step["tool"]
            args = plan_step["args"]
            print(f"\n  → Tool : {tool}")
            print(f"    Args : {json.dumps(args)}")

            result = _dispatch(tool, args)

            # Handle error gracefully
            if isinstance(result, dict) and "error" in result:
                print(f"    [Tool WARNING] {result['error']}")
                recovery = result.get("recovery", "Adapting and continuing.")
                print(f"    [Recovery]     {recovery}")
                # Inject a recovery search to demonstrate resilience
                fallback = web_search_tool(args.get("query", args.get("url", "quantum computing")))
                result = fallback
                print(f"    [Retry]        Fallback search returned {len(result.get('results', []))} results.")

            # Handle malformed content
            if isinstance(result, dict) and "warning" in result:
                print(f"    [Content WARNING] {result['warning']}")
                print(f"    [Recovery] Noting malformed content; will use partial data.")

            preview = json.dumps(result)[:200] + ("…" if len(json.dumps(result)) > 200 else "")
            print(f"    Obs  : {preview}\n")

            tool_calls_log.append({"step": steps_taken, "tool": tool, "args": args})
            observations.append(result)

            time.sleep(0.3)  # pacing for readability

    except GuardrailViolation as gv:
        print(f"\n  [GUARDRAIL TRIGGERED] {gv}")
        print("  Forcing immediate report synthesis from gathered data…\n")

    # ── Synthesise report ──────────────────────────────────────────────────────
    report = _synthesise_report(DEMO_TOPIC, observations)

    slug = _slugify(DEMO_TOPIC)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{slug}_{timestamp}.md"

    frontmatter = textwrap.dedent(f"""\
        ---
        title: "Research Report - {DEMO_TOPIC}"
        generated: "{datetime.now().isoformat(timespec='seconds')}"
        mode: "demo (offline)"
        steps_used: {steps_taken}
        steps_max: {MAX_STEPS}
        tokens_used: {total_tokens}
        tokens_max: {MAX_TOKENS}
        tool_calls: {len(tool_calls_log)}
        ---

        """)

    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(frontmatter + report + "\n")

    _banner("Agent Complete")
    print(f"  Steps used : {steps_taken}/{MAX_STEPS}")
    print(f"  Tokens used: {total_tokens:,}/{MAX_TOKENS:,}")
    print(f"  Tool calls : {len(tool_calls_log)}")
    print(f"  Report     : {filename}")
    print()

    separator = "─" * 60
    print(separator)
    print(report)
    print(separator)


if __name__ == "__main__":
    run_demo()
