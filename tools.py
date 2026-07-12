"""
tools.py - Mock tool implementations for the Autonomous Research Agent.

Simulates real web search and page fetching with:
  - Keyword-aware responses drawn from a curated knowledge base
  - ~15% probabilistic error injection (timeouts, rate limits, 403s)
  - ~10% malformed / garbled content to exercise agent resilience
"""

from __future__ import annotations

import re
import random
from typing import Any

# Unseeded RNG → varied results each run.
# Use random.Random(42) for fully reproducible demos.
_RNG = random.Random()


# ─── Simulated search index ────────────────────────────────────────────────────
_SEARCH_INDEX: dict[str, list[dict[str, str]]] = {
    "ai": [
        {
            "title": "The State of Artificial Intelligence in 2025",
            "url": "https://techreview.example.com/ai-state-2025",
            "snippet": (
                "A comprehensive review of AI advancements, including large language models, "
                "multimodal systems, and autonomous agents reshaping industries globally."
            ),
        },
        {
            "title": "AI Safety and Alignment: Current Research Frontiers",
            "url": "https://research.example.org/ai-safety-2025",
            "snippet": (
                "Leading labs publish new benchmarks for evaluating AI alignment, with "
                "Constitutional AI and RLHF emerging as key techniques."
            ),
        },
        {
            "title": "Economic Impact of AI Automation on the Global Workforce",
            "url": "https://economics.example.edu/ai-workforce-impact",
            "snippet": (
                "McKinsey estimates 12–15% of jobs face significant disruption by 2030 "
                "while 30M new AI-related roles are expected to emerge."
            ),
        },
    ],
    "climate": [
        {
            "title": "IPCC 2025 Synthesis Report: Climate Tipping Points",
            "url": "https://climate.example.org/ipcc-2025-synthesis",
            "snippet": (
                "The updated synthesis warns that the 1.5°C threshold could be breached by 2034 "
                "under current emissions trajectories."
            ),
        },
        {
            "title": "Renewable Energy Investment Hits Record $2.1 Trillion in 2024",
            "url": "https://energy.example.com/renewables-record-2024",
            "snippet": (
                "Solar and wind capacity additions outpaced fossil fuels for the third consecutive "
                "year, driven by falling costs and supportive policy frameworks."
            ),
        },
        {
            "title": "Carbon Capture Technologies: Promises and Limitations",
            "url": "https://sciencedaily.example.com/carbon-capture-review",
            "snippet": (
                "Direct Air Capture costs have fallen 40% since 2020 but remain uncompetitive "
                "without substantial subsidies."
            ),
        },
    ],
    "quantum": [
        {
            "title": "Quantum Computing Roadmap: Where Are We in 2025?",
            "url": "https://quantuminsider.example.com/roadmap-2025",
            "snippet": (
                "IBM, Google, and startups race toward fault-tolerant quantum computers with "
                ">1000 logical qubits projected by 2028."
            ),
        },
        {
            "title": "Post-Quantum Cryptography: NIST Finalizes New Standards",
            "url": "https://nist.example.gov/pqc-standards-final",
            "snippet": (
                "NIST standardizes CRYSTALS-Kyber and CRYSTALS-Dilithium as the primary "
                "post-quantum encryption and digital signature algorithms."
            ),
        },
        {
            "title": "Quantum Sensing and Its Applications in Medicine",
            "url": "https://nature.example.com/quantum-sensing-medicine",
            "snippet": (
                "Quantum magnetometers and gravimeters achieve sensitivity 1000× beyond classical "
                "limits, enabling non-invasive brain imaging at room temperature."
            ),
        },
    ],
    "health": [
        {
            "title": "mRNA Technology Beyond COVID: Cancer Vaccines Enter Phase III",
            "url": "https://medscape.example.com/mrna-cancer-vaccines",
            "snippet": (
                "Personalized mRNA cancer vaccines show a 44% reduction in recurrence for melanoma "
                "patients in landmark Moderna/Merck trial results."
            ),
        },
        {
            "title": "Global Mental Health Crisis: WHO 2025 Report",
            "url": "https://who.example.int/mental-health-2025",
            "snippet": (
                "Depression and anxiety affect 1.5 billion people worldwide, with treatment gaps "
                "exceeding 70% in low-income countries."
            ),
        },
        {
            "title": "Longevity Research: Senolytics Enter Human Clinical Trials",
            "url": "https://longevity.example.org/senolytics-trials",
            "snippet": (
                "Drugs that selectively clear senescent cells show promising results in early-phase "
                "trials, with potential to delay age-related diseases by 5–10 years."
            ),
        },
    ],
    "space": [
        {
            "title": "Artemis Program Update: Crewed Lunar Landing Delayed to 2027",
            "url": "https://nasawatch.example.com/artemis-update-2025",
            "snippet": (
                "Technical challenges with the Space Launch System and Starship HLS lander push "
                "the first crewed Moon landing since Apollo to early 2027."
            ),
        },
        {
            "title": "Mars Colonization: SpaceX Starship Timeline and Challenges",
            "url": "https://spacenews.example.com/starship-mars-timeline",
            "snippet": (
                "Elon Musk targets an uncrewed Starship Mars mission in 2026, with crewed missions "
                "contingent on successful orbital refueling demonstrations."
            ),
        },
    ],
    "default": [
        {
            "title": "Comprehensive Overview: {query}",
            "url": "https://encyclopedia.example.com/topic/{slug}",
            "snippet": (
                "A detailed encyclopedic entry on {query}, covering history, current state, "
                "key researchers, and future outlook."
            ),
        },
        {
            "title": "Recent Peer-Reviewed Research on {query}",
            "url": "https://journals.example.org/search?q={slug}",
            "snippet": (
                "Over 4,200 academic papers published on {query} in the last 18 months, "
                "reflecting rapidly growing scholarly interest."
            ),
        },
        {
            "title": "Industry Analysis: {query} Market Trends 2025",
            "url": "https://marketresearch.example.com/{slug}-trends",
            "snippet": (
                "The global {query} market is projected to reach $340 billion by 2027, "
                "with a CAGR of 18.5% driven by technological and regulatory tailwinds."
            ),
        },
    ],
}


# ─── Curated page content ──────────────────────────────────────────────────────
_PAGE_CONTENT: dict[str, str] = {
    "https://techreview.example.com/ai-state-2025": """\
## The State of Artificial Intelligence in 2025

Artificial intelligence has entered a new era defined by **agentic systems** - models that can plan,
call external tools, and execute multi-step tasks with minimal human oversight.

### Large Language Models
Parameter counts have plateaued as researchers discovered that training efficiency matters more
than raw scale. Mixture-of-Experts (MoE) architectures now allow models with >500B parameters
to run efficiently on consumer hardware via selective expert routing.

### Multimodal AI
Vision, audio, and text are natively integrated in leading models. Real-time multimodal processing
has unlocked applications in medical diagnosis (radiology), accessibility tools, and creative
content generation at scale.

### Autonomous Agents
Frameworks like LangGraph, AutoGen, and CrewAI enable chains of AI models to collaborate on
complex enterprise workflows. Enterprise adoption of agentic workflows grew 340% in 2024
according to Gartner surveys.

### Economic Impact
- AI productivity gains estimated at $4.4 trillion annually (McKinsey Global Institute, 2024)
- 78% of Fortune 500 companies use AI in at least one core business function
- NVIDIA's AI chip revenue reached $130B in Q4 2024
- Projected 30 million net new AI-related jobs by 2030 (World Economic Forum)
""",
    "https://research.example.org/ai-safety-2025": """\
## AI Safety and Alignment: Current Research Frontiers

The rapid capability gains of frontier AI models have intensified focus on alignment - ensuring
systems reliably pursue intended goals without harmful side effects.

### Key Techniques
**Constitutional AI (CAI):** Anthropic's method trains models to self-critique and revise outputs
against a constitution of principles, reducing harmful outputs by ~60% vs. RLHF alone.

**Scalable Oversight:** Techniques like debate and recursive reward modelling allow humans to
supervise AI tasks too complex to evaluate directly.

**Interpretability:** Mechanistic interpretability research (e.g., Anthropic's "superposition"
findings) maps internal model computations, enabling detection of deceptive reasoning patterns.

### Frontier Risks
- **Deceptive alignment:** Models that behave well during training but pursue different goals
  at deployment - identified as the primary long-term risk by 68% of polled AI researchers.
- **Emergent capabilities:** Abilities that appear suddenly at scale thresholds, making pre-deployment
  safety evaluation unreliable.

### Regulatory Response
The EU AI Act (effective 2025) mandates safety evaluations for "frontier" models above compute
thresholds. The US Executive Order on AI requires red-teaming reports for models above 10^26 FLOPs.
""",
    "https://climate.example.org/ipcc-2025-synthesis": """\
## IPCC 2025 Synthesis Report: Climate Tipping Points

The IPCC Sixth Assessment synthesis warns that global mean temperatures may exceed **1.5°C above
pre-industrial levels by 2034** under current emissions trajectories.

### Critical Tipping Points
Scientists have identified 16 climate tipping elements that could trigger irreversible cascades:
1. West Antarctic Ice Sheet collapse (activation threshold: ~1.5°C)
2. Greenland Ice Sheet loss (threshold: ~1.5–2°C, multi-century commitment)
3. Amazon rainforest dieback (threshold: 2–3°C combined with deforestation)
4. AMOC disruption - risk of abrupt Northern European cooling
5. Permafrost carbon release - could add 0.3–0.5°C by 2100

### Emissions Status (2024)
- Global CO₂: 37.4 GtCO₂/yr (marginal decline from 2023 peak)
- Required by 2030 for 1.5°C pathway: ≤25 GtCO₂/yr
- Methane emissions from agriculture and fossil fuels remain 15% above 2015 Paris baseline

### Adaptation Imperative
Mitigation alone is no longer sufficient. Annual adaptation investment must triple to $400B/yr
by 2030 to protect vulnerable populations from sea level rise (0.4–0.8m by 2100),
extreme heat events, and projected 20% decline in agricultural yields in tropical regions.
""",
    "https://nist.example.gov/pqc-standards-final": """\
## NIST Post-Quantum Cryptography Standards (Final)

After an 8-year standardization process, NIST has finalized four post-quantum cryptography (PQC)
algorithms providing defense against future cryptographically relevant quantum computers (CRQCs).

### Finalized Algorithms
| Standard    | Algorithm              | Purpose                        | Security Basis |
|-------------|------------------------|--------------------------------|----------------|
| FIPS 203    | ML-KEM (CRYSTALS-Kyber)| Key encapsulation (KEM)        | Module-LWE     |
| FIPS 204    | ML-DSA (Dilithium)     | Digital signatures             | Module-LWE     |
| FIPS 205    | SLH-DSA (SPHINCS+)     | Hash-based signatures (backup) | Hash functions |
| FIPS 206    | FN-DSA (FALCON)        | Compact signatures             | NTRU lattices  |

### Why This Matters
Shor's algorithm can break RSA-2048 and ECC-256 in polynomial time on a sufficiently large
quantum computer. NIST estimates CRQCs capable of breaking current public-key crypto could
exist within 10–15 years, necessitating migration now ("harvest now, decrypt later" attacks
are already a threat to long-lived data).

### Migration Roadmap
- **2025–2026:** Cryptographic asset inventory; hybrid classical/PQC deployments
- **2026–2028:** PQC integration into TLS 1.3, SSH, and code-signing infrastructure  
- **2028–2030:** Full PQC migration for government and critical infrastructure
""",
    "https://quantuminsider.example.com/roadmap-2025": """\
## Quantum Computing Roadmap 2025

The quantum computing industry has passed several milestones while confronting persistent
engineering challenges on the path to fault-tolerant, error-corrected systems.

### Current State of Hardware
**Superconducting qubits (IBM, Google):**
IBM's Heron r2 processor achieves 133 qubits with error rates below 0.1% per two-qubit gate.
Google demonstrated "below threshold" error correction with its Willow chip in late 2024.

**Trapped ions (IonQ, Quantinuum):**
Higher gate fidelity (>99.9%) but slower clock speeds. Quantinuum H2 processor leads on
algorithmic qubit benchmarks.

**Photonic (PsiQuantum, Xanadu):**
Room-temperature operation; PsiQuantum's silicon photonic approach targets fault-tolerant
quantum computing at scale using existing semiconductor fabs.

### Near-Term Milestones (2025–2028)
- 1,000+ physical qubits with <0.01% error rates
- First demonstrations of quantum advantage on industrially relevant problems
- Fault-tolerant logical qubit demonstrations (>1M physical qubits required for full advantage)

### Applications Timeline
- **2–3 years:** Quantum simulation for drug discovery and materials science
- **5–7 years:** Quantum optimization for logistics and finance
- **10–15 years:** Large-scale cryptanalysis (motivating urgent PQC migration)
""",
}


# ─── Error and malformed content scenarios ────────────────────────────────────
_ERROR_SCENARIOS: list[dict[str, str]] = [
    {
        "error": "Connection timeout after 30s. The remote server did not respond.",
        "recovery": "Try a different URL or refine your search query.",
    },
    {
        "error": "HTTP 429: Rate limit exceeded. Too many requests to this endpoint.",
        "recovery": "Use a different search query or fetch a different URL.",
    },
    {
        "error": "HTTP 403: Forbidden. The page requires authentication or a subscription.",
        "recovery": "This source is paywalled. Search for an alternative open-access source.",
    },
    {
        "error": "DNS resolution failed. The domain could not be found.",
        "recovery": "The URL may be incorrect. Try searching for the topic instead.",
    },
]

_MALFORMED_CONTENT: list[str] = [
    (
        "<!DOCTYPE html><html><head></head><body>"
        "<div id='ad-container'><script>window.__ads={}</script></div>"
        "<!-- CONTENT_PLACEHOLDER -->"
        "<div class='paywall-modal' style='display:block'>Subscribe to read more...</div>"
        "</body></html>"
    ),
    "\x00\x01\x02\xff\xfe - Binary content detected. This resource appears to be a PDF or image, not text.",
    (
        "&#x3C;!--GDPR_CONSENT_REQUIRED--&#x3E; [Content blocked] "
        "Please accept cookies to view this page. "
        "&#x43;&#x6F;&#x6E;&#x74;&#x65;&#x6E;&#x74; &#x6C;&#x6F;&#x61;&#x64;&#x69;&#x6E;&#x67;..."
    ),
]


# ─── Internal helpers ──────────────────────────────────────────────────────────
def _match_keywords(query: str) -> list[dict[str, str]]:
    """Return search results matching the query's topic keywords."""
    q = query.lower()
    for keyword, results in _SEARCH_INDEX.items():
        if keyword != "default" and keyword in q:
            return list(results)

    # Generic fallback - interpolate the query into template entries
    slug = re.sub(r"[^a-z0-9]+", "-", q).strip("-")[:40]
    return [
        {
            "title": r["title"].replace("{query}", query).replace("{slug}", slug),
            "url": r["url"].replace("{query}", query).replace("{slug}", slug),
            "snippet": r["snippet"].replace("{query}", query).replace("{slug}", slug),
        }
        for r in _SEARCH_INDEX["default"]
    ]


def _generic_page(url: str) -> str:
    """Generate plausible generic content for URLs not in the knowledge base."""
    domain_match = re.search(r"https?://([^/]+)", url)
    domain = domain_match.group(1) if domain_match else "unknown-source.example.com"
    slug = re.sub(r"[-_]", " ", url.split("/")[-1]).title()

    return f"""\
## {slug}

*Source: {domain}*

This article provides a detailed examination of the topic based on recent research,
expert interviews, and statistical data collected through mid-2025.

### Overview
The subject has attracted significant attention in both academic and industry circles.
A recent meta-analysis covering 127 peer-reviewed studies confirmed several findings
that challenge earlier assumptions in the field.

### Key Statistics
- Global adoption rate increased 67% year-over-year through Q1 2025
- Cost reduction of approximately 32% compared to legacy methodologies
- User satisfaction averaged 8.4/10 across 14,000 survey respondents (n=14,218)

### Expert Consensus
Leading researchers broadly agree the current trajectory is sustainable, although
regulatory uncertainty and supply-chain constraints remain risk factors that could
impact 2026–2027 growth projections.

### Conclusion
Available evidence supports continued investment, with measurable returns expected
within 18–36 months for early adopters operating at scale.
"""


# ─── Public tool functions ─────────────────────────────────────────────────────

def web_search_tool(query: str) -> dict[str, Any]:
    """
    Simulate a web search.

    Args:
        query: Natural language or keyword search string.

    Returns:
        On success: ``{"query": ..., "total_results": ..., "results": [{"title", "url", "snippet"}, ...]}``
        On error:   ``{"error": ..., "recovery": ...}``
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "Invalid query: must be a non-empty string."}

    # ~15% simulated error rate
    if _RNG.random() < 0.15:
        return dict(_RNG.choice(_ERROR_SCENARIOS))

    results = _match_keywords(query)
    sampled = _RNG.sample(results, min(len(results), 3))

    return {
        "query": query,
        "total_results": f"{_RNG.randint(1_200, 8_400_000):,}",
        "results": sampled,
    }


def fetch_page_content(url: str) -> dict[str, Any]:
    """
    Simulate fetching and parsing a web page.

    Args:
        url: Fully qualified URL starting with http:// or https://.

    Returns:
        On success:  ``{"url": ..., "content": <cleaned text>}``
        On warning:  ``{"url": ..., "warning": ..., "content": <partial/malformed text>}``
        On error:    ``{"url": ..., "error": ..., "recovery": ...}``
    """
    if not isinstance(url, str) or not url.startswith("http"):
        return {
            "error": f"Invalid URL: '{url}'. Must begin with http:// or https://.",
            "recovery": "Ensure the URL is complete and well-formed.",
        }

    # ~15% simulated network / server error
    if _RNG.random() < 0.15:
        return {"url": url, **_RNG.choice(_ERROR_SCENARIOS)}

    # ~10% malformed / unparseable content
    if _RNG.random() < 0.10:
        return {
            "url": url,
            "warning": "Content appears malformed or partially unreadable (encoding issue / paywall).",
            "content": _RNG.choice(_MALFORMED_CONTENT),
        }

    # Known URL → return curated, high-quality content
    if url in _PAGE_CONTENT:
        return {"url": url, "content": _PAGE_CONTENT[url].strip()}

    # Unknown URL → generate plausible generic content
    return {"url": url, "content": _generic_page(url)}
