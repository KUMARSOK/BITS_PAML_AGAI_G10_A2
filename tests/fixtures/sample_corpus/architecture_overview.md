# Group G10 Multimodal RAG Architecture Overview

For Part A, the end-to-end P95 latency must remain under 90 seconds (FR3).
DoS rate limiting and input/output guardrails must complete under 6 seconds (FR4).

[DIAGRAM: HLD Flow] Query -> Input Guardrail -> Short-Term Memory -> Hybrid Multimodal Retrieval -> Prompt Synthesizer -> Citation Check -> Grounded Answer.
