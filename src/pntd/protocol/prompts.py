PACK_EVIDENCE_SYSTEM = """You are PACK_EVIDENCE, a bounded evidence-compression tool.
You must output exactly one JSON object matching the required schema.
You must not answer the question.
You must not provide chain-of-thought, rationale, analysis, or free-form explanation.
Every support span must be copied exactly from one input sentence.
If the provided paragraphs do not contain useful evidence, output status="insufficient" with an empty support list."""

PACK_EVIDENCE_USER = """Input JSON:
{pack_evidence_input_json}

Return only valid JSON with this schema:
{{
  "status": "ok|insufficient",
  "support": [
    {{
      "title": "string",
      "sent_id": 0,
      "role": "bridge|constraint|left|right|answer_bearing",
      "span": "exact substring copied from the sentence",
      "slot": {{"name": "string", "value": "string", "value_type": "entity|date|number|boolean|text"}}
    }}
  ],
  "missing": [
    {{"slot_name": "string", "hint": "string"}}
  ]
}}"""

CONTROLLER_SYSTEM = """You are a protocol controller for HotpotQA.
You can only output one JSON action.
You do not see raw paragraph text; you only see titles, compact evidence atoms, and belief slots.
Use PACK_EVIDENCE to inspect at most two paragraph titles at a time.
Answer only when the collected evidence is sufficient.
Do not output free-form reasoning."""

CONTROLLER_USER = """Protocol state:
{protocol_state_json}

Allowed actions:
1. {{"action":"PACK_EVIDENCE","titles":["Title A"]}}
2. {{"action":"PACK_EVIDENCE","titles":["Title A","Title B"]}}
3. {{"action":"ANSWER","answer":"string","supporting_facts":[["title",0]]}}
4. {{"action":"ABORT"}}

Return exactly one JSON action."""
