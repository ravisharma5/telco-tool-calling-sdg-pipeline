#!/usr/bin/env python3
"""Generate genuine multi-turn conversations for the multi_turn tier.

Background (2026-10-15): the multi_turn tier's seed scenarios define
`follow_up_prompts`, but sdg_hub's "MCP Server Distillation" flow -- the
only agentic/tool-use flow it ships -- is single-exchange only. Every
tier, including multi_turn, ran the identical single-exchange flow, which
meant the tool-coverage gate (sized for ALL of a multi-turn scenario's
tools) could never pass from one exchange alone: 0/3 multi_turn scenarios
produced a single example across 57 attempts in the 2026-10-14/15 run.

Rather than re-running the full (expensive) exploration + question-
generation pipeline, this script reuses the already-generated, already
quality-checked turn-1 data from that run's `multi_turn_coverage_failed.jsonl`
(each row already has a good question, a real tool_trace, and a complete
answer -- it just didn't cover every intended tool in one exchange) and
extends each one with real follow-up turns, replaying the conversation
through the same Langflow agent connector sdg_hub's AgentBlock uses
internally (traced via sdg_hub source, 2026-10-15):
  AgentBlock._process_row_sync() builds ChatAgentRequest(messages=...,
  context=ChatContext(conversation_id=...)) and calls connector.send().
  AgentResponseExtractorBlock._extract_text_from_messages() /
  _extract_tool_trace_from_messages() pull the final answer and the
  tool-call/tool-result messages out of the raw response. Reusing these
  exact (static) methods instead of reimplementing extraction keeps this
  script's output byte-compatible with what the real flow would have
  produced had it natively supported multi-turn conversations.

Output: a multi_turn_raw.jsonl-shaped file (same columns as every other
tier's raw output) where each kept row ALSO carries a `turns` column --
[{question, tool_trace, answer}, ...], one entry per turn -- which is
exactly the shape run-evaluation.py's _to_multi_turn_trace() already knows
how to serialize into genuine multi-turn OSFT data. The original
single-exchange question/tool_trace/answer columns are left untouched, so
single-turn.jsonl (which only ever looks at turn 1) is unaffected.

Usage:
    python -m sdg.scripts.run-multiturn-followup \\
        --input coverage_gate_failures/multi_turn_coverage_failed.jsonl \\
        --seeds sdg/config/seed-scenarios.yaml \\
        --output sdg/data/raw/multi_turn_raw.jsonl \\
        --rejected-output sdg/data/raw/multi_turn_still_failed.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

import yaml

from sdg_hub.core.blocks.agent.agent_block import (
    AgentBlock,
    ChatAgentMessage,
    ChatAgentRequest,
    ChatContext,
    ConnectorConfig,
    ConnectorRegistry,
)
from sdg_hub.core.blocks.agent.agent_response_extractor_block import (
    AgentResponseExtractorBlock,
)

# AgentBlock._build_messages() doesn't read `self` anywhere in its body (it's
# a pure function of `content`) -- confirmed via source inspection, 2026-10-15.
# Reused directly (rather than reimplemented) so tool-call/tool-result
# messages keep their name/tool_call_id/tool_calls fields exactly as the
# real flow would build them; a naive role+content-only reconstruction
# fails ChatAgentMessage's own validation ("Both 'name' and 'tool_call_id'
# must be provided for tool messages"), confirmed live.
_build_chat_messages = AgentBlock._build_messages.__get__(object())

from sdg.lib.retrying_http_client import patch_http_client_for_5xx_retry
from sdg.lib.trace_utils import extract_tool_names, normalize_tool_trace

# Same env-var-driven config the real flow uses (sdg/config/flow-training.yaml's
# agent_config) -- kept identical rather than re-guessed so this script talks
# to the exact same Langflow flow with the exact same auth/timeout behavior.
_DEFAULT_AGENT_URL = "http://langflow.example.com:7860/api/v1/run/<your-langflow-flow-id>"


def _build_turn1_messages(row: dict) -> list[dict]:
    """Reconstruct the exact message list AgentBlock's connector saw for turn 1.

    Mirrors AgentResponseExtractorBlock's extraction: the tool_trace column
    already holds every assistant(tool_calls)/tool message in order; the
    leading user question and the trailing plain-text assistant answer are
    separate columns that never made it into tool_trace (confirmed via
    AgentResponseExtractorBlock._extract_tool_trace_from_messages's filter:
    only assistant-with-tool_calls and tool-role messages are collected).
    """
    tool_trace = row.get("extract_agent_text_tool_trace") or []
    return (
        [{"role": "user", "content": row["question"]}]
        + list(tool_trace)
        + [{"role": "assistant", "content": row.get("extract_agent_text_text") or ""}]
    )


def _send_turn(connector, messages: list[dict]) -> dict:
    """Send a conversation and return the raw ChatAgentResponse dict.

    Same request shape as AgentBlock._process_row_sync(), reused directly.
    """
    built = _build_chat_messages(messages)
    request = ChatAgentRequest(
        messages=built,
        context=ChatContext(conversation_id=str(uuid.uuid4())),
    )
    response = connector.send(request)
    return response.model_dump()


def _tools_called_across_turns(turns: list[dict]) -> set[str]:
    """Union of tool names called across every turn's tool_trace."""
    called: set[str] = set()
    for turn in turns:
        trace = turn.get("tool_trace") or []
        called.update(extract_tool_names(normalize_tool_trace(trace)))
    return called


def _load_follow_ups(seeds_path: Path) -> dict[str, list[str]]:
    """Map multi_turn scenario_name -> its follow_up_prompts list."""
    config = yaml.safe_load(seeds_path.read_text())
    out: dict[str, list[str]] = {}
    for scenario in config["tiers"]["multi_turn"]["scenarios"]:
        out[scenario["name"]] = scenario.get("follow_up_prompts", [])
    return out


# Each multi_turn scenario's follow_up_prompts presuppose a specific action
# already happened in turn 1 (e.g. "the ticket I just created" only makes
# sense if a ticket was actually created). Since turn 1's question is
# question-generator output, not every candidate row's turn 1 actually did
# that -- confirmed live, 2026-10-15: multiturn_alarm_ticket_followup rows
# split roughly evenly across {listAlarm+retrieveAlarm}, {createTicket+
# listAlarm}, {createTicket+retrieveAlarm} target-tool combos, and only
# rows in the latter two groups produce a real "Ticket ID: NNNN" an agent
# can coherently be asked about afterward. Rows missing the prerequisite
# tool are skipped rather than forced through a follow-up that presupposes
# something that never happened -- that would train the model to respond
# confidently to a false premise, which is worse than no data.
#
# multiturn_perf_trend_followup needs no filter: all 20 candidate rows'
# turn-1 questions already cover both intended tools (verified live).
_SCENARIO_PREREQUISITES: dict[str, str] = {
    "multiturn_alarm_ticket_followup": "tmf621createTroubleTicket",
    "multiturn_analytics_interface_followup": "telecomshow_interfaces",
}


def _turn1_tools_called(row: dict) -> set[str]:
    trace = row.get("extract_agent_text_tool_trace") or []
    return set(extract_tool_names(normalize_tool_trace(trace)))


def meets_prerequisite(row: dict) -> bool:
    """True if turn 1 actually performed the action this scenario's
    follow-up(s) presuppose (see _SCENARIO_PREREQUISITES)."""
    required = _SCENARIO_PREREQUISITES.get(row.get("scenario_name"))
    if required is None:
        return True
    return required in _turn1_tools_called(row)


def process_row(row: dict, follow_ups: list[str], connector) -> tuple[dict, bool]:
    """Extend one turn-1 row with real follow-up turns.

    Returns (row_with_turns, passed_combined_coverage).
    """
    messages = _build_turn1_messages(row)
    turns = [
        {
            "question": row["question"],
            "tool_trace": row.get("extract_agent_text_tool_trace") or [],
            "answer": row.get("extract_agent_text_text") or "",
        }
    ]

    for prompt in follow_ups:
        messages.append({"role": "user", "content": prompt})
        raw_response = _send_turn(connector, messages)
        response_messages = raw_response.get("messages", [])

        text = AgentResponseExtractorBlock._extract_text_from_messages(response_messages)
        tool_trace = AgentResponseExtractorBlock._extract_tool_trace_from_messages(response_messages) or []

        turns.append({"question": prompt, "tool_trace": tool_trace, "answer": text or ""})
        # Continue the real conversation: append this turn's tool exchange +
        # final answer before the next follow-up, same structure as turn 1.
        messages = messages + list(tool_trace) + [{"role": "assistant", "content": text or ""}]

    out_row = dict(row)
    out_row["turns"] = turns

    intended = set(row.get("intended_tools") or [])
    called = _tools_called_across_turns(turns)
    passed = intended.issubset(called) if intended else True
    return out_row, passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="multi_turn_coverage_failed.jsonl (turn-1 attempts)")
    parser.add_argument("--seeds", default="sdg/config/seed-scenarios.yaml")
    parser.add_argument("--output", required=True, help="Where to write kept rows (multi_turn_raw.jsonl shape)")
    parser.add_argument("--rejected-output", default=None, help="Where to write rows that still fail combined coverage")
    parser.add_argument("--agent-url", default=os.environ.get("LANGFLOW_URL", _DEFAULT_AGENT_URL))
    parser.add_argument("--agent-api-key", default=os.environ.get("LANGFLOW_API_KEY"))
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    patch_http_client_for_5xx_retry()

    follow_ups_by_scenario = _load_follow_ups(Path(args.seeds))

    connector_class = ConnectorRegistry.get("langflow")
    connector = connector_class(
        config=ConnectorConfig(
            url=args.agent_url,
            api_key=args.agent_api_key,
            timeout=args.timeout,
            max_retries=3,
        )
    )

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    logger.info("Loaded %d turn-1 attempts from %s", len(rows), args.input)

    kept: list[dict] = []
    rejected: list[dict] = []
    for i, row in enumerate(rows):
        scenario = row.get("scenario_name")
        follow_ups = follow_ups_by_scenario.get(scenario)
        if follow_ups is None:
            logger.warning("Row %d: unknown scenario '%s', skipping", i, scenario)
            continue
        if not meets_prerequisite(row):
            logger.info(
                "Row %d (%s): turn 1 never called prerequisite tool '%s', "
                "skipping (follow-up would presuppose a false premise)",
                i, scenario, _SCENARIO_PREREQUISITES.get(scenario),
            )
            continue
        try:
            out_row, passed = process_row(row, follow_ups, connector)
        except Exception as exc:
            logger.warning("Row %d (%s): follow-up generation failed: %s", i, scenario, exc)
            continue
        if passed:
            kept.append(out_row)
            logger.info("Row %d (%s): PASSED combined coverage (%d turns)", i, scenario, len(out_row["turns"]))
        else:
            rejected.append(out_row)
            logger.info("Row %d (%s): still failed combined coverage", i, scenario)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    logger.info("Wrote %d passing rows to %s", len(kept), args.output)

    if args.rejected_output:
        Path(args.rejected_output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.rejected_output, "w") as f:
            for row in rejected:
                f.write(json.dumps(row) + "\n")
        logger.info("Wrote %d still-failing rows to %s", len(rejected), args.rejected_output)

    logger.info("Summary: %d/%d rows passed combined multi-turn coverage", len(kept), len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
