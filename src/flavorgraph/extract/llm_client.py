"""Anthropic SDK wrapper for paper extraction."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import anthropic
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from flavorgraph.extract.parser import parse_response, ExtractionParseError
from flavorgraph.extract.prompts import SYSTEM_PROMPT, make_user_prompt
from flavorgraph.extract.schemas import ExtractionResult
from flavorgraph.tracing import APICallEvent, compute_cost

if TYPE_CHECKING:
    from flavorgraph.tracing import APICallObserver

logger = logging.getLogger(__name__)


class ExtractionClient:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-4-5-20250301",
        max_tokens: int = 4096,
        observers: list[APICallObserver] | None = None,
    ):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._observers = observers or []
        self._iteration_id: int | None = None
        self._loop_run_id: int | None = None

    def set_loop_context(
        self, iteration_id: int | None = None, loop_run_id: int | None = None,
    ) -> None:
        """Set loop context for tracing. Called by FeedbackLoop per iteration."""
        self._iteration_id = iteration_id
        self._loop_run_id = loop_run_id

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, max=60),
        retry=retry_if_exception_type(anthropic.APIStatusError),
    )
    def extract(self, paper_text: str, doi: str) -> ExtractionResult:
        """Send paper text to Claude and return structured extraction."""
        truncated = self._truncate(paper_text, max_chars=100_000)
        user_msg = make_user_prompt(truncated, doi)
        prompt_for_trace = f"[system]\n{SYSTEM_PROMPT}\n\n[user]\n{user_msg[:2000]}..."

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )

        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens
        logger.info(
            "Extraction for %s: %d in / %d out tokens",
            doi, response.usage.input_tokens, response.usage.output_tokens,
        )

        text = response.content[0].text
        cost = compute_cost(self.model, response.usage.input_tokens,
                            response.usage.output_tokens)

        # Parse and notify observers
        status = "success"
        error_msg = None
        try:
            result = parse_response(text, doi)
        except ExtractionParseError as e:
            status = "parse_error"
            error_msg = str(e)
            self._notify(cost, response, prompt_for_trace, text, doi, status, error_msg)
            raise

        self._notify(cost, response, prompt_for_trace, text, doi, status, error_msg)
        return result

    def _truncate(self, text: str, max_chars: int) -> str:
        """Truncate paper text, keeping abstract + methods + results preferentially."""
        if len(text) <= max_chars:
            return text

        # Try to find section boundaries
        sections = {"abstract": "", "methods": "", "results": "", "discussion": ""}
        current_section = "abstract"
        lines = text.split("\n")

        section_keywords = {
            "abstract": ["abstract"],
            "methods": ["method", "materials and methods", "experimental"],
            "results": ["results", "results and discussion"],
            "discussion": ["discussion", "conclusion"],
        }

        section_lines: dict[str, list[str]] = {k: [] for k in sections}

        for line in lines:
            lower = line.strip().lower()
            for sec, keywords in section_keywords.items():
                if any(lower.startswith(kw) or lower == kw for kw in keywords):
                    current_section = sec
                    break
            section_lines[current_section].append(line)

        # Priority: abstract > results > methods > discussion
        result_parts = []
        budget = max_chars
        for sec in ["abstract", "results", "methods", "discussion"]:
            sec_text = "\n".join(section_lines[sec])
            if len(sec_text) <= budget:
                result_parts.append(sec_text)
                budget -= len(sec_text)
            else:
                result_parts.append(sec_text[:budget])
                break

        return "\n\n".join(result_parts)

    def _notify(self, cost, response, prompt_text, response_text, doi, status, error_msg):
        if not self._observers:
            return
        event = APICallEvent(
            model=self.model,
            call_type="extraction",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=cost,
            prompt_text=prompt_text,
            response_text=response_text,
            status=status,
            error_message=error_msg,
            paper_doi=doi,
            iteration_id=self._iteration_id,
            loop_run_id=self._loop_run_id,
        )
        for obs in self._observers:
            obs.on_api_call(event)

    def get_usage_summary(self) -> dict:
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }
