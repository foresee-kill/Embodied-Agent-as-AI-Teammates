"""Astra strategic planning through the OpenAI Responses API."""

import asyncio
import json

import httpx

from .astra_planner import (ADVISORY_PLANNER_INSTRUCTIONS, PLAN_SCHEMA,
                            PLANNER_INSTRUCTIONS, PlannerError, validate_plan)


OPENAI_BASE_URL = "https://token.xiexy.net"


class OpenAIPlannerClient:
    backend = "openai_responses"

    def __init__(self, output, api_key, model, timeout, effort, plan_mode):
        self.model = model
        self.timeout = timeout
        self.effort = effort
        self.instructions = ADVISORY_PLANNER_INSTRUCTIONS if plan_mode == "advisory" else PLANNER_INSTRUCTIONS
        self.directory = output / "planner"
        self.directory.mkdir(exist_ok=True)
        (self.directory / "plan.schema.json").write_text(json.dumps(PLAN_SCHEMA, indent=2), encoding="utf-8")
        self.http = httpx.AsyncClient(base_url=OPENAI_BASE_URL, timeout=timeout,
                                      headers={"Authorization": f"Bearer {api_key}"})

    async def plan(self, request_id, payload):
        request = {
            "model": self.model, "store": False,
            "reasoning": {"effort": self.effort},
            "instructions": self.instructions,
            "input": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            "text": {"format": {"type": "json_schema", "name": "strategic_plan",
                                "strict": True, "schema": PLAN_SCHEMA}},
        }
        (self.directory / f"request-{request_id:04d}.json").write_text(
            json.dumps(request, ensure_ascii=False), encoding="utf-8")
        try:
            response = await asyncio.wait_for(self.http.post("responses", json=request), self.timeout)
        except (httpx.TimeoutException, asyncio.TimeoutError):
            raise PlannerError("openai_timeout") from None
        except httpx.HTTPError:
            raise PlannerError("openai_transport_error") from None
        if response.status_code in (400, 401, 402, 403, 404, 422):
            raise RuntimeError(f"OpenAI planning unavailable: HTTP {response.status_code}. Check API root, key, model and permissions.")
        if response.status_code != 200:
            raise PlannerError(f"openai_http_{response.status_code}")
        try:
            data = response.json()
            if data.get("status") != "completed":
                raise PlannerError("openai_incomplete_response")
            text = "".join(part["text"] for item in data["output"] if item.get("type") == "message"
                           for part in item["content"] if part.get("type") == "output_text")
            tokens = data.get("usage") or {}
            counts = {"input_tokens": tokens.get("input_tokens"), "output_tokens": tokens.get("output_tokens"),
                      "cached_input_tokens": (tokens.get("input_tokens_details") or {}).get("cached_tokens"),
                      "reasoning_output_tokens": (tokens.get("output_tokens_details") or {}).get("reasoning_tokens")}
            usage = {k: v for k, v in counts.items() if type(v) is int and v >= 0}
        except (ValueError, KeyError, TypeError, AttributeError):
            raise PlannerError("openai_invalid_response") from None
        result = {"model": self.model, "provider_model": data.get("model"),
                  "usage": usage, "plan": {}}
        try:
            raw = json.loads(text)
            targets = payload["state"].get("navigation", {}).get("targets")
            result["plan"] = validate_plan(raw, payload.get("action_catalog"),
                                           {t["id"] for t in targets} if targets is not None else None)
        except ValueError:
            result["validation_error"] = "invalid_plan_json"
        except PlannerError as exc:
            result["validation_error"] = str(exc)
        if text:
            (self.directory / f"plan-{request_id:04d}.json").write_text(text, encoding="utf-8")
        return result

    async def close(self):
        await self.http.aclose()
