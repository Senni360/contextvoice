"""Bound explicit review clicks to actual server-issued alternatives.

No sent-message/edit inference, transcript logs, audio persistence, or cloud calls.
Only aggregate acknowledgements leave the review endpoint.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime


class ReviewTickets:
    def __init__(self, memory, *, ttl=1800.0, capacity=16):
        self.memory, self.ttl, self.capacity = memory, ttl, capacity
        self._tickets = OrderedDict()
        self._lock = threading.Lock()

    def issue(self, result, context):
        if self.memory is None:
            return None
        slots = {}
        for index, span in enumerate(result.rich.spans):
            for candidate_index, candidate in enumerate(span.candidates):
                if candidate.text != span.heard and candidate.text.strip() and span.heard.strip():
                    slots[("rich", index, candidate_index)] = (span.heard, candidate.text)
        for index, decision in enumerate(result.proposals):
            span = decision.get("span", decision)
            heard, proposed = span.get("heard"), span.get("proposed")
            if isinstance(heard, str) and isinstance(proposed, str) and heard.strip() and proposed.strip() and heard != proposed:
                slots[("proposal", index, 0)] = (heard, proposed)
        ticket = secrets.token_urlsafe(24)
        with self._lock:
            now = time.monotonic()
            for key, value in list(self._tickets.items()):
                if value[0] < now:
                    del self._tickets[key]
            self._tickets[ticket] = (now + self.ttl, slots, dict(context), {})
            while len(self._tickets) > self.capacity:
                self._tickets.popitem(last=False)
        return ticket

    def submit(self, payload):
        from contextvoice.context.personal_memory import ReviewAction

        if self.memory is None:
            raise LookupError("Explicit review memory is disabled")
        allowed = {"result_id", "event_id", "span_kind", "span_index", "candidate_index", "action"}
        if not isinstance(payload, dict) or set(payload) != allowed:
            raise ValueError("Expected one explicit alternative review action")
        if payload["action"] not in {"accept", "reject", "clear"}:
            raise ValueError("action must be accept, reject, or clear")
        if any(type(payload[k]) is not int or payload[k] < 0 for k in ("span_index", "candidate_index")):
            raise ValueError("Invalid review alternative index")
        if any(not isinstance(payload[k], str) or not 1 <= len(payload[k]) <= 128 for k in ("result_id", "event_id", "span_kind")):
            raise ValueError("Invalid review identifier")
        key = (payload["span_kind"], payload["span_index"], payload["candidate_index"])
        # Serialize the click and its scoped write so ticket replacement cannot race it.
        with self._lock:
            ticket = self._tickets.get(payload["result_id"])
            if ticket is None or ticket[0] < time.monotonic():
                raise LookupError("Review result expired; transcribe again")
            if key not in ticket[1]:
                raise ValueError("Alternative was not offered by this server")
            heard, intended = ticket[1][key]
            slot = f"{payload['result_id']}:{key[0]}:{key[1]}:{key[2]}"
            previous = ticket[3].get(payload["event_id"])
            signature = (key, payload["action"])
            if previous is not None:
                if previous[0] != signature:
                    raise ValueError("Conflicting review event")
                return self.memory.ingest([previous[1]])
            event = ReviewAction(event_id=payload["event_id"], source="review_panel",
                                 action=payload["action"], heard=heard, intended=intended,
                                 reviewed_at=datetime.now(UTC).isoformat(),
                                 context=ticket[2], review_id=slot)
            ticket[3][payload["event_id"]] = (signature, event)
            if len(ticket[3]) > 256:
                del ticket[3][next(iter(ticket[3]))]
            return self.memory.ingest([event])


def install_review_routes(app, tickets):
    from fastapi import HTTPException, Request
    from starlette.concurrency import run_in_threadpool

    # Resolve Request eagerly: FastAPI cannot resolve a local future annotation.
    async def review_action(request: Request):
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 4096:
                raise HTTPException(413, "Review action is too large")
            body.extend(part)
        try:
            payload = json.loads(body)
            report = await run_in_threadpool(tickets.submit, payload)
        except LookupError:
            raise HTTPException(409, "Review memory disabled or result expired") from None
        except (ValueError, TypeError):
            raise HTTPException(422, "Invalid explicit review action") from None
        except Exception:  # noqa: BLE001 - provider/native payloads may contain private inputs
            raise HTTPException(500, "Unable to save review action") from None
        return {"status": "saved", **report}

    review_action.__annotations__["request"] = Request
    app.post("/review/actions")(review_action)
