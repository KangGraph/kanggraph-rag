"""One bounded retry policy for every paid provider call: caption, embedding, extraction, answer.

One initial call plus at most three retries, and only for a transient provider failure: a timeout,
a dropped connection, a 5xx, or a 429. Every other 4xx (bad parameters, auth, unknown model) is the
request's own fault and fails immediately, because a retry would only repeat it. The ceiling is set
by the observed failure rate, not by taste: run 09 failed 8 of 56 caption attempts (~14%) and
exhausted a three-attempt ceiling once, and at 14% per attempt that ceiling leaves ~0.27% per
caption - about 1.6 expected fatal stalls over a run's ~600 captions. A fourth attempt takes that
to ~0.23 and a fifth to ~0.03; four removes nearly all of the risk for one extra 8-16 s window.

Each path decides its own transient classification and raises an error carrying the verdict, so this
module never matches message text: a timeout or dropped connection never reached the model, a 5xx
means the provider was momentarily unable to serve, and a 429 is the provider asking for a slower
pace - all three can clear on their own.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

ATTEMPTS = 4

# Jittered wait before retry 2, retry 3 and retry 4. Run 06's outage hit 11 concurrent captions
# inside one second, and immediate retries re-hit the same outage, so retrying later matters more
# than retrying again. The spread keeps a pool from retrying in lockstep and re-creating the burst,
# and every bound is far below the 180 s caption timeout, so a retry still fits inside one bounded
# call.
DELAYS = ((1.0, 2.0), (4.0, 8.0), (8.0, 16.0))

sleep: Callable[[float], None] = time.sleep
jitter: Callable[[], float] = random.random


class RetryableError(RuntimeError):
    """A failed call whose error already carries whether another attempt can clear it."""

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


def backoff(attempt: int) -> float:
    """Jittered seconds to wait before the next attempt, given the attempt that just failed."""
    low, high = DELAYS[attempt - 1]
    return low + (high - low) * jitter()


def run[T](attempt_once: Callable[[int], T], *, backoff_multiplier: int = 1) -> T:
    """Run ``attempt_once(attempt)`` until it succeeds, a failure is fatal, or the ceiling.

    ``attempt`` counts from 1, so each attempt can be its own tracked call with its own usage. A
    failure must carry ``retryable``: a transient one waits a jittered backoff before the next
    attempt, anything else is re-raised on the spot. A first-attempt success never waits.
    """
    attempt = 1
    while True:
        try:
            return attempt_once(attempt)
        except Exception as error:
            if not getattr(error, "retryable", False) or attempt >= ATTEMPTS:
                raise
            sleep(backoff(attempt) * backoff_multiplier)
            attempt += 1
