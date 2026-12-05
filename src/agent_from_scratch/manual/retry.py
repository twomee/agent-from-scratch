"""Part 6: retry temporary LLM failures, with backoff. Stop at once on permanent ones.

A wrapper, not code inside the loop: the loop only knows "the LLM call failed". How hard to try
before that is a separate decision, so it lives here, and tests can inject `sleep`.
"""

import time
from collections.abc import Callable

from agent_from_scratch.manual.llm import LLMError

ATTEMPTS = 3
BASE_DELAY_SECONDS = 1.0  # then 2s, 4s: a struggling server gets room to recover


def with_retries[F: Callable[..., dict]](
    llm: F,
    *,
    attempts: int = ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> F:
    """The same llm function, but a retryable LLMError is retried up to `attempts` times.

    A permanent error (retryable=False) is raised on the first try. When the attempts run out,
    the last error is raised: the caller decides what "gave up" means.
    """

    def call(*args, **kwargs):
        for attempt in range(1, attempts + 1):
            try:
                return llm(*args, **kwargs)
            except LLMError as error:
                if not error.retryable or attempt == attempts:
                    raise
                sleep(base_delay * 2 ** (attempt - 1))  # exponential backoff: 1s, 2s, 4s...
        raise AssertionError("unreachable")  # pragma: no cover

    return call  # type: ignore[return-value]
