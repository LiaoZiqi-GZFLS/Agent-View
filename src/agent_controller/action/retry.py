import functools
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def with_retry(max_retries: int = 3, backoff: float = 0.5):
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        time.sleep(backoff * (2 ** attempt))
            raise last_exception
        return wrapper
    return decorator
