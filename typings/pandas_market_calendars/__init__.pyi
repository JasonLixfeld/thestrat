from collections.abc import Iterator
from datetime import date
from typing import Protocol

from pandas import Timestamp

class _Row(Protocol):
    def __contains__(self, key: str, /) -> bool: ...
    def __getitem__(self, key: str, /) -> Timestamp: ...

class _Schedule(Protocol):
    def iterrows(self) -> Iterator[tuple[object, _Row]]: ...

class _Calendar(Protocol):
    def schedule(self, *, start_date: date, end_date: date) -> _Schedule: ...

def get_calendar(name: str) -> _Calendar: ...
