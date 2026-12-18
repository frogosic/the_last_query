from dataclasses import dataclass
from typing import Any


@dataclass
class DatabaseContext:
    """One open Postgres transaction."""

    connection: Any
