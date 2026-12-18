from dataclasses import dataclass

import asyncpg


@dataclass
class DatabaseContext:
    """One open Postgres transaction."""

    connection: asyncpg.Connection
