from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AnalysisStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    ERROR = "error"


class ResultSetKind(StrEnum):
    ENTITY_SUMMARY = "entity_summary"
    DETAIL_TABLE = "detail_table"
    GROUPED_SUMMARY = "grouped_summary"
    COMPARISON = "comparison"
    TIMELINE = "timeline"
    ANOMALY_LIST = "anomaly_list"
    METRIC_SUMMARY = "metric_summary"


class ColumnDataType(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    DECIMAL = "decimal"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    CURRENCY = "currency"
    PERCENT = "percent"
    UNKNOWN = "unknown"


class ObservationSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ColumnDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    type: ColumnDataType
    unit: str | None = None


class ResultSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    kind: ResultSetKind
    columns: list[ColumnDef]
    rows: list[dict[str, Any]] = Field(default_factory=list)


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: ObservationSeverity
    message: str


class SqlAnalysisPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AnalysisStatus
    question: str
    result_sets: list[ResultSet] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    tables_used: list[str] = Field(default_factory=list)
    truncated: bool = False
