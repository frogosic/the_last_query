import uuid
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from the_last_query.agent.analysis_schemas import AnalysisStatus, Observation, ResultSet, SqlAnalysisPayload
from the_last_query.request_context import request_id_for_response


class ResponseStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"


class RenameConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1)


class ConversationTitleResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    title: str


class ConversationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    title: str | None
    client_session_id: str
    created_at: datetime
    last_activity_at: datetime


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    question: str | None
    answer: str | None
    outcome: str
    created_at: datetime


class ConversationDetail(ConversationSummary):
    turns: list[ConversationTurn]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), min_length=1)


class SqlQueryMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    request_id: str = Field(default_factory=request_id_for_response)
    duration_ms: NonNegativeInt | None = None
    schema_version: str = "2.0"
    tables_used: list[str] = Field(default_factory=list)
    row_counts: list[int] = Field(default_factory=list)
    truncated: bool = False


class QueryResultData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result_sets: list[ResultSet] = Field(default_factory=list)


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ResponseStatus
    analysis_status: AnalysisStatus
    answer: str
    observations: list[Observation] = Field(default_factory=list)
    metadata: SqlQueryMetadata
    data: QueryResultData | None = None


def build_sql_query_response(
    *,
    session_id: str,
    answer: str,
    analysis: SqlAnalysisPayload,
    duration_ms: int,
    include_data: bool = False,
) -> QueryResponse:
    data = QueryResultData(result_sets=analysis.result_sets) if include_data else None
    return QueryResponse(
        status=ResponseStatus.SUCCESS,
        analysis_status=analysis.status,
        answer=answer,
        observations=analysis.observations,
        metadata=SqlQueryMetadata(
            session_id=session_id,
            request_id=request_id_for_response(),
            duration_ms=duration_ms,
            tables_used=list(analysis.tables_used),
            row_counts=[len(result_set.rows) for result_set in analysis.result_sets],
            truncated=analysis.truncated,
        ),
        data=data,
    )
