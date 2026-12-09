"""Query parameters shared by the API and dashboard routers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Query

# A list longer than the whole eligible base is meaningless; cap k to keep responses bounded.
# Annotated (not a Query default) so the endpoints stay callable as plain functions with k omitted.
ListSize = Annotated[
    int | None,
    Query(ge=1, le=1000, description="list length; defaults to the configured capacity"),
]
