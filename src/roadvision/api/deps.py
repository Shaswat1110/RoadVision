from typing import Annotated

from fastapi import Depends, Request

from roadvision.api.artifacts import Artifacts
from roadvision.api.service import AnalysisService


def _service(request: Request) -> AnalysisService:
    return request.app.state.service


def _artifacts(request: Request) -> Artifacts:
    return request.app.state.artifacts


Service = Annotated[AnalysisService, Depends(_service)]
Data = Annotated[Artifacts, Depends(_artifacts)]
