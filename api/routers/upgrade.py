from fastapi import APIRouter, HTTPException

from api.schemas import ScanFinding, ScanRequest, ScanResponse
from upgrade_analyzer.scan import scan_source

router = APIRouter(prefix="/upgrade", tags=["upgrade"])


@router.post("/scan", response_model=ScanResponse)
def scan(req: ScanRequest) -> ScanResponse:
    try:
        findings = scan_source(req.source, filename=req.filename)
    except SyntaxError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_python", "line": exc.lineno, "message": exc.msg},
        ) from exc

    return ScanResponse(
        filename=req.filename,
        package="pydantic",
        from_version="1",
        to_version="2",
        findings=[
            ScanFinding.model_validate(finding, from_attributes=True) for finding in findings
        ],
    )
