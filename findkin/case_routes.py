"""Authorized local routes for case reporting and human review."""
import base64
import binascii
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from ipaddress import ip_address
import json
import secrets
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.sqlite import insert
from starlette.concurrency import run_in_threadpool

from findkin.case_monitor import (
    Discovery, MonitoringState, ReporterNotice, check_reports, notify_after_review,
    opposite_records, reporter_inbox, reviewer_inbox, sms_outbox, start_write,
)
from findkin.case_store import Activity, Case, Link, STATUSES, TERMINAL, Tracking, Workspace, now, suggest


PHOTO_LIMIT = 4 * 1024 * 1024
MAX_ENCODED = 4 * ((PHOTO_LIMIT + 2) // 3)
PAGE_SIZE = 30
Kind = Literal["found", "missing"]
Status = Literal["Open", "Under Review", "Potentially Related", "Resolved", "Closed"]
Decision = Literal["Potentially Related", "Dismissed"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ReportInput(Input):
    kind: Kind
    name: str | None = Field(None, min_length=1, max_length=100)
    occurred: str = Field(min_length=10, max_length=40)
    age: int = Field(ge=0, le=120, strict=True)
    location: str = Field(min_length=2, max_length=160)
    clothing: str = Field("", max_length=500)
    distinguishing: str = Field("", max_length=500)
    notes: str = Field("", max_length=2000)
    contact: str = Field(min_length=3, max_length=220)
    consent: Literal[True]
    photo_base64: str | None = Field(None, min_length=4, max_length=MAX_ENCODED)

    @field_validator("consent", mode="before")
    @classmethod
    def affirmative(cls, value):
        if value is not True:
            raise ValueError("Confirm consent and authorization")
        return value

    @model_validator(mode="after")
    def date_and_name(self):
        if self.kind == "missing":
            if not self.name:
                raise ValueError("Enter a name or fictional demonstration name")
            event_date = date.fromisoformat(self.occurred)
            if self.occurred != event_date.isoformat():
                raise ValueError("Enter a calendar date")
        else:
            if self.name is not None:
                raise ValueError("Found reports do not have a name field")
            event_time = datetime.fromisoformat(self.occurred)
            if event_time.utcoffset() is None:
                raise ValueError("Include the timezone for the found time")
            if event_time > datetime.now(timezone.utc) + timedelta(minutes=5):
                raise ValueError("Enter a found time already observed")
            self.occurred = event_time.isoformat(timespec="minutes")
            event_date = event_time.date()
        if event_date > date.today() + timedelta(days=1):
            raise ValueError("Dates must describe events that have already occurred")
        return self


class UpdateInput(Input):
    status: Status


class NoteInput(Input):
    note: str = Field(min_length=1, max_length=1000)


class ReviewInput(NoteInput):
    related_id: str = Field(pattern=r"^FK-[A-F0-9]{16}$")
    decision: Decision
    mark_read: bool = Field(default=False, strict=True)


class DeleteInput(Input):
    confirmation: str = Field(pattern=r"^FK-[A-F0-9]{16}$")


class TrackInput(Input):
    case_id: str = Field(pattern=r"^FK-[A-F0-9]{16}$")
    token: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


def get_workspace(request: Request):
    workspace = getattr(request.app.state, "cases", None)
    if workspace is None:
        raise HTTPException(503, "The local case workspace is unavailable. Check the server log.")
    return workspace


def local_demo(workspace, request):
    if not workspace.demo_key or request.client is None or request.url.hostname not in {"127.0.0.1", "::1", "localhost"}:
        return False
    try:
        return ip_address(request.client.host).is_loopback
    except ValueError:
        return False


def authorize(request: Request, workspace: Annotated[Workspace, Depends(get_workspace)]):
    scheme, _, candidate = request.headers.get("authorization", "").partition(" ")
    expected = workspace.demo_key if local_demo(workspace, request) else workspace.key
    if expected is None or scheme.lower() != "bearer" or not secrets.compare_digest(candidate.encode(), expected.encode()):
        raise HTTPException(401, "Enter the reviewer workspace to access private reports.",
                            headers={"WWW-Authenticate": "Bearer"})
    return workspace


Available = Annotated[Workspace, Depends(get_workspace)]
Operator = Annotated[Workspace, Depends(authorize)]
router = APIRouter(prefix="/api/cases", tags=["local case workspace"])


@router.get("/config")
def case_config(workspace: Available, request: Request):
    return {"demo_reviewer": local_demo(workspace, request)}


@router.post("/demo/enter")
def enter_demo(workspace: Available, request: Request):
    if not local_demo(workspace, request):
        raise HTTPException(404, "Demo Reviewer Mode is not enabled here.")
    return {"reviewer_token": workspace.demo_key}


async def read_payload(request: Request, schema, limit=8192):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Expected a JSON request.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            raise HTTPException(413, "The report exceeds the upload limit.")
        payload.extend(chunk)
    try:
        return schema.model_validate_json(payload)
    except ValidationError as exc:
        details = []
        for issue in exc.errors(include_input=False, include_context=False, include_url=False):
            field = str(issue["loc"][0]).replace("_", " ").capitalize() if issue["loc"] else ""
            detail = issue["msg"].removeprefix("Value error, ")
            details.append(f"{field}: {detail}" if field else detail)
        raise HTTPException(422, " ".join(details[:4])) from exc


def clean_photo(value):
    if not value:
        return None
    try:
        raw = base64.b64decode(value, validate=True)
        if len(raw) > PHOTO_LIMIT:
            raise HTTPException(413, "Use a JPEG or PNG no larger than 4 MiB.")
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
            width, height = image.size
            if width * height > 16_000_000:
                raise HTTPException(413, "Use an attachment under 16 megapixels.")
            if min(width, height) < 16 or getattr(image, "n_frames", 1) != 1:
                raise HTTPException(422, "Use one still image at least 16 × 16 pixels.")
            rendered = ImageOps.exif_transpose(image).convert("RGB")
            rendered.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            with BytesIO() as output:
                rendered.save(output, "JPEG", quality=86)
                return output.getvalue()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Use an attachment under 16 megapixels.") from exc
    except (ValueError, OSError, binascii.Error) as exc:
        raise HTTPException(422, "The attachment must be a valid JPEG or PNG.") from exc


def brief(case):
    return {key: getattr(case, key) for key in
            ("id", "kind", "name", "occurred", "age", "location", "status", "updated_at", "has_photo")}


def get_case(session, case_id):
    record = session.get(Case, case_id)
    if record is None:
        raise HTTPException(404, "Case not found in this workspace.")
    return record


def track(session, case, event, message, *, at=None):
    case.updated_at = at or now()
    session.add(Activity(case_id=case.id, event=event, message=message, created_at=case.updated_at))


@router.get("/access")
def access(workspace: Operator):
    return {"authorized": True}


def case_counts(session):
    rows = session.execute(select(Case.kind, Case.status, func.count()).group_by(Case.kind, Case.status)).all()
    counts = {"missing": 0, "found": 0, "by_status": dict.fromkeys(STATUSES, 0)}
    for row_kind, state, number in rows:
        counts[row_kind] += number
        counts["by_status"][state] += number
    return counts


@router.get("")
def directory(workspace: Operator, kind: Kind | None = None, status: Status | None = None,
              q: Annotated[str, Query(max_length=100)] = "",
              page: Annotated[int, Query(ge=1)] = 1,
              submitted_from: date | None = None, submitted_to: date | None = None):
    if submitted_from and submitted_to and submitted_from > submitted_to:
        raise HTTPException(422, "The start date must be on or before the end date.")
    with workspace.sessions() as session:
        counts = case_counts(session)
        filters = []
        if kind:
            filters.append(Case.kind == kind)
        if status:
            filters.append(Case.status == status)
        query = q.strip()
        if query:
            filters.append(or_(Case.id.icontains(query, autoescape=True),
                               Case.name.icontains(query, autoescape=True),
                               Case.location.icontains(query, autoescape=True)))
        submitted_day = func.substr(Case.created_at, 1, 10)
        if submitted_from:
            filters.append(submitted_day >= submitted_from.isoformat())
        if submitted_to:
            filters.append(submitted_day <= submitted_to.isoformat())
        matched = session.scalar(select(func.count()).select_from(Case).where(*filters))
        items = session.scalars(select(Case).where(*filters).order_by(Case.created_at.desc(), Case.id)
                                .offset((page - 1) * PAGE_SIZE).limit(PAGE_SIZE))
        return {"items": [{**brief(case), "created_at": case.created_at} for case in items], "counts": counts,
                "matched": matched, "page": page, "page_size": PAGE_SIZE}


def add_report(session, payload, *, submitted=None, case_id=None):
    photo = clean_photo(payload.photo_base64)
    fields = payload.model_dump(exclude={"photo_base64"})
    timestamp = submitted or now()
    record = Case(id=case_id or "FK-" + secrets.token_hex(8).upper(), photo=photo, has_photo=photo is not None,
                  created_at=timestamp, updated_at=timestamp, status="Open", **fields)
    session.add(record)
    session.flush()
    token = secrets.token_urlsafe(32)
    session.add(Tracking(case_id=record.id, token_digest=sha256(token.encode()).hexdigest()))
    track(session, record, "Created", "Report submitted to the private local workspace.", at=timestamp)
    return {"id": record.id, "kind": record.kind, "status": record.status, "tracking_token": token}


def create_report(workspace, payload):
    with workspace.sessions.begin() as session:
        start_write(session)
        receipt = add_report(session, payload)
        check_reports(session, "New report", get_case(session, receipt["id"]))
        return receipt


@router.post("", status_code=201)
async def create(workspace: Available, request: Request):
    payload = await read_payload(request, ReportInput, MAX_ENCODED + 32_768)
    return await run_in_threadpool(create_report, workspace, payload)


def receipt_case(session, payload):
    digest = sha256(payload.token.encode()).hexdigest()
    entry = session.get(Tracking, payload.case_id)
    expected = entry.token_digest if entry else "0" * 64
    if not secrets.compare_digest(digest, expected):
        raise HTTPException(404, "The case ID and tracking token did not match.")
    return get_case(session, entry.case_id)


def lookup_tracking(workspace, payload):
    with workspace.sessions() as session:
        case = receipt_case(session, payload)
        rows = session.scalars(select(Activity).where(
            Activity.case_id == case.id, Activity.event.in_(("Created", "Status changed"))
        ).order_by(Activity.id.desc()))
        notices = reporter_inbox(session, case.id)
        return {"id": case.id, "kind": case.kind, "status": case.status,
                "created_at": case.created_at, "status_history": [
                    {"event": row.event, "at": row.created_at, "summary": row.message} for row in rows
                ], "notifications": notices, "unread_notifications": sum(row["read_at"] is None for row in notices)}


@router.post("/track")
async def public_tracking(workspace: Available, request: Request):
    payload = await read_payload(request, TrackInput)
    return await run_in_threadpool(lookup_tracking, workspace, payload)


def read_reporter_notice(workspace, notification_id, payload):
    with workspace.sessions.begin() as session:
        start_write(session)
        case = receipt_case(session, payload)
        notice = session.get(ReporterNotice, notification_id)
        if notice is None or notice.case_id != case.id:
            raise HTTPException(404, "Notification not found for this report.")
        if notice.read_at is None:
            notice.read_at = now()
    return {"saved": True}


@router.post("/track/notifications/{notification_id}/read")
async def mark_reporter_notification(notification_id: int, workspace: Available, request: Request):
    payload = await read_payload(request, TrackInput)
    return await run_in_threadpool(read_reporter_notice, workspace, notification_id, payload)


@router.get("/monitor")
def monitor_dashboard(workspace: Operator):
    with workspace.sessions() as session:
        state = session.get(MonitoringState, 1)
        inbox = reviewer_inbox(session)
        status = "Stopped" if workspace.monitor_task.done() else "Retrying" if workspace.monitor_error else "Running"
        return {"status": status,
                "interval_seconds": workspace.monitor_interval,
                "last_checked_at": state.last_checked_at if state else None,
                "last_trigger": state.trigger if state else None,
                "runs": state.runs if state else 0,
                "counts": case_counts(session),
                "pending": sum(row["pending"] for row in inbox),
                "unread": sum(row["read_at"] is None for row in inbox),
                "notifications": inbox, "sms_outbox": sms_outbox(session)}


@router.post("/monitor/notifications/{notification_id}/read")
def mark_reviewer_notification(notification_id: int, workspace: Operator):
    with workspace.sessions.begin() as session:
        start_write(session)
        alert = session.get(Discovery, notification_id)
        if alert is None:
            raise HTTPException(404, "Reviewer notification not found.")
        if alert.read_at is None:
            alert.read_at = now()
    return {"saved": True}


@router.get("/{case_id}")
def detail(case_id: str, workspace: Operator):
    with workspace.sessions() as session:
        case = get_case(session, case_id)
        events = session.scalars(select(Activity).where(Activity.case_id == case_id).order_by(Activity.id.desc()))
        return {**brief(case), "clothing": case.clothing, "distinguishing": case.distinguishing,
                "notes": case.notes, "created_at": case.created_at, "consent": case.consent,
                "tracking": [{"event": row.event, "message": row.message, "created_at": row.created_at}
                             for row in events]}


@router.get("/{case_id}/contact")
def contact(case_id: str, workspace: Operator):
    with workspace.sessions() as session:
        return {"contact": get_case(session, case_id).contact}


@router.get("/{case_id}/photo")
def photo(case_id: str, workspace: Operator, thumbnail: bool = False):
    with workspace.sessions() as session:
        payload = get_case(session, case_id).photo
        if payload is None:
            raise HTTPException(404, "This report has no photo.")
    if thumbnail:
        with Image.open(BytesIO(payload)) as image, BytesIO() as encoded:
            image.thumbnail((256, 192), Image.Resampling.LANCZOS)
            image.save(encoded, format="JPEG", quality=82)
            payload = encoded.getvalue()
        return Response(payload, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    return Response(payload, media_type="image/jpeg", headers={"Content-Disposition": 'inline; filename="case-photo.jpg"'})


@router.get("/{case_id}/links")
def links(case_id: str, workspace: Operator):
    with workspace.sessions() as session:
        case = get_case(session, case_id)
        reviewed = []
        reviewed_ids = set()
        rows = session.scalars(select(Link).where(or_(Link.found_id == case_id, Link.missing_id == case_id))
                               .order_by(Link.updated_at.desc(), Link.id.desc()))
        for link in rows:
            other_id = link.missing_id if case.kind == "found" else link.found_id
            reviewed_ids.add(other_id)
            reviewed.append({"case": brief(get_case(session, other_id)), "decision": link.decision,
                             "note": link.note, "updated_at": link.updated_at})
        candidates = []
        if case.status not in TERMINAL:
            for other in opposite_records(session, case):
                result = suggest(case, other) if other.id not in reviewed_ids else None
                if result:
                    reasons, concern = result
                    candidates.append({"case": brief(other), "reasons": reasons, "concern": concern})
        candidates.sort(key=lambda row: (row["concern"] is None, len(row["reasons"]), row["case"]["updated_at"]),
                        reverse=True)
        return {"suggestions": candidates, "reviewed": reviewed}


def save_review(workspace, case_id, payload):
    with workspace.sessions.begin() as session:
        start_write(session)
        case = get_case(session, case_id)
        other = get_case(session, payload.related_id)
        if case.kind == other.kind:
            raise HTTPException(422, "A case link requires one missing and one found report.")
        found, missing = (case, other) if case.kind == "found" else (other, case)
        previous = session.scalar(select(Link).where(Link.found_id == found.id, Link.missing_id == missing.id))
        if previous is None and suggest(case, other) is None:
            raise HTTPException(409, "These records do not currently meet the structured linking rules.")
        changes = {"decision": payload.decision, "note": payload.note, "updated_at": now()}
        session.execute(insert(Link).values(found_id=found.id, missing_id=missing.id, **changes)
                        .on_conflict_do_update(index_elements=["found_id", "missing_id"], set_=changes))
        if payload.decision == "Potentially Related":
            notify_after_review(session, found.id, missing.id)
        if payload.mark_read:
            session.execute(update(Discovery).where(Discovery.found_id == found.id,
                Discovery.missing_id == missing.id, Discovery.read_at.is_(None)).values(read_at=changes["updated_at"]))
        track(session, case, "Link reviewed", f"{other.id}: {payload.decision}.")
        track(session, other, "Link reviewed", f"{case.id}: {payload.decision}.")
    return {"saved": True}


@router.post("/{case_id}/links")
async def review(case_id: str, workspace: Operator, request: Request):
    return await run_in_threadpool(save_review, workspace, case_id, await read_payload(request, ReviewInput))


def save_status(workspace, case_id, payload):
    with workspace.sessions.begin() as session:
        case = get_case(session, case_id)
        if case.status != payload.status:
            before, case.status = case.status, payload.status
            track(session, case, "Status changed", f"{before} → {case.status}.")
    return {"saved": True}


@router.patch("/{case_id}/status")
async def status(case_id: str, workspace: Operator, request: Request):
    return await run_in_threadpool(save_status, workspace, case_id, await read_payload(request, UpdateInput))


def save_note(workspace, case_id, payload):
    with workspace.sessions.begin() as session:
        track(session, get_case(session, case_id), "Review note", payload.note)
    return {"saved": True}


@router.post("/{case_id}/notes")
async def note(case_id: str, workspace: Operator, request: Request):
    return await run_in_threadpool(save_note, workspace, case_id, await read_payload(request, NoteInput))


def erase_case(workspace, case_id, payload):
    if payload.confirmation != case_id:
        raise HTTPException(422, "Enter the full case ID to confirm deletion.")
    with workspace.sessions.begin() as session:
        session.delete(get_case(session, case_id))
    return Response(status_code=204)


@router.delete("/{case_id}", status_code=204)
async def remove(case_id: str, workspace: Operator, request: Request):
    return await run_in_threadpool(erase_case, workspace, case_id, await read_payload(request, DeleteInput))
