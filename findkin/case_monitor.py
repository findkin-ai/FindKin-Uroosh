"""Persist structured case discoveries and local simulated notification deliveries."""
import asyncio
from datetime import date, timedelta
import logging
import os

from sqlalchemy import ForeignKey, String, Text, UniqueConstraint, func, select, text
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Mapped, aliased, mapped_column
from starlette.concurrency import run_in_threadpool

from findkin.case_store import Base, Case, Link, TERMINAL, now, suggest, tokens


LOGGER = logging.getLogger(__name__)
REPORTER_MESSAGE = (
    "An authorized reviewer marked your report for further investigation. "
    "This is a review update and does not confirm identity or reunification."
)


class Discovery(Base):
    __tablename__ = "case_discoveries"
    __table_args__ = (UniqueConstraint("found_id", "missing_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    found_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    missing_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[str] = mapped_column(String(40))
    read_at: Mapped[str | None] = mapped_column(String(40))


class ReporterNotice(Base):
    __tablename__ = "case_reporter_notifications"
    __table_args__ = (UniqueConstraint("discovery_id", "case_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    discovery_id: Mapped[int] = mapped_column(ForeignKey("case_discoveries.id", ondelete="CASCADE"))
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[str] = mapped_column(String(40))
    read_at: Mapped[str | None] = mapped_column(String(40))
    message: Mapped[str] = mapped_column(Text)


class SimulatedSMS(Base):
    __tablename__ = "case_simulated_sms"
    notification_id: Mapped[int] = mapped_column(
        ForeignKey("case_reporter_notifications.id", ondelete="CASCADE"), primary_key=True,
    )
    created_at: Mapped[str] = mapped_column(String(40))


class MonitoringState(Base):
    __tablename__ = "case_monitor_state"
    id: Mapped[int] = mapped_column(primary_key=True)
    last_checked_at: Mapped[str] = mapped_column(String(40))
    trigger: Mapped[str] = mapped_column(String(20))
    runs: Mapped[int]


def interval_seconds():
    try:
        return max(1, min(3600, int(os.environ.get("FINDKIN_MONITOR_SECONDS", "30"))))
    except ValueError:
        return 30


def start_write(session):
    # Take the SQLite write reservation before reading the state that informs a mutation.
    session.execute(text("BEGIN IMMEDIATE"))


def pair(first, second):
    return (first.id, second.id) if first.kind == "found" else (second.id, first.id)


def ensure_discovery(session, found_id, missing_id, timestamp):
    return session.execute(
        insert(Discovery).values(found_id=found_id, missing_id=missing_id, created_at=timestamp)
        .on_conflict_do_nothing(index_elements=["found_id", "missing_id"])
        .returning(Discovery.id)
    ).scalar_one_or_none()


def opposite_records(session, first):
    event_date = date.fromisoformat(first.occurred[:10])
    bounds = [(event_date + timedelta(days=offset)).isoformat() for offset in (-14, 14)]
    return session.scalars(select(Case).where(
        Case.kind != first.kind, Case.status.not_in(TERMINAL),
        func.substr(Case.occurred, 1, 10).between(*bounds),
    )).all()


def check_reports(session, trigger, new_case=None):
    """Run under a write transaction so alerts and the checkpoint commit together."""
    timestamp = now()
    reviewed = set(session.execute(select(Link.found_id, Link.missing_id)).tuples())
    discovered = set(session.execute(select(Discovery.found_id, Discovery.missing_id)).tuples())
    if new_case is None:
        cases = session.scalars(select(Case).where(Case.status.not_in(TERMINAL))).all()
        first_cases = [record for record in cases if record.kind == "found"]
        missing = [record for record in cases if record.kind == "missing"]
    else:
        first_cases = [new_case]
        missing = opposite_records(session, new_case)
    for first in first_cases:
        for second in missing:
            ids = pair(first, second)
            if ids in reviewed or ids in discovered or suggest(first, second) is None:
                continue
            ensure_discovery(session, *ids, timestamp)
    session.execute(insert(MonitoringState).values(
        id=1, last_checked_at=timestamp, trigger=trigger, runs=1,
    ).on_conflict_do_update(index_elements=["id"], set_={
        "last_checked_at": timestamp, "trigger": trigger, "runs": MonitoringState.runs + 1,
    }))


def scan(workspace, trigger):
    with workspace.sessions.begin() as session:
        start_write(session)
        check_reports(session, trigger)


async def run_monitor(workspace, stop):
    """Sweep immediately after start and periodically until orderly server shutdown."""
    trigger = "Startup"
    while not stop.is_set():
        try:
            await run_in_threadpool(scan, workspace, trigger)
            workspace.monitor_error = False
        except (SQLAlchemyError, ValueError):
            workspace.monitor_error = True
            LOGGER.exception("The local case monitor could not complete a sweep")
        trigger = "Periodic"
        try:
            await asyncio.wait_for(stop.wait(), timeout=workspace.monitor_interval)
        except TimeoutError:
            pass


def notify_after_review(session, found_id, missing_id):
    """Persist one private reporter notice and one simulated SMS per pair and recipient."""
    timestamp = now()
    discovery_id = ensure_discovery(session, found_id, missing_id, timestamp)
    if discovery_id is None:
        discovery_id = session.scalar(select(Discovery.id).where(
            Discovery.found_id == found_id, Discovery.missing_id == missing_id,
        ))
    for case_id in (found_id, missing_id):
        notice_id = session.execute(insert(ReporterNotice).values(
            discovery_id=discovery_id, case_id=case_id, message=REPORTER_MESSAGE, created_at=timestamp,
        ).on_conflict_do_nothing(index_elements=["discovery_id", "case_id"])
         .returning(ReporterNotice.id)).scalar_one_or_none()
        if notice_id is not None:
            session.add(SimulatedSMS(notification_id=notice_id, created_at=timestamp))


def report_preview(record):
    return {field: getattr(record, field) for field in
            ("id", "occurred", "age", "location", "clothing", "status", "has_photo")}


def conflict_notes(found, missing, chronology):
    notes = [chronology] if chronology else []
    difference = abs(found.age - missing.age)
    if difference > 5:
        notes.append(f"The reported approximate ages differ by {difference} years.")
    for field, label in (("clothing", "Clothing"), ("distinguishing", "Distinguishing")):
        left, right = (tokens(getattr(record, field)) for record in (found, missing))
        if left and right and not left & right:
            notes.append(f"{label} descriptions use different wording. Check both reports.")
    return notes


def reviewer_inbox(session):
    found, missing = aliased(Case), aliased(Case)
    query = (select(Discovery, found, missing, Link.decision)
             .join(found, Discovery.found_id == found.id)
             .join(missing, Discovery.missing_id == missing.id)
             .outerjoin(Link, (Discovery.found_id == Link.found_id) & (Discovery.missing_id == Link.missing_id))
             .order_by(Discovery.created_at.desc(), Discovery.id.desc()))
    alerts = []
    for alert, found_case, missing_case, decision in session.execute(query):
        reasons, chronology = suggest(found_case, missing_case, include_closed=True) or ([], None)
        alerts.append({
            "id": alert.id, "found_id": alert.found_id, "missing_id": alert.missing_id,
            "found": report_preview(found_case), "missing": report_preview(missing_case),
            "reasons": reasons, "conflicts": conflict_notes(found_case, missing_case, chronology),
            "created_at": alert.created_at, "read_at": alert.read_at, "decision": decision,
            "pending": decision is None and found_case.status not in TERMINAL and missing_case.status not in TERMINAL,
        })
    return alerts


def sms_outbox(session):
    query = (select(SimulatedSMS, ReporterNotice)
             .join(ReporterNotice, ReporterNotice.id == SimulatedSMS.notification_id)
             .order_by(SimulatedSMS.created_at.desc(), SimulatedSMS.notification_id.desc()))
    return [{"case_id": notice.case_id, "id": sms.notification_id, "created_at": sms.created_at,
             "message": notice.message, "status": "Simulated only"} for sms, notice in session.execute(query)]


def reporter_inbox(session, case_id):
    rows = session.scalars(select(ReporterNotice).where(ReporterNotice.case_id == case_id)
                           .order_by(ReporterNotice.created_at.desc(), ReporterNotice.id.desc()))
    return [{"id": row.id, "created_at": row.created_at, "read_at": row.read_at, "message": row.message}
            for row in rows]
