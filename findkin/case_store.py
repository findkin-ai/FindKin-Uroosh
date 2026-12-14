"""Private local storage and non-biometric review rules for fictional cases."""
from datetime import date, datetime, timezone
import os
from pathlib import Path
import re
import secrets
import unicodedata

from sqlalchemy import Boolean, ForeignKey, LargeBinary, String, Text, UniqueConstraint, create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


STATUSES = ("Open", "Under Review", "Potentially Related", "Resolved", "Closed")
TERMINAL = {"Resolved", "Closed"}
STOP_WORDS = {"the", "and", "near", "with", "of", "at", "in", "a", "an"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Base(DeclarativeBase):
    pass


class Case(Base):
    __tablename__ = "cases"
    id: Mapped[str] = mapped_column(String(19), primary_key=True)
    kind: Mapped[str] = mapped_column(String(7), index=True)
    name: Mapped[str | None] = mapped_column(String(100))
    occurred: Mapped[str] = mapped_column(String(40))
    age: Mapped[int]
    location: Mapped[str] = mapped_column(String(160))
    clothing: Mapped[str] = mapped_column(String(500))
    distinguishing: Mapped[str] = mapped_column(String(500))
    notes: Mapped[str] = mapped_column(Text)
    contact: Mapped[str] = mapped_column(String(220), deferred=True)
    consent: Mapped[bool] = mapped_column(Boolean)
    has_photo: Mapped[bool] = mapped_column(Boolean, default=False)
    photo: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    status: Mapped[str] = mapped_column(String(30), index=True, default="Open")
    created_at: Mapped[str] = mapped_column(String(40))
    updated_at: Mapped[str] = mapped_column(String(40), index=True)


class Tracking(Base):
    __tablename__ = "case_tracking"
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), primary_key=True)
    token_digest: Mapped[str] = mapped_column(String(64), unique=True)


class Activity(Base):
    __tablename__ = "case_activity"
    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    event: Mapped[str] = mapped_column(String(30))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(40))


class Link(Base):
    __tablename__ = "case_links"
    __table_args__ = (UniqueConstraint("found_id", "missing_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    found_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    missing_id: Mapped[str] = mapped_column(ForeignKey("cases.id", ondelete="CASCADE"), index=True)
    decision: Mapped[str] = mapped_column(String(24))
    note: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[str] = mapped_column(String(40))


class Workspace:
    def __init__(self, root: Path, *, demo: bool = False):
        root = root.expanduser().resolve()
        repository = Path(__file__).resolve().parents[1]
        if root.is_relative_to(repository) and not root.is_relative_to(repository / "data/private-cases"):
            raise ValueError("Case storage inside the repository must use data/private-cases")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker = root / "fictional-demo.workspace"
        if demo:
            if not marker.exists():
                if (root / "cases.sqlite3").exists():
                    raise ValueError("Demo mode cannot open an existing protected database")
                marker.touch(mode=0o600, exist_ok=True)
        elif marker.exists():
            raise ValueError("Protected mode cannot use the demo workspace")
        self.demo_key = secrets.token_urlsafe(32) if demo else None
        self.key = None if demo else read_operator_key(root)
        self.engine = create_engine(URL.create("sqlite", database=str(root / "cases.sqlite3")),
                                    connect_args={"timeout": 10}, hide_parameters=True)
        event.listen(self.engine, "connect", sqlite_settings)
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def close(self):
        self.engine.dispose()


def read_operator_key(root):
    key_file = root / "operator.key"

    def private_opener(target, flags):
        return os.open(target, flags, 0o600)

    try:
        with open(key_file, "x", encoding="ascii", opener=private_opener) as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
    except FileExistsError:
        pass
    key = key_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", key):
        raise ValueError("Invalid case workspace operator key")
    return key


def sqlite_settings(connection, _record):
    cursor = connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA secure_delete=ON")
    finally:
        cursor.close()


def demo_enabled():
    return os.environ.get("FINDKIN_CASE_DEMO") == "1"


def workspace_root(*, demo=False):
    override = os.environ.get("FINDKIN_CASE_DIR")
    if override:
        return Path(override) / "demo" if demo else Path(override)
    profile = os.environ.get("LOCALAPPDATA")
    parent = Path(profile) / "FindKin" if profile else Path.home() / ".local" / "share" / "findkin"
    return parent / ("case-demo-workspace" if demo else "case-workspace")


def tokens(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return set(re.findall(r"[^\W_]+", normalized)) - STOP_WORDS


def suggest(first, second, *, include_closed=False):
    """Return inspectable metadata overlap and a soft chronology flag."""
    if first.kind == second.kind or (not include_closed and (first.status in TERMINAL or second.status in TERMINAL)):
        return None
    found, missing = (first, second) if first.kind == "found" else (second, first)
    first_place, second_place = tokens(found.location), tokens(missing.location)
    shared = first_place & second_place
    days = (date.fromisoformat(found.occurred[:10]) - date.fromisoformat(missing.occurred)).days
    if not shared or len(shared) / len(first_place | second_place) < .5 or abs(days) > 14:
        return None
    age = abs(found.age - missing.age)
    descriptors = tokens(found.clothing + " " + found.distinguishing) & tokens(
        missing.clothing + " " + missing.distinguishing
    )
    if age > 5 and not descriptors:
        return None
    reasons = ["Location wording overlaps", f"Reported dates are {abs(days)} day(s) apart"]
    if age <= 5:
        reasons.append(f"Reported ages are within {age} year(s)")
    if descriptors:
        reasons.append("Clothing or distinguishing details share words")
    concern = "The found date precedes the reported last-seen date. Verify the chronology." if days < 0 else None
    return reasons, concern
