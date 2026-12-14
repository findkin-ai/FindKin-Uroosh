"""Exercise the fictional case lifecycle through the production FastAPI app."""
from base64 import b64encode
from contextlib import closing
from io import BytesIO
import sqlite3
from time import monotonic, sleep

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from findkin.web import app


BASE = "http://127.0.0.1"
API = "/api/cases"


def unlock(client, directory):
    key = (directory / "operator.key").read_text(encoding="ascii").strip()
    client.headers["Authorization"] = "Bearer " + key
    assert client.get(API + "/access").json() == {"authorized": True}


def sample(kind, **changes):
    report = {
        "kind": kind, "name": "Fictional River Rowan" if kind == "missing" else None,
        "occurred": "2024-10-11" if kind == "missing" else "2024-10-12T16:30:00+05:00",
        "age": 21, "location": "Willow Community Park", "clothing": "Green rain jacket",
        "distinguishing": "Orange scarf", "notes": "Fictional demonstration record.",
        "contact": "reporter@example.test", "consent": True,
    }
    return {**report, **changes}


def make(client, kind, **changes):
    response = client.post(API, json=sample(kind, **changes))
    assert response.status_code == 201, response.text
    assert response.json()["status"] == "Open"
    return response.json()["id"]


@pytest.fixture
def case_env(tmp_path, monkeypatch):
    profile = tmp_path / "cases"
    monkeypatch.setenv("FINDKIN_CASE_DIR", str(profile))
    monkeypatch.delenv("FINDKIN_CASE_DEMO", raising=False)
    return profile


def test_found_first_survives_restart_then_review_and_delete(case_env):
    with BytesIO() as raw:
        exif = Image.Exif()
        exif[270] = "Synthetic attachment metadata must be stripped"
        Image.new("RGB", (96, 64), (30, 106, 75)).save(raw, "JPEG", exif=exif)
        photo = b64encode(raw.getvalue()).decode()
    with TestClient(app, base_url=BASE) as initial:
        assert initial.get(API).status_code == 401
        unlock(initial, case_env)
        found = make(initial, "found", photo_base64=photo)
        assert initial.get(f"{API}/{found}/links").json()["suggestions"] == []
    assert (case_env / "cases.sqlite3").exists()
    with TestClient(app, base_url=BASE) as restarted:
        unlock(restarted, case_env)
        assert restarted.get(f"{API}/{found}").json()["has_photo"]
        directory = restarted.get(API, params={"q": found[-6:], "kind": "found"}).json()
        assert [row["id"] for row in directory["items"]] == [found]
        assert "reporter@example.test" not in restarted.get(f"{API}/{found}").text
        assert "reporter@example.test" not in str(directory)
        assert restarted.get(f"{API}/{found}/contact").json()["contact"] == "reporter@example.test"
        attachment = restarted.get(f"{API}/{found}/photo")
        assert attachment.headers["content-type"] == "image/jpeg"
        assert attachment.headers["cache-control"] == "no-store"
        with Image.open(BytesIO(attachment.content)) as image:
            assert not image.getexif()
        missing = make(restarted, "missing", occurred="2024-10-13")
        for subject, other in ((missing, found), (found, missing)):
            entry, = restarted.get(f"{API}/{subject}/links").json()["suggestions"]
            assert entry["case"]["id"] == other
            assert "precedes" in entry["concern"]
            assert "contact" not in entry["case"]
        review = restarted.post(f"{API}/{missing}/links", json={
            "related_id": found, "decision": "Potentially Related", "note": "Verify the fictional chronology.",
        })
        assert review.status_code == 200
        again = restarted.post(f"{API}/{found}/links", json={
            "related_id": missing, "decision": "Potentially Related", "note": "Updated rationale.",
        })
        assert again.status_code == 200
        related = restarted.get(f"{API}/{found}/links").json()
        assert related["suggestions"] == []
        assert len(related["reviewed"]) == 1
        assert related["reviewed"][0]["note"] == "Updated rationale."
        assert restarted.patch(f"{API}/{found}/status", json={"status": "Under Review"}).status_code == 200
        assert restarted.post(f"{API}/{found}/notes", json={"note": "Checked both fictional descriptions."}).status_code == 200
        timeline = restarted.get(f"{API}/{found}").json()
        assert timeline["status"] == "Under Review"
        assert [row["event"] for row in timeline["tracking"]][:3] == ["Review note", "Status changed", "Link reviewed"]
        assert restarted.get(API, params={"status": "Under Review"}).json()["matched"] == 1
        assert restarted.request("DELETE", f"{API}/{found}", json={"confirmation": missing}).status_code == 422
        assert restarted.request("DELETE", f"{API}/{found}", json={"confirmation": found}).status_code == 204
        assert restarted.get(f"{API}/{found}").status_code == 404
        assert restarted.get(f"{API}/{found}/photo").status_code == 404
        assert restarted.get(f"{API}/{missing}/links").json()["reviewed"] == []
    with sqlite3.connect(case_env / "cases.sqlite3") as raw_db:
        assert raw_db.execute("SELECT count(*) FROM case_activity WHERE case_id = ?", (found,)).fetchone() == (0,)
        assert raw_db.execute("SELECT count(*) FROM case_links").fetchone() == (0,)


def test_missing_first_and_unrelated_records(case_env):
    with TestClient(app, base_url=BASE) as client:
        unlock(client, case_env)
        missing = make(client, "missing")
        assert not client.get(f"{API}/{missing}/links").json()["suggestions"]
    with TestClient(app, base_url=BASE) as client:
        unlock(client, case_env)
        found = make(client, "found")
        unrelated = make(client, "found", location="Granite Medical Center", age=66,
                         clothing="Blue sweater", distinguishing="Large glasses")
        suggestions = client.get(f"{API}/{missing}/links").json()["suggestions"]
        assert [item["case"]["id"] for item in suggestions] == [found]
        assert suggestions[0]["concern"] is None
        assert client.post(f"{API}/{missing}/links", json={
            "related_id": unrelated, "decision": "Potentially Related", "note": "This must be rejected.",
        }).status_code == 409
        assert client.post(f"{API}/{found}/links", json={
            "related_id": unrelated, "decision": "Dismissed", "note": "Same type errors.",
        }).status_code == 422
        assert client.post(f"{API}/{found}/links", json={
            "related_id": missing, "decision": "Dismissed", "note": "Fictional records kept distinct.",
        }).status_code == 200
        assert client.get(f"{API}/{missing}/links").json()["reviewed"][0]["decision"] == "Dismissed"


def test_public_receipt_and_restricted_tracking_after_restart(case_env):
    with TestClient(app, base_url=BASE) as public:
        response = public.post(API, json=sample("found"))
        assert response.status_code == 201, response.text
        receipt = response.json()
        case_id, token = receipt["id"], receipt["tracking_token"]
        assert set(receipt) == {"id", "kind", "status", "tracking_token"}
        assert len(token) == 43
        assert response.headers["cache-control"] == "no-store"
        assert public.get(f"{API}/{case_id}", headers={"Authorization": "Bearer " + token}).status_code == 401
        assert public.get(f"{API}/{case_id}/contact").status_code == 401
        assert public.get(f"{API}/{case_id}/photo").status_code == 401
        assert public.get(f"{API}/{case_id}/links").status_code == 401
        assert public.post(f"{API}/demo/enter").status_code == 404
        assert public.get(f"{API}/config").json() == {"demo_reviewer": False}
        unlock(public, case_env)
        assert public.patch(f"{API}/{case_id}/status", json={"status": "Resolved"}).status_code == 200
        assert public.post(f"{API}/{case_id}/notes", json={"note": "A private reviewer-only note."}).status_code == 200

    with sqlite3.connect(case_env / "cases.sqlite3") as connection:
        from hashlib import sha256
        digest, = connection.execute("SELECT token_digest FROM case_tracking WHERE case_id = ?", (case_id,)).fetchone()
        assert digest == sha256(token.encode()).hexdigest() and digest != token

    with TestClient(app, base_url=BASE) as public:
        tracked = public.post(f"{API}/track", json={"case_id": case_id, "token": token})
        assert tracked.status_code == 200 and tracked.json()["status"] == "Resolved"
        assert set(tracked.json()) == {"id", "kind", "status", "created_at", "status_history", "notifications", "unread_notifications"}
        assert [row["event"] for row in tracked.json()["status_history"]] == ["Status changed", "Created"]
        assert "private reviewer-only" not in tracked.text and "example.test" not in tracked.text
        wrong = public.post(f"{API}/track", json={"case_id": case_id, "token": "a" * 43})
        unknown = public.post(f"{API}/track", json={"case_id": "FK-ABCD000000000000", "token": token})
        assert wrong.status_code == unknown.status_code == 404
        assert wrong.json() == unknown.json()
        unlock(public, case_env)
        assert public.request("DELETE", f"{API}/{case_id}", json={"confirmation": case_id}).status_code == 204
        assert public.post(f"{API}/track", json={"case_id": case_id, "token": token}).status_code == 404


def test_demo_access_is_opt_in_loopback_only_and_storage_isolated(case_env, monkeypatch):
    with TestClient(app, base_url=BASE) as protected:
        unlock(protected, case_env)
        protected_id = make(protected, "missing")
    monkeypatch.setenv("FINDKIN_CASE_DEMO", "1")
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)) as demo:
        assert demo.get(API + "/config").json() == {"demo_reviewer": True}
        assert demo.get(API).status_code == 401
        assert demo.post(API + "/demo/enter", headers={"origin": "https://outside.example.test"}).status_code == 403
        token = demo.post(API + "/demo/enter").json()["reviewer_token"]
        demo.headers["Authorization"] = "Bearer " + token
        assert demo.get(API).json()["matched"] == 0
        assert demo.get(f"{API}/{protected_id}").status_code == 404
        demo_id = make(demo, "found")
        assert not (case_env / "demo" / "operator.key").exists()
    with TestClient(app, base_url=BASE, client=("192.0.2.9", 50000)) as remote:
        assert remote.post(API + "/demo/enter").status_code == 404
        assert remote.get(API, headers={"Authorization": "Bearer " + token}).status_code == 401
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)) as restarted:
        assert restarted.get(API, headers={"Authorization": "Bearer " + token}).status_code == 401
        restarted.headers["Authorization"] = "Bearer " + restarted.post(API + "/demo/enter").json()["reviewer_token"]
        assert restarted.get(API).json()["items"][0]["id"] == demo_id
    monkeypatch.delenv("FINDKIN_CASE_DEMO")
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)) as protected:
        unlock(protected, case_env)
        assert protected.get(API).json()["items"][0]["id"] == protected_id
        assert protected.get(f"{API}/{demo_id}").status_code == 404


def wait_for_scan(callback):
    deadline = monotonic() + 8
    while monotonic() < deadline:
        if value := callback():
            return value
        sleep(.05)
    pytest.fail("Periodic monitor did not update in time")


def test_immediate_discovery_authorized_notification_and_restart(case_env, monkeypatch):
    monkeypatch.setenv("FINDKIN_MONITOR_SECONDS", "1")
    with TestClient(app, base_url=BASE) as public, closing(TestClient(app, base_url=BASE)) as reviewer:
        found = public.post(API, json=sample("found")).json()
        missing = public.post(API, json=sample("missing")).json()
        public.post(API, json=sample("found", location="Unrelated hill station"))
        assert public.get(API + "/monitor").status_code == 401
        unlock(reviewer, case_env)
        alerts = reviewer.get(API + "/monitor").json()
        assert alerts["pending"] == alerts["unread"] == 1
        assert alerts["status"] == "Running"
        assert alerts["last_checked_at"]
        assert not alerts["sms_outbox"]
        discovered, = alerts["notifications"]
        assert (discovered["found_id"], discovered["missing_id"]) == (found["id"], missing["id"])
        assert public.post(API + "/track", json=tracking_values(found)).json()["notifications"] == []
        confirmation = {"related_id": missing["id"], "decision": "Potentially Related", "note": "Further investigation warranted for the fictional record."}
        assert public.post(f"{API}/{found['id']}/links", json=confirmation).status_code == 401
        assert reviewer.post(f"{API}/{found['id']}/links", json={**confirmation, "decision": "Dismissed"}).status_code == 200
        assert reviewer.get(API + "/monitor").json()["sms_outbox"] == []
        assert reviewer.post(f"{API}/{found['id']}/links", json=confirmation).status_code == 200
        assert reviewer.post(f"{API}/{found['id']}/links", json=confirmation).status_code == 200
        status = reviewer.get(API + "/monitor").json()
        assert status["pending"] == 0 and status["unread"] == 1
        assert {row["case_id"] for row in status["sms_outbox"]} == {found["id"], missing["id"]}
        assert len(status["sms_outbox"]) == 2
        assert all(row["status"] == "Simulated only" and "example.test" not in str(row) for row in status["sms_outbox"])

        alert_path = API + f"/monitor/notifications/{discovered['id']}/read"
        assert reviewer.post(alert_path).status_code == 200
        found_receipt = public.post(API + "/track", json=tracking_values(found)).json()
        assert found_receipt["unread_notifications"] == 1
        notice, = found_receipt["notifications"]
        assert "further investigation" in notice["message"]
        assert missing["id"] not in str(notice)
        notice_path = API + f"/track/notifications/{notice['id']}/read"
        assert public.post(notice_path, json=tracking_values(missing)).status_code == 404
        assert public.post(notice_path, json=tracking_values(found)).status_code == 200
        count = status["runs"]
        wait_for_scan(lambda: reviewer.get(API + "/monitor").json()["runs"] > count)
        assert len(reviewer.get(API + "/monitor").json()["sms_outbox"]) == 2

    with TestClient(app, base_url=BASE) as public, closing(TestClient(app, base_url=BASE)) as reviewer:
        unlock(reviewer, case_env)
        status = reviewer.get(API + "/monitor").json()
        assert status["unread"] == 0
        assert len(status["notifications"]) == 1 and len(status["sms_outbox"]) == 2
        assert public.post(API + "/track", json=tracking_values(found)).json()["unread_notifications"] == 0
        assert public.post(API + "/track", json=tracking_values(missing)).json()["unread_notifications"] == 1
        assert reviewer.request("DELETE", f"{API}/{found['id']}", json={"confirmation": found["id"]}).status_code == 204
        cleared = reviewer.get(API + "/monitor").json()
        assert not cleared["notifications"] and not cleared["sms_outbox"]
        assert public.post(API + "/track", json=tracking_values(missing)).json()["notifications"] == []


def tracking_values(receipt):
    return {"case_id": receipt["id"], "token": receipt["tracking_token"]}


def test_authorized_report_directory_filters_by_submission_and_serves_thumbnails(case_env):
    from findkin.case_routes import ReportInput, add_report

    with BytesIO() as raw:
        Image.new("RGB", (640, 480), (120, 190, 160)).save(raw, format="PNG")
        photo = b64encode(raw.getvalue()).decode("ascii")
    with TestClient(app, base_url=BASE) as client:
        workspace = client.app.state.cases
        with workspace.sessions.begin() as session:
            found = add_report(session, ReportInput(**sample("found", photo_base64=photo)),
                                  submitted="2026-12-12T22:00:00+00:00")
            missing = add_report(session, ReportInput(**sample("missing", location="West Marina")),
                                    submitted="2026-12-13T00:01:00+00:00")
        found, missing = found['id'], missing['id']
        assert client.get(API, params={"kind": "found"}).status_code == 401
        assert client.get(f"{API}/{found}/photo?thumbnail=true").status_code == 401
        unlock(client, case_env)
        assert client.patch(f"{API}/{missing}/status", json={"status": "Resolved"}).status_code == 200

        day = {"submitted_from": "2026-12-12", "submitted_to": "2026-12-12"}
        items = client.get(API, params={"kind": "found", "q": "community", **day}).json()["items"]
        assert [row["id"] for row in items] == [found]
        assert items[0]["created_at"] == "2026-12-12T22:00:00+00:00" and items[0]["has_photo"]
        assert "contact" not in items[0] and "photo" not in items[0]
        assert not client.get(API, params={"kind": "missing", **day}).json()["items"]
        assert client.get(API, params={"submitted_from": "2026-12-14", "submitted_to": "2026-12-13"}).status_code == 422
        resolved = client.get(API, params={"status": "Resolved", "q": "fictional river"}).json()
        assert [row["id"] for row in resolved["items"]] == [missing]
        assert not client.get(API, params={"q": "%"}).json()["items"]

        full = client.get(f"{API}/{found}/photo")
        thumbnail = client.get(f"{API}/{found}/photo?thumbnail=true")
        assert thumbnail.headers["Cache-Control"] == "no-store" and thumbnail.status_code == 200
        assert Image.open(BytesIO(full.content)).size == (640, 480)
        assert Image.open(BytesIO(thumbnail.content)).size == (256, 192)
        assert client.get(f"{API}/{found}/photo").content == full.content


def test_reviewer_dashboard_metadata_counts_and_direct_decisions(case_env):
    with TestClient(app, base_url=BASE) as client:
        found = make(client, "found", age=25, clothing="Red sweater")
        missing = make(client, "missing", age=34, clothing="Black coat", occurred="2024-10-13")
        completed = make(client, "found", location="Seaside Marina")
        assert client.get(API + "/monitor").status_code == 401
        unlock(client, case_env)
        assert client.patch(f"{API}/{completed}/status", json={"status": "Resolved"}).status_code == 200
        dashboard = client.get(API + "/monitor").json()
        assert dashboard["counts"]["missing"] == 1 and dashboard["counts"]["found"] == 2
        assert dashboard["counts"]["by_status"]["Resolved"] == 1
        assert dashboard["pending"] == dashboard["unread"] == 1
        card, = dashboard["notifications"]
        assert card["missing"]["id"] == missing and card["found"]["id"] == found
        assert card["missing"]["clothing"] == "Black coat" and card["found"]["age"] == 25
        assert any("Location" in value for value in card["reasons"])
        assert any("precedes" in value for value in card["conflicts"])
        assert any("9 years" in value for value in card["conflicts"])
        assert any("Clothing descriptions" in value for value in card["conflicts"])
        assert "reporter@example.test" not in str(card) and "tracking_token" not in str(card)
        mutation = {"related_id": found, "decision": "Potentially Related",
                    "note": "The shared distinguishing details warrant a review.", "mark_read": True}
        for _ in range(2):
            assert client.post(f"{API}/{missing}/links", json=mutation).status_code == 200
        updated = client.get(API + "/monitor").json()
        assert updated["pending"] == updated["unread"] == 0
        result, = updated["notifications"]
        assert result["decision"] == "Potentially Related" and result["read_at"]
        assert len(updated["sms_outbox"]) == 2


def test_periodic_sweep_discovers_existing_unresolved_cases(case_env, monkeypatch):
    from findkin.case_monitor import start_write
    from findkin.case_routes import ReportInput, add_report

    monkeypatch.setenv("FINDKIN_MONITOR_SECONDS", "1")
    with TestClient(app, base_url=BASE) as client:
        unlock(client, case_env)
        wait_for_scan(lambda: client.get(API + "/monitor").json()["runs"])
        with app.state.cases.sessions.begin() as session:
            start_write(session)
            first = add_report(session, ReportInput(**sample("missing")))
            second = add_report(session, ReportInput(**sample("found")))
            add_report(session, ReportInput(**sample("found", location="Granite station")))
        rows = wait_for_scan(lambda: client.get(API + "/monitor").json()["notifications"])
        assert len(rows) == 1
        assert (rows[0]["missing_id"], rows[0]["found_id"]) == (first["id"], second["id"])
        assert client.get(API + "/monitor").json()["last_trigger"] == "Periodic"
        assert client.get(API + "/monitor").json()["sms_outbox"] == []


def test_case_authorization_form_validation_and_private_boundaries(case_env):
    with TestClient(app, base_url=BASE) as client:
        unlock(client, case_env)
        existing = make(client, "missing")
        for changes in ({"name": None}, {"age": 121}, {"age": "20"}, {"location": " "},
                        {"consent": False}, {"consent": 1}, {"occurred": "2024-99-10"},
                        {"photo_base64": "⚠️broken"}, {"photo_base64": "a" * (6 * 1024 * 1024)}):
            response = client.post(API, json=sample("missing", **changes))
            assert response.status_code in (413, 422), response.text
        assert client.post(API, json=sample("found", occurred="2024-10-12T16:30")).status_code == 422
        assert client.post(API, content=b"{}", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.patch(f"{API}/{existing}/status", json={"status": "Identity Confirmed"}).status_code == 422
        assert client.get(API).json()["matched"] == 1
        assert client.get("/assets/cases.sqlite3").status_code == 404
        gallery = client.get("/api/gallery")
        if client.app.state.prototype is None:
            assert gallery.status_code == 503
        else:
            assert gallery.json()["role"] == "Original LFW validation gallery"
        assert existing not in gallery.text
        assert client.get(API, headers={"origin": "https://outside.example.test"}).status_code == 403
        client.headers["Authorization"] = "Bearer incorrect"
        for method, path, body in [
            ("GET", "", None), ("GET", f"/{existing}", None), ("GET", f"/{existing}/contact", None),
            ("GET", f"/{existing}/photo", None), ("GET", f"/{existing}/links", None),
            ("POST", f"/{existing}/links", {}),
            ("PATCH", f"/{existing}/status", {}), ("POST", f"/{existing}/notes", {}),
            ("DELETE", f"/{existing}", {"confirmation": existing}),
        ]:
            response = client.request(method, API + path, json=body)
            assert response.status_code == 401
            assert "reporter@example.test" not in response.text
