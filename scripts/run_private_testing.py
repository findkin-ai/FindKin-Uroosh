"""Replay fictional FindKin scenarios and export only sanitized checks and timings."""
import argparse
from base64 import b64decode, b64encode
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from findkin.case_routes import clean_photo
from findkin.web import app
from scripts.seed_case_demo import synthetic_attachment


ROOT = Path("data/private-testing").resolve()
API = "/api/cases"
SCENARIOS = {
    "missing-first": ("missing", True, True),
    "found-first": ("found", True, True),
    "unrelated-different": ("missing", False, False),
    "unrelated-similar": ("found", True, False),
}
EXPECTED = {
    "case": "Attach both originals to their own reports, observe the metadata suggestion decision, exercise reviewer notifications and check persistence after restart.",
    "research": "Run the frozen development examples and uploaded image path, verify cutoff handling, reject a corrupted payload and check robustness.",
}


def private_image(name, folder):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Use a plain filename in its specified private folder.")
    parent = (ROOT / folder).resolve()
    path = (parent / name).resolve()
    if not parent.is_relative_to(ROOT) or path.parent != parent or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Use a JPEG or PNG stored inside its specified private folder.")
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("An assigned image is missing or exceeds 4 MiB.")
    return path.read_bytes()


def load_assignments():
    plan = ROOT / "scenarios.json"
    if not plan.is_file() or plan.resolve().parent != ROOT:
        raise ValueError("Create private-testing/scenarios.json using the documented template.")
    config = json.loads(plan.read_bytes())
    if config.get("authorized") is not True:
        raise ValueError("The private scenario plan must confirm authorization for these images.")
    entries = config.get("scenarios", {})
    if set(entries) != set(SCENARIOS):
        raise ValueError("Assign both roles for each of the four named scenarios.")
    cases = {}
    for key, assignment in entries.items():
        cases[key] = {
            role: private_image(assignment.get(role), "unrelated" if key.startswith("unrelated") else role)
            for role in ("missing", "found")
        }
    probes = config.get("robustness", [])
    if not isinstance(probes, list):
        raise ValueError("The optional robustness field must be a list of image filenames.")
    return cases, [private_image(name, "robustness") for name in probes]


def expect(condition, failure):
    if not condition:
        raise AssertionError(failure)


def call(client, timings, label, method, path, *, status=200, **kwargs):
    started = perf_counter()
    response = client.request(method, path, **kwargs)
    timings.setdefault(label, []).append(round((perf_counter() - started) * 1000, 3))
    expect(response.status_code == status, f"{label}: expected HTTP {status}, received {response.status_code}.")
    return response


@contextmanager
def isolated_app(path):
    settings = {"FINDKIN_CASE_DIR": str(path), "FINDKIN_CASE_DEMO": "1", "FINDKIN_MONITOR_SECONDS": "1"}
    with patch.dict("os.environ", settings), TestClient(app, base_url="http://127.0.0.1",
                                                        client=("127.0.0.1", 49100)) as client:
        yield client


def reviewer(client, timings):
    token = call(client, timings, "reviewer entry", "POST", API + "/demo/enter").json()["reviewer_token"]
    return {"Authorization": "Bearer " + token}


def fictional(kind, similar, photo):
    related = similar or kind == "missing"
    return {
        "kind": kind, "name": "Fictional Avery Linden" if kind == "missing" else None,
        "occurred": "2024-10-11" if kind == "missing" else "2024-10-12T16:30:00+05:00",
        "age": 24 if related else 71,
        "location": "Willow Community Park" if related else "North Marina Pier",
        "clothing": "Mint jacket" if related else "Gray denim",
        "distinguishing": "Orange scarf" if related else "No visible accessories",
        "notes": "Fictional scenario for local FindKin testing.",
        "contact": "fictional-reporter@example.test", "consent": True,
        "photo_base64": b64encode(photo).decode("ascii"),
    }


def run_case(key, path, timings, pictures):
    first, similar, related = SCENARIOS[key]
    second = "found" if first == "missing" else "missing"
    payloads = {role: fictional(role, similar, photo) for role, photo in pictures.items()}
    receipts = {}
    with isolated_app(path) as client:
        headers = reviewer(client, timings)
        for role in (first, second):
            receipts[role] = call(client, timings, "submit report", "POST", API, status=201, json=payloads[role]).json()
        data = call(client, timings, "monitor inbox", "GET", API + "/monitor", headers=headers).json()
        ids = {role: receipt["id"] for role, receipt in receipts.items()}
        matches = data["notifications"]
        expect(len(matches) == int(similar), "Metadata suggestions differ from the scenario expectation.")
        if similar:
            expect(matches[0]["missing"]["id"] == ids["missing"] and matches[0]["found"]["id"] == ids["found"],
                   "The suggestion did not retain the submitted missing and found roles.")
        for role, case_id in ids.items():
            endpoint = f"{API}/{case_id}/photo"
            call(client, timings, "unauthorized attachment", "GET", endpoint, status=401)
            photo = call(client, timings, "authorized attachment", "GET", endpoint, headers=headers)
            expect(photo.content == clean_photo(payloads[role]["photo_base64"]), "An attachment was swapped or changed.")
        expect(not data["sms_outbox"], "A simulated SMS was recorded before review.")
        if similar:
            decision = "Potentially Related" if related else "Dismissed"
            call(client, timings, "record review", "POST", f"{API}/{ids['missing']}/links", headers=headers,
                 json={"related_id": ids["found"], "decision": decision,
                       "note": "Fictional review checked the intended scenario.", "mark_read": True})
    with isolated_app(path) as client:
        headers = reviewer(client, timings)
        data = call(client, timings, "monitor after restart", "GET", API + "/monitor", headers=headers).json()
        expect(len(data["sms_outbox"]) == (2 if related else 0), "Simulated outbox count changed or was unexpected.")
        expect(data["pending"] == 0 and len(data["notifications"]) == int(similar), "Review state did not persist.")
        for role, receipt in receipts.items():
            listing = call(client, timings, "case directory", "GET", API, headers=headers, params={"kind": role}).json()
            expect([item["id"] for item in listing["items"]] == [receipt["id"]], "Directory did not retain the filed report.")
            tracking = {"case_id": receipt["id"], "token": receipt["tracking_token"]}
            record = call(client, timings, "private tracking", "POST", API + "/track", json=tracking).json()
            expect(record["id"] == receipt["id"] and len(record["notifications"]) == int(related),
                   "Tracking or reporter notification did not persist.")
    return ("Observed a false suggestion for intentionally unrelated fictional reports with matching metadata; "
            "dismissal persisted and produced no reporter notices.") if similar and not related else (
            f"Both reports and their attachments were verified, and review/tracking persisted. Related suggestions: {int(similar)}."
        )


def run_research(path, timings, generated, extras):
    with isolated_app(path) as client:
        health = call(client, timings, "research readiness", "GET", "/api/health").json()
        if not health["ready"]:
            return "SKIP", "Frozen local research bundle unavailable."
        cutoff = call(client, timings, "model info", "GET", "/api/model").json()["cutoff"]
        for label, expected in (("FK-022", True), ("FK-003", False)):
            result = call(client, timings, "prepared CNN inference", "POST", f"/api/examples/{label}/inference").json()
            expect(result["above_cutoff"] == expected and result["cutoff"] == cutoff,
                   "A frozen development decision or cutoff changed.")
        measures = []
        for photo in [generated, *extras]:
            result = call(client, timings, "uploaded CNN inference", "POST", "/api/inference", content=photo).json()
            candidates = result["candidates"]
            expect(bool(candidates) and result["above_cutoff"] == (candidates[0]["score"] >= cutoff),
                   "Uploaded image inference returned an inconsistent rejection decision.")
            measures.append(result["latency_ms"])
        timings["CNN model and ranking (server-reported)"] = measures
        call(client, timings, "corrupted image rejection", "POST", "/api/inference", status=422, content=b"invalid image")
        perturbed = call(client, timings, "research robustness", "POST", "/api/robustness/FK-022",
                         json={"brightness": .35, "blur": 5}).json()
        expect(perturbed["clean"]["candidates"] != perturbed["altered"]["candidates"],
               "The controlled perturbation did not affect candidate scores.")
    return "PASS", f"Both frozen decisions, uploaded image processing ({len(measures)}), invalid input and live perturbation verified."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-plan", action="store_true", help="Read only the authorized local scenarios.json")
    parser.add_argument("--research", action="store_true", help="Also run the separate frozen research workflow")
    parser.add_argument("--output-name", default="framework-smoke.json", help="New report filename in private-testing/test-results")
    args = parser.parse_args()
    name = Path(args.output_name)
    if str(name) != name.name or name.suffix != ".json":
        parser.error("Use a plain new .json report filename.")
    destination = ROOT / "test-results"
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve().parent != ROOT:
        parser.error("The output directory must remain inside private-testing.")
    path = destination / name
    if path.exists():
        parser.error("Choose a new output name to preserve earlier test evidence.")
    generated = {role: b64decode(synthetic_attachment(color)) for role, color in
                 (("missing", "#badbd1"), ("found", "#9ac5b0"))}
    photos, probes = ({key: generated for key in SCENARIOS}, [])
    if args.private_plan:
        try:
            photos, probes = load_assignments()
        except (ValueError, TypeError, AttributeError, OSError):
            parser.error("The private plan is incomplete, invalid, or references unavailable images. See the runbook.")
        if probes and not args.research:
            parser.error("The plan contains research-only images. Use --research to exercise them.")
    results, timings = [], {}
    with TemporaryDirectory(prefix="findkin-private-validation-") as directory:
        for key in (*SCENARIOS, "research"):
            expected = EXPECTED["research" if key == "research" else "case"]
            started = perf_counter()
            try:
                if key != "research":
                    status, actual = "PASS", run_case(key, Path(directory) / key, timings, photos[key])
                elif args.research:
                    status, actual = run_research(Path(directory) / key, timings, generated["found"], probes)
                else:
                    status, actual = "SKIP", "Research checks were not requested."
            except AssertionError as exc:
                status, actual = "FAIL", str(exc)
            except Exception as exc:
                status, actual = "FAIL", f"Unexpected {type(exc).__name__}; inspect the local application logs."
            results.append({"scenario": key, "expected": expected, "actual": actual, "status": status,
                            "wall_ms": round((perf_counter() - started) * 1000, 3)})
    summary = {key: {"count": len(values), "median_ms": median(values), "max_ms": max(values)}
               for key, values in sorted(timings.items())}
    with path.open("x", encoding="utf-8") as output:
        json.dump({"input": "private authorized inputs" if args.private_plan else "generated fixture inputs",
                   "results": results, "timings": summary}, output, indent=2)
        output.write("\n")
    print(", ".join(f"{item['scenario']}: {item['status']}" for item in results))
    return int(any(item["status"] == "FAIL" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
