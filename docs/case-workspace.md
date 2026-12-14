# Local fictional case workspace

FindKin keeps public reporting, private reporter tracking, and reviewer access
separate. The frozen Photo Search CNN still compares queries against its
authorized academic gallery. Case data and photos remain outside the gallery,
model, calibration, and evaluation.

## Classroom startup

Use the existing FindKin Python environment with `requirements-web.txt`.
From the project root:

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -B -m scripts.seed_case_demo
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start-findkin.ps1 -DemoCases
```

At **http://127.0.0.1:8000**, reporting and tracking work without sign-in.
In **Reviewer workspace**, select **Enter Reviewer Workspace**. Demo mode
must be explicitly enabled by `-DemoCases` and checks both the incoming peer
and request host for loopback. The demo button issues a process-local reviewer
bearer token for fictional records. A fresh process generates a new one.
Reloading or leaving the reviewer workspace clears its token from the UI.

Demo data is in `%LOCALAPPDATA%\FindKin\case-demo-workspace`. Protected data
continues to use `%LOCALAPPDATA%\FindKin\case-workspace`. Starting without
`-DemoCases` restores operator-key reviewer access. The protected key remains
in the protected workspace's `operator.key` file. Both configurations
permit submissions and private reporter tracking. An override through
`FINDKIN_CASE_DIR` puts demo data in a `demo` subdirectory. A separate
directory marker prevents opening a demo database in protected mode or an
existing protected database in demo mode.

The seeder adds three fictional records and synthetic attachments without
overwriting existing fixture IDs. It simulates a found submission on March 13
and a matching missing submission on March 17, 2024. The missing report describes
a last-seen date of March 13. A third, unrelated found report has a different
location, age and description. The two report templates in the demo UI use
another fictional location for live submissions. See the
[instructor walkthrough](findkin-demo-walkthrough.md) for both paths.

## Public submissions and private receipts

Submit through **I Found Someone** or **Someone Is Missing**. Required labels,
date and location controls, optional drag-and-drop attachment preview, and a
submission progress state are available without an operator key.
The response shows a case ID and an independent, random tracking token. Copy
and save both. The token is returned at creation and held in browser memory.
The database holds only its SHA-256 digest. Existing cases created before
private tracking remain reviewer-accessible, but they do not have tracking tokens.

**Track My Report** sends the ID and token in the request body. The result
contains only report type, status, creation time, status changes and reviewer-approved notices. It excludes
personal fields, contact, notes, links, and attachments. Incorrect case/token
pairs receive the same response. Tokens stay outside URLs, browser persistent
storage and Git. There is no lost-token recovery in this prototype.
[OWASP REST security guidance](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html)

## Review and storage

**Reviewer workspace** opens the comparison dashboard. Each **Potential
Case Connection** card shows the missing report on the left and the found
report on the right, with matched-size photos loaded through the authorized
attachment endpoint. Cards show ages, dates, locations, clothing, discovery
time and reasons or differences to verify. **View Full Details** opens both
reports, including additional notes, and links to individual cases. Individual
case pages still support private notes, status changes and deletion by
entering the exact case ID.

Structured suggestions consider opposite kinds with at least 50% normalized
location-word overlap and dates within 14 calendar days. They also require
age within five years or shared clothing or distinguishing terms. If found date
precedes last-seen date, a visible chronology flag accompanies the suggestion.
Closed or resolved cases are omitted from new suggestions. Review decisions
and status changes are separate. Neither one establishes identity or verifies
reunification.

## Automatic monitoring and notifications

FindKin checks the new report against unresolved reports of the opposite kind
in the submission transaction. A worker runs a full unresolved-report sweep
at server startup and every 30 seconds while the server runs. Set
`FINDKIN_MONITOR_SECONDS` to change the interval for a local test. The dashboard
shows the last successful check, trigger, pending count and monitor status.
**Retrying** means a periodic check failed. The worker tries again on the next
interval. Each restart starts a sweep. There are no persistent per-report jobs.

The database stores one reviewer discovery per canonical found/missing pair.
The dashboard refreshes automatically and sorts each queue by newest discovery.
Pending and reviewed connections have separate views. Opening a full report or
saving a decision records a read timestamp. **Approve Further Investigation &
Notify** opens a confirmation dialog and requires a review note. Approval adds
one in-app notice and one simulated SMS record for each reporter. Dismissing a lead or updating status
alone does not create notices. Unique keys prevent duplicate notices and simulated
messages after repeated sweeps or repeated approvals. The simulated outbox has
no provider or delivery address. Reporter inboxes refresh while open and show
only notifications for the verified ID and token.

SQLite stores the report and its receipt in one transaction. Each case route
is separate from the CNN API. Uploads allow one JPEG or PNG up to 4 MiB and
16 megapixels. The server decodes the file, applies orientation, and re-encodes
it as a bounded JPEG without the original filename or EXIF metadata.
Attachments are stored as BLOBs outside the web root. Reviewer responses omit
contact and photos unless their private endpoints are requested. All case API
responses use no-store caching. [OWASP file upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)

| Table | Purpose |
| --- | --- |
| `cases` | Random case ID, kind, missing-only name, date or offset-aware found timestamp, age, location, descriptions, notes, consent, private contact and photo, status, and UTC creation and update timestamps. |
| `case_tracking` | Case foreign key and a unique SHA-256 token digest. No reusable cleartext token. |
| `case_activity` | Case foreign key, event, message and UTC timestamp. Only creation and status events reach a reporter. |
| `case_links` | Unique ordered found/missing foreign-key pair with review decision, rationale and update date. |

The monitor adds four tables. `case_discoveries` holds a unique found/missing
pair and creation and reviewer-read timestamps. `case_reporter_notifications`
holds one notice per discovery and recipient with creation and read timestamps.
`case_simulated_sms` has one row per reporter notice.
`case_monitor_state` holds the timestamp, trigger and count of completed checks
without storing case IDs. All case-specific records use cascading foreign keys.

Deleting a case cascades to its tracking token, links, activity, alerts,
reporter notifications and matching outbox records. The active
database removes that case's contact and attachment with the report. A surviving
case's history may include the deleted case's opaque ID.

## API

| Endpoint | Access and purpose |
| --- | --- |
| `GET /api/cases/config` | Public. Local demo availability flag. |
| `POST /api/cases` | Public. Validate the report, save it and return its ID and one-time receipt. |
| `POST /api/cases/track` | Private receipt. JSON `case_id` and `token`. |
| `POST /api/cases/demo/enter` | Explicit localhost demo mode. Issues the current process's reviewer token. |
| `GET /api/cases/access`, `GET /api/cases` | Reviewer. Verify access or list cases with type, status, case ID and pagination filters. |
| `GET /api/cases/{id}`, `GET /api/cases/{id}/links` | Reviewer. Details, timeline, and suggestions and reviews. |
| `GET /api/cases/monitor` | Reviewer. Counts, monitor status, timestamps, paired preview metadata, reasons and differences, pending reviews, and simulated outbox. |
| `POST /api/cases/monitor/notifications/{id}/read` | Reviewer. Persist the reviewer-read timestamp. |
| `POST /api/cases/track/notifications/{id}/read` | Private receipt. Mark a notice read for the verified owner of that report. |
| `GET /api/cases/{id}/contact`, `GET /api/cases/{id}/photo` | Reviewer. Explicit private field access. |
| `POST /api/cases/{id}/links`, `POST /api/cases/{id}/notes` | Reviewer. Record link disposition and rationale or add a review note. |
| `PATCH /api/cases/{id}/status`, `DELETE /api/cases/{id}` | Reviewer. Update administrative status or delete the case with matching ID confirmation. |

## Verification and limits

The full Python suite passed **39 tests**. TypeScript and Vite built
successfully. The Edge case run exercised filing before login, upload preview,
removal and drag-and-drop, a server process restart, token tracking, the
local reviewer button, both side-by-side photos, link review, resolution,
unrelated-case exclusion and mobile layout. Python also checked the reverse
reporting order, invalid uploads, protected-mode isolation, uniform tracking
failures, and rejection of reporter tokens on reviewer endpoints. Monitoring
coverage includes a periodic sweep finding existing unresolved reports, approval
and dismissal, duplicate prevention after repeated scans and reviews, unread
persistence across restart, outbox records, and cascading deletion. Edge also
verified the notification center at 390 px width and reporter read controls.

```powershell
& $FindKinPython -B -m pytest -q -p no:cacheprovider
npm.cmd --prefix web run build
& $FindKinPython -B -m scripts.smoke_case_browser --screenshots docs/screenshots
& $FindKinPython -B scripts/smoke_findkin_browser.py
```

[Reviewer dashboard](screenshots/findkin-review-dashboard.png) ·
[Desktop connection card](screenshots/findkin-review-connection.png) ·
[Mobile connection card](screenshots/findkin-review-mobile.png).
Screenshots omit receipts, tokens and reporter contacts.

This is a fictional, single-machine classroom prototype. The ordinary
reviewer mode has one shared operator role. In Demo Reviewer Mode, any
person at the local browser can enter the isolated demo workspace, so store
only fictional reports there. SQLite is unencrypted by the app. The
system has no identity confirmation, emergency dispatch, multi-user accounts,
or operational safeguards for real investigations. Keep keys, databases and
restricted photographs outside the submission.
