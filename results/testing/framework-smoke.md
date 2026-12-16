# FindKin end-to-end framework smoke test

Validated on December 14, 2026 (PKT), using generated fictional attachments
and the authorized frozen development examples. The run did not use
user-supplied photographs. See [the runbook](../../docs/private-testing.md)
and [the measured JSON record](generated-validation-2026-12-14.json).

| Scenario | Expected | Observed | Status |
|---|---|---|---|
| Missing report first | Automatic metadata suggestion, correct role-specific photos, manual approval and two simulated notices | One suggestion, both processed attachments matched the submitted role, and both reporter notices and two SMS records survived restart | Pass |
| Found report first | Same behavior with the opposite submission order | Same result, with the correct role placement maintained | Pass |
| Unrelated with different metadata | Keep both reports in the directory without a suggestion | Two visible reports, zero suggestions and zero notices | Pass |
| Unrelated with similar metadata | The metadata rule may suggest the pair. Human dismissal must leave both reporters unnotified | One false lead was observed. Dismissal and both reports survived restart with no notices or SMS entries | Pass |
| Frozen CNN research | Prepared controls exercise acceptance and rejection. Upload preprocessing and corruption checks remain functional | Both cutoff decisions reproduced, a generated upload produced valid rankings, invalid bytes returned 422 and dimming plus blur changed the rankings | Pass |
| Edge reviewer UI | Report details, paired previews, mobile layout and directory navigation persist after a server restart | The isolated browser suite passed, including report tracking, side-by-side inspection, review and confirmed deletion of its own test report | Pass |

| Selected timing | Requests | Median |
|---|---:|---:|
| Report submission | 8 | 12.01 ms |
| Private attachment response | 8 | 2.80 ms |
| Case-directory request | 8 | 3.81 ms |
| Private tracking request | 8 | 4.14 ms |
| Generated image upload and inference | 1 | 3.93 ms |
| CNN forward and ranking, reported by the server | 1 | 1.56 ms |

The total times use local test transport. The CNN-only row is the
server-reported model and ranking interval from one generated upload.

[Generated case pair](connection-generated.png) ·
[Generated report directory](found-directory-generated.png)

**Observed limitation.** Similar fictional report details alone triggered a false
suggestion. Keep the rationale and human-review step, and use a larger set of
adversarially similar fictional pairs if measuring false-suggestion frequency.
This small scripted suite measures workflow behavior. It does not estimate
identity accuracy or a false-suggestion rate. The user-image scenarios are
pending explicit file assignments and confirmation of authorization.

**Public snapshot check.** The case browser suite initially flagged the
optional research model's HTTP 503 as a case failure when the private bundle was
absent. Its revised check allows that response only for the model endpoint and
only when the research health endpoint confirms the bundle is unavailable.
