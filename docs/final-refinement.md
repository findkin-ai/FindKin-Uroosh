# Final FindKin refinement

Work was performed on the local branch `local/findkin-final-refinement` for
the December 16, 2026 AI341 submission. The web redesign and the controlled
[photo-quality study](flower-quality-study.md) serve different purposes.
Photo Search still uses the verified retrieval model and its existing gallery
and cutoff. The quality study appears as saved aggregate research evidence.

## Interface decisions

The home page gives Photo Search one primary action and keeps detailed
benchmark and model information behind an expandable section. Labels in the
search workspace describe photos and review decisions. Research pages preserve
technical names for cosine similarity, Grad-CAM and validation metrics.
The generated foothills illustration contains no dataset imagery or people.

Uploads can be selected or dropped, and a preview can be replaced by dropping
a new file. The interface gives format and size guidance before submission.
The frozen classifier can still rank a valid non-face image, so the photo
workflow explains this limitation explicitly. Candidate cards display direction
and magnitude through rank and cosine, with the threshold, score definition and
single-query timing available on demand.

Light and dark palettes follow the initial system setting and remember the
user's subsequent choice. The main document scrolls as a single page on
desktop. At tablet and mobile widths, navigation becomes a dismissible drawer
with keyboard focus containment and restoration. Existing reduced-motion
preferences also apply to loading indicators.

## Verification

| Check | Result |
| --- | --- |
| Production TypeScript and Vite build | Passed |
| Full Python suite | 31 passed, four dependency deprecation warnings |
| Edge localhost browser test | Passed at desktop 1440 px, tablet 768 px and mobile 390 px widths |
| Photo selection and drag-and-drop | Passed, including preview, reset, repeated requests and FK-022/FK-003 gate outcomes |
| Invalid and out-of-domain images | UI format and 8 MiB handling passed. The API rejected corrupt, GIF, empty and oversized pixel inputs. A valid non-face image was ranked and the interface displayed its face-detection limitation. |
| Research workflows | Passed for gallery and preview, Grad-CAM, robustness controls, all analytics sections and the new quality study |
| Accessibility interactions | Passed for skip-navigation, keyboard range controls, menu Escape and focus restoration, theme toggle and theme persistence |
| Browser errors and networking | No unexpected HTTP errors, JavaScript console errors or remote page requests. A deliberately corrupted upload returned HTTP 422. |
| Retrieval CPU model and ranking | 16 prepared-example calls, 2.317 ms median and 1.773–5.062 ms observed range. This excludes image decoding and HTTP overhead. |

Run the same checks with the launcher running for the browser test.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
npm.cmd --prefix web run build
& $FindKinPython -B -m pytest -q -p no:cacheprovider
& $FindKinPython -B scripts/smoke_findkin_browser.py --screenshots docs/screenshots
```

### Screenshots

- [Homepage](screenshots/findkin-monitor-home.png)
- [Reviewer dashboard](screenshots/findkin-review-dashboard.png)
- [Fictional connection](screenshots/findkin-review-connection.png)
- [Mobile reviewer](screenshots/findkin-review-mobile.png)

The browser captured these views using a fresh temporary workspace and generated attachments.

## Private submission and public release

The working frontend's About page now identifies the academic context without
exposing student identifiers. The earlier local commit still includes those
identifiers, and the existing university ZIP contains them as well. Review the
release branch history before public sharing and retain the current academic
bundle for private submission. The FEI archive, LFW images, Flowers archive
and locally generated model checkpoints stay in ignored directories. The
quality tab includes only aggregate numeric evidence.
