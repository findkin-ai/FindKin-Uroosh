# FindKin instructor walkthrough

## Fictional case workflow

Open the running demo at **http://127.0.0.1:8000**. To control a live restart
from a PowerShell window, start a second instance there with
`powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start-findkin.ps1 -DemoCases -Port 8001`
and use **http://127.0.0.1:8001** throughout. The two instances use the same
demo database by default. Run the seed command in the
[setup guide](case-workspace.md) if the prepared reports are absent.

1. From Home, choose **I Found Someone**, then **Load fictional example**.
   Point out the location, found time, and synthetic attachment preview.
   Use **Remove attachment** and load the example again to restore it.
   Confirm authorization and click **Submit report**. Save the case ID and
   private tracking token. Use **Track My Report** to show **Open**. Avoid
   projecting or reading the full token to the audience.
2. In the PowerShell window for the demo instance, press Ctrl+C and run the
   same `-DemoCases -Port 8001` command again. Reload, select **Track My Report**,
   and enter the saved values. The same report still shows **Open**.
3. Open **Someone Is Missing**, select **Load fictional example**, confirm
   authorization and submit. These live templates use Cedarbridge Library
   Courtyard, separate from the seeded Willow Community Park pair.
4. Choose **Reviewer workspace → Enter Reviewer Workspace**. Show the totals,
   **Last check**, and the unread badge on the new **Potential Case Connection**
   card. Compare the missing and found photos directly and discuss the report
   reasons and differences. Use **View Full Details** if you want to open both
   reports' notes.
5. Click **Approve Further Investigation & Notify**, enter the review note,
   and confirm. Show the success message, **Reviewed connections**, and the
   two entries in the expandable **Simulated SMS outbox**. Open **Track My
   Report** with the original found-report token to show its private notice.
   Updating an individual case status is a separate action.
6. The prepared fictional alert pairs `FK-DE00000000000001` with
   `FK-DE00000000000002`. Show the simulated March 13 and March 17 submission
   dates in their timelines. The Oakridge Transit Hall report remains unrelated.
   Confirm the link using either this seeded pair or a fresh pair from steps 1–3.
   Use a fresh pair to show receipt tracking, since seeded secrets are not displayed.

Keep records fictional. Open **Photo Search** separately to demonstrate
the frozen CNN. Resolution records an administrative status.

## Frozen CNN research demonstration

Start the [localhost app](findkin-web.md) before the presentation. Check that
the header reports **Local model ready**. Use the theme button to select a
presentation-friendly palette and open the technical details on **Home**.

| Time | Action and explanation |
| --- | --- |
| 0:00–0:35 | Open **Home** and expand **Technical details and measured results**. Introduce FindKin as an AI341 research prototype for ranking candidates for human review. Show the fresh final cohort’s 25% Rank-1 and 53% Rank-5 before rejection, then point out that only 3 of 100 enrolled queries were accepted correctly and 9 of 150 unknown queries passed the gate. |
| 0:35–1:35 | In **Photo Search**, select **FK-022** and run retrieval. Its leading candidate passed the 0.8195 gate in the local check. Explain that the CNN encodes an aligned crop as a unit 128-D vector and cosine is a dot product with a gallery embedding. Select **FK-003** and rerun. The leading identity is correct in this example but its score falls below the cutoff. |
| 1:35–2:15 | Click the arrow beside a candidate for **Explain a Result**. Point to the prepared input, heatmap and overlay. Explain that Grad-CAM uses gradients of one cosine score with respect to the query’s last convolutional map. The color shows local attribution for that score. |
| 2:15–2:55 | Open **Image Robustness Lab**, choose **FK-022**, reduce brightness and add center occlusion. Apply the changes and compare the two rankings and gate decisions. Each run uses one development example and the same frozen gallery. |
| 2:55–4:00 | In **Research Results**, show the original-validation comparison (13.75% CE to 42.5% for the selected triplet recipe), then **Calibration** and **Robustness and efficiency**. Describe training changes as a recipe comparison. The saved paired test fell from 23.75% to 12.5% Rank-1 under the fixed shift, and the tuned model rejected all 80 shifted probes. |
| 4:00–4:30 | Use **Model Details** to summarize the three convolution blocks, the spatial pooling grid and the cross-entropy plus triplet objective. Close with the need for independent verification and the limits of aligned LFW portraits. |

If asked about the additional experiment, open **Research Results → Photo
quality study**. Explain why the statistical baseline led on controlled flower
images and why the experiment has no deployed upload warning. See the
[full quality study](flower-quality-study.md).

If the demo build is unavailable, run the Gradio command in the
[local setup guide](findkin-web.md). Use the saved IEEE report and analysis
notebook to show test evidence if the runtime cannot start.
