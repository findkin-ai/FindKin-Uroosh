# FindKin Viva and Demonstration

## Case workspace rehearsal

Show one fictional report surviving restart and a manually reviewed related
record. Explain why an opposite-kind metadata overlap is a lead for review,
what the date warning means, and why the link decision is stored separately
from status. Point to the explicit contact reveal and case photo controls,
then distinguish both from the isolated CNN demo. Use the
[case demonstration steps](docs/findkin-demo-walkthrough.md).

## Supplementary FEI study rehearsal

- **What does the model predict?** It predicts one of two FEI lighting
  capture slots. Subject IDs group the folds. The separate FindKin model
  ranks gallery identities using embedding similarity.
- **Why split by subject?** All images of one person belong to the same
  outer fold, so a fold's model sees 40 subjects during training and ten
  different subjects at evaluation. Each held-out fold has 20 images.
  Every image is evaluated once per model. The logistic scalers are fit
  only on the training side.
- **How do you get 3,633 parameters?** The three 3 × 3 convolutions have
  80, 1,168 and 2,320 parameters including biases. Adaptive 2 × 2 pooling
  leaves 64 features. The final layer adds 64 weights and one bias.
  Training uses binary cross-entropy on logits, AdamW, learning rate 0.002,
  batch size 16 and 24 fixed epochs.
- **Why can the CNN have better accuracy but catch fewer darker captures?**
  With 50 examples per slot, the CNN got 47 slot-13 and 29 slot-14 cases
  right. The histogram got 41 and 33. The CNN gained six slot-13 decisions
  and lost four slot-14 decisions. Its accuracy was 76% versus 74%, while
  its slot-14 recall was 58% versus 66%.
- **What did the models cost?** The histogram used 1,857 bytes per fold
  with a 0.434 ms mean model-call median. The CNN used 18,407 bytes and
  0.595 ms. These batch-one CPU measurements exclude decoding and
  preparation.
- **Why is there no FEI-derived frontend warning?** The labels describe
  capture slots, and their brightness ranges overlap. The study does not
  connect FEI scores to identity retrieval errors on representative FindKin
  uploads. A warning would need an independently validated operating point
  linked to upload quality or retrieval degradation.

Use the [report supplement](report/fei-lighting-supplement.md) for the comparison.
For the viva, explain the confusion counts using the aggregate figures from
the [full FEI results](docs/fei-capture-condition-results.md). The plots
contain no source photographs.

## Final audit rehearsal

Use [the final IEEE evidence](report/lfw-compliance-report.pdf), [learning
guide](docs/FINDKIN_LEARNING_GUIDE.md), and [live demo](docs/lfw-compliance.md).
Explain how shifted Rank-1 can be 12.5% when gate-aware macro-F1 is zero.
Compare slimming and INT8 on size, latency, rank and FAR. Explain which
candidate score is differentiated for Grad-CAM and why a center-mask
effect shows sensitivity rather than proving a semantic cause.

## Earlier tuned model rehearsal

Start with [the tuning follow-up and demo](docs/lfw-tuned.md).
Be ready to distinguish the matched validation gain (13.75% to 42.5%
Rank-1) from the one-time fresh result (25/100 Rank-1). Explain why a
hard negative can inform training, why the cosine cutoff was frozen at
0.819485, and why the fresh 6% unknown FAR and 3/100 correct accepts
still fall short of a useful gate. The older clean test was left historical.

## Historical initial real-data result

Use the [learning guide](docs/FINDKIN_LEARNING_GUIDE.md) and [LFW workflow](docs/lfw.md).
In the viva, distinguish the 3/80 LFW clean Rank-1 from the 2/80 controls;
explain why all accepted test matches at the frozen threshold were wrong.
Draw the three CNN blocks and walk through a query, the corresponding gallery
index, and the rejection status. Explain why the logistic map improved ECE
but lost to a constant baseline on Brier loss. The final shifted test
remains closed under the student's instruction. Earlier sample commands
below reproduce the historical synthetic demonstration.

## Historical synthetic demonstration

## Local demonstration

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
$FindKinRun = "results/audit-2026-12-13/seed-42"
& $FindKinPython app.py --model "$FindKinRun/findkin_embedding.pt" --gallery "$FindKinRun/gallery.npz"
```

Open `http://127.0.0.1:7860`. Load the synthetic example and find candidates.
Explain what each score means and which gallery the app loaded. Use **Clear**
to reset. Keep the model, config and gallery from the same run. Try `--port
7861` if the port is occupied. If the browser fails, use the headless command
and then show the measured plot.

```powershell
& $FindKinPython -m findkin.demo --model "$FindKinRun/findkin_embedding.pt" --threshold 0.5
& $FindKinPython -m findkin.cli evaluate --model "$FindKinRun/findkin_embedding.pt" --protocol unknown
```

## Questions to practice

| Question | Reasoning to explain in your own words |
|---|---|
| Why did the old CLI report zero? | Its 36 queries used identities 0, 3 and 20. The gallery was a union of train and validation and had none of those identities. Rank cannot recover an absent identity. The threshold accepted all the queries, showing a rejection failure. |
| Why is identity disjointness compatible with retrieval? | Training and test use different identities. Within the test partition, both gallery and query sets contain the test identities using different images. An unknown-query test instead excludes the query identity from the gallery. |
| What does the CNN learn and save? | The convolutions mix local channel and spatial information. Pooling reduces spatial detail. The projection maps pooled features into 128 coordinates. L2 normalization makes the dot product cosine. The classification head is used only to supply a training loss. Draw the tensor shapes from 3×128×128 to the embedding. |
| Why start with cross-entropy? | It is a simple source of class-discriminative supervision with the required custom CNN. It encourages correct training logits. Its objective does not explicitly organize the distances between unseen identities. The experiment established that this particular clean test cannot reveal a training benefit. |
| How would alternatives change the experiment? | Contrastive loss uses positive and negative pairs. Triplet loss compares an anchor, positive and negative with a margin, making sampling and mining important. Supervised contrastive loss uses multiple same-label positives and different-label comparisons within a batch. A Siamese design shares a backbone across image inputs and can support a pair objective. Compare one change at a time on a dataset where existing controls leave room for improvement. |
| How do Rank-K, mAP and AUC differ? | Rank-K asks whether at least one relevant image occurs in the first K. Query AP averages precision at each relevant position, and mAP averages those query APs. Pair AUC evaluates genuine-versus-impostor scoring across cutoffs. It answers a verification question using pairs, while top-candidate correctness answers a query question. |
| Why is high cosine insufficient? | It measures orientation between embeddings. An unknown query can still have a high largest score when compared with many candidates. The 0.5 cutoff accepted 36/36 unknown queries in the seed-42 CLI check. |
| How did you investigate ECE? | Uneven old bin boundaries skipped values. Three wrong predictions at 0.73 returned zero. Correct binning assigns every observation to exactly one bin, so this example has ECE 0.73. A candidate-probability calibration experiment would need independent validation and test outcomes with enough correct and incorrect cases. |
| What did the controls establish? | The trained CNN and two simple baselines tie on clean images. Stable color is sufficient. Background-centering and grayscale tests did not establish what features the CNN uses, because the transforms can leave traces and are applied to both sets. Query-only dimming exposes a clear failure mode. |
| What does the hardware result measure? | About 2.9 to 3.5 ms of model inference for one 128px input with four CPU threads. The saved CPU runtime cannot exercise the detected RTX GPU. |

## Evidence and grading boundaries

Use [the executed metrics](results/audit-2026-12-13/metrics.json) and
[plot](results/audit-2026-12-13/pilot.png). Treat the old report figures and
`results/final_eval.json` as historical. The official rubric was unavailable.
The local [stakeholder requirements](docs/requirements.md) cover retrieval,
rejection, calibration, robustness, efficiency and an authorized shifted test.
Clean synthetic rank and inference efficiency have evidence. Candidate
calibration, satisfactory rejection, high-cost identities and real shifted
targets remain unsupported. AI-assisted code, diagnostics and documentation
are summarized in the [public technical audit](docs/submission-technical-audit.md) and the report's contribution disclosure.
