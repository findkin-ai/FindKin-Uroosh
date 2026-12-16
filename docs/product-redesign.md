# FindKin case workspace and image-quality research

Run from the project root on Windows.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start-findkin.ps1 -Rebuild
```

Open http://127.0.0.1:8000. For the dedicated local fictional reviewer workflow, append `-DemoCases` to the command. The browser screenshot harness uses a temporary database and separate loopback port. It captures only fictional case reports and the existing permitted facial research demo assets.

## Case workspace

Submit and track reports from the case navigation. An authorized reviewer can filter the report directories in a responsive table and open a report or confirm deletion. The existing notifications, simulated SMS outbox, photo access rules and metadata link suggestions remain in the reviewer workflow.

The visual system uses a locally served Inter variable font under the SIL Open Font License, forest-green accents, restrained borders and shared light and dark design tokens. Research tables remain keyed and scroll independently on narrow screens. Use the print control to print the active image-quality research view.

## Experimental image-quality assessment

The assessment uses the selected R6 residual CNN with the seed 42 checkpoint. It checks the checkpoint hash and byte length against the local frozen study and loads its seed-specific calibration temperature. Preprocessing decodes one JPEG or PNG image, applies EXIF orientation, converts to RGB, takes a Lanczos center fit at 192 × 192 pixels and scales the tensor to [0, 1]. The API applies softmax to the logits divided by the calibration temperature. The measured time spans decoding, preprocessing and the CPU prediction.

The output categories are Clean, Blur, Low light, JPEG compression and Occlusion. Flowers images supplied the training, validation and evaluation evidence. Confidence can be unreliable on human photographs. This experimental module has no access to reviewer records and does not attach, block, rank or link cases.

The analytics endpoint reads the local `TARGET_DRIVEN_DNN_RESEARCH` package. It serves saved final metrics, development training histories and matched ablations, efficiency figures, and saved development Grad-CAM images. It does not score any of the research partitions. Keep the verified package beside the source tree to enable these features. The quality endpoints report an unavailable bundle if the local required files are missing.

## Verification

```powershell
python -m pytest -q -p no:cacheprovider tests
npm.cmd --prefix web run build
python -m scripts.smoke_case_browser
python -m scripts.capture_product_redesign after --verify-facial
```

Selected publishable screenshots are organized under [before](screenshots/product-redesign/before) and [after](screenshots/product-redesign/after). Review screenshots before public distribution if the demonstration inputs or runtime environment change.
