# Target-driven image-quality research

This research supplement covers Clean, Blur, Low light, JPEG compression and Occlusion on Flowers images. Open the [final report](01_Reports/FINAL_RESEARCH_REPORT.pdf), [executed notebook](02_Notebooks/Target_Driven_Final_Analysis.ipynb), [three-seed comparisons](03_Metrics/three-seed-comparison.csv), or [freeze receipt](09_Reproducibility/final/opening-receipt.json).

The checkout includes final selected weights for all twelve comparator and R6 fits, their training histories and configurations, the saved predictions, analysis figures and the experiment source snapshots. The local assessment uses R6 seed 42. The frozen research evaluation was run once. The application and notebook read the saved evidence.

The original Flowers archive, standalone example image collection and resumable optimizer checkpoints stay local. See the [Flowers license and original credits](08_Datasets/LICENSE.txt) and [Grad-CAM image-level attribution](08_Datasets/gradcam-attribution.csv) for the photographs appearing in the research figures. Original-image attribution is also listed for the other visual panels in [visual-attribution.csv](08_Datasets/visual-attribution.csv).

The results apply to Flowers images under controlled corruptions. The model has yet to be independently validated on human photographs.
