# Pen or Paper? Shortcut-controlled evaluation of AI-generated Bengali signature detection

Code, data and per-image results for the paper under review.

## Layout

| Path | Content |
|---|---|
| `code/sigdet_pipeline.py` | Full digital pipeline: de-duplication, grouped folds, views (orig / binary / stroke / bg-only), shortcut probe, 5 CNNs, CLIP linear probe, leave-one-generator-out, degradations, external detectors, Grad-CAM, bootstrap CIs. Runs on a Kaggle GPU. |
| `code/physical_eval.py` | Physical (phone) test: re-trains the fold models with the same protocol and scores phone photos. |
| `code/HOW_TO_RUN.md` | Step-by-step instructions. |
| `prompts/PROMPTS.md` | Generator models and the exact prompts. |
| `dataset/AI/` | All 1,059 AI-generated signature images (gemini/<writer>/, qwen/<writer>/, gpt/). |
| `dataset/gpt_names.csv` | Bengali name transcribed from each GPT image (used for grouping). |
| `dataset/Printed Ai/` | Phone photos of 100 printed AI signatures. |
| `dataset/physical_metadata.csv` | Physical test list. `source_rel` links each printed image to its digital original. |
| `dataset/genuine/FILES_USED.txt` | The 993 BHSig260-Bengali genuine files used (after de-duplication). |
| `results/digital/` | Kaggle outputs: `summary_all.csv` (all metrics with 95% CIs), `predictions.csv` (every out-of-fold prediction), `runs.jsonl`, folds, features, Grad-CAM statistics and figures. |
| `results/physical/` | Physical-test predictions and summary. |

## Data that is not included

* **Genuine signatures** come from the Bengali part of BHSig260 and are not redistributed here.
  Obtain the dataset from its authors and place each writer's files in `dataset/genuine/<writer id>/`
  (see `FILES_USED.txt` for the exact files).
* **Volunteer signatures** (100 phone photos from 30 volunteers) were collected for this study only and
  are not released, to protect the volunteers. Their rows remain in `physical_metadata.csv` with anonymous IDs.

## Reproduce

```bash
pip install torch torchvision transformers scikit-learn scikit-image opencv-python pandas pillow
SIGDET_DATA=dataset SIGDET_OUT=results/digital python code/sigdet_pipeline.py      # digital experiments
SIGDET_DATA=dataset SIGDET_OUT=results/physical python code/physical_eval.py        # physical test
```
