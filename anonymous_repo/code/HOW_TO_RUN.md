# Revision experiments: how to run

## A. Label the GPT names (about 15 minutes, required)

1. Open `gpt_name_labeling/gpt_sheet_01.png` ... `gpt_sheet_07.png`.
2. Fill the `name` column of `gpt_name_labeling/gpt_names.csv` with the name written
   in each image. Bengali script or romanised are both fine, but **spell the same
   name the same way every time** (all "Nusrat Jahan" images must get exactly the
   same text). If an image is unreadable, write `unreadable` followed by the file
   number (for example `unreadable 0019`), so it becomes its own group.
3. Save as UTF-8 CSV and keep the file name `gpt_names.csv`.

Why: GPT was prompted with common names and the same name was generated several
times (e.g. 0004, 0013 and 0033 are all "Nusrat Jahan"). Splitting by image put
the same name in train and test. With this file the code splits GPT by name.

## B. Upload to Kaggle

1. Make a zip containing the `dataset/` folder (with `genuine/` and `AI/`) and
   `gpt_names.csv` placed directly inside `dataset/`.
2. Kaggle -> Datasets -> New dataset -> upload the zip. Keep it **private**.
3. New Notebook -> Add input -> your dataset.
4. Settings: Accelerator **GPU T4 x2** (or P100), Internet **On**
   (Internet needs a phone-verified Kaggle account).
5. Upload `sigdet_pipeline.py` too (add it to the same dataset, or paste it into
   a single code cell), then run in a cell:

   ```
   !pip install -q scikit-image
   !python /kaggle/input/<your-dataset>/sigdet_pipeline.py
   ```
   (`scikit-image`, `opencv`, `transformers`, `torchvision` are normally
   pre-installed on Kaggle; the pip line is a harmless safety net.)
6. Use **Save Version -> Save & Run All (Commit)** so it runs in the background
   (up to 12 h). Expected time on a T4: about 5-7 h.

If the session stops before finishing: create a new notebook version, add the
previous version's output as an extra input, and run again. Finished runs are
detected (`runs.jsonl`) and skipped.

## C. What to send back

Download `/kaggle/working/results_for_paper.zip` (a few MB; no checkpoints) and
send it. Also keep the notebook version: its `/kaggle/working/ckpt/` folder is
needed for the optional physical test (section D).

## D. Optional but strongly recommended: physical, source-matched test

This answers the reviewer's "no print-scan / camera test" point and, more
importantly, tests whether the models flag *any* signature that did not come
from the BHSig260 scanner as AI.

1. **New genuine signatures**: 15-25 volunteers, each signs their own name in
   Bengali 4-5 times on plain white A4 with an ordinary pen. Get written consent
   (signatures are personal data; we will not publish the images).
2. **Printed AI signatures**: print about 30 Gemini, 30 Qwen and 30 GPT images
   from the dataset on the same paper/printer, at a realistic signature size
   (about 4-6 cm wide). Note the exact source file of each print.
3. Capture every sheet two ways with the **same devices for both classes**:
   a flatbed scanner (300 dpi, colour) and a phone camera (daylight, no flash).
4. Crop each signature to its own image file (a loose crop with some white
   margin is fine).
5. Put all crops in a folder named `physical` with `physical_metadata.csv`:

   ```
   file,label,generator,capture,subject,source_rel
   v01_s1_scan.jpg,0,Human,scan,v01,
   v01_s1_phone.jpg,0,Human,phone,v01,
   gem_012_05_scan.jpg,1,Gemini,scan,print,AI/gemini/12/image_05.jpeg
   ```

6. Re-run the notebook with the `physical` folder added as input and the
   previous output (with `ckpt/`) attached. Only the physical stage does new work.
