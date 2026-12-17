# Plateau | Food Recognition & Visual Nutrition Analyzer
Computer University • Digital Image Processing project

## Start here
The PowerPoint is ready to present as an honest progress/demo presentation. Recorded ResNet50 results are from the supplied notebook, not a new experiment. The application source, reconstructed CSV and class mapping are included; the actual checkpoint and 15,000 photos are not included. Obtain these from the original authorized Drive folder: https://drive.google.com/drive/folders/1qF2-xa164K0BOJVwXhAGf1_OrMyV7UYa?usp=sharing

### Local (Python 3.11 recommended)
1. Extract the ZIP. Open a terminal in `Plateau`.
2. `python -m venv .venv` then activate (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux/macOS).
3. `python -m pip install -r requirements.txt`.
4. Copy the trusted `resnet50_15foods_best.pth` into `models/`. Alternatively set environment variable `PLATEAU_DATA_ROOT` to the original project directory. Verify the class order and metadata match. Do not download unknown model files.
5. `python -m streamlit run app.py` and open the local URL printed by Streamlit. Without the checkpoint, nutrition lookup, DIP and recorded performance remain usable, but recognition is disabled.
6. Optional: register for a USDA key at https://fdc.nal.usda.gov/api-guide/ and set `USDA_API_KEY` in your environment or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and insert the key. Never commit it. The API mapping starts empty; review a USDA search result for each class before using it. Local CSV is an approximate fallback, not verified nutrient measurements.

### Colab
Upload the ZIP to Drive, mount normally (never delete the mount directory), extract into `/content`, install requirements and set `PLATEAU_DATA_ROOT=/content/drive/MyDrive/Food_Nutrition_Project`. Run `python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501` from the extracted folder. For remote viewing use an institution-approved tunnel or host; a public tunnel exposes uploads and must be stopped after the demo. Local demo is preferable.

### Research notebooks
- 01: historical data preparation, preserved for evidence; review paths before running.
- 02: historical training results, archived; unsafe mount deletion removed. Do not rerun as an exact reproduction: original split order was not saved.
- 03: new comparison workflow. Use the original official split if available (provide `official_split.csv` with `path,split` where paths are relative to subset_15_foods and split is train/test); otherwise explicitly report a new custom split. Audit duplicates, save manifest, select using validation macro-F1, evaluate frozen models once. Results are not included because dataset and compute were unavailable. Do not claim new comparison results before execution. Historical metrics must not be mixed with new comparison results. Group/near duplicate audit requires human review; see notebook.

### Demo and viva
Open Home, then Food Analysis. Upload a known test food, explain top-five confidence and its limits, confirm the food and change grams. Show USDA source if configured, then CSV fallback and the four DIP visualizations. Upload an invalid file or unsupported food and explain the limitation. Open Model Performance and distinguish recorded scores from pending comparison. Close with limitations. See `presentation_notes.md`.

### Sources
Food-101: Bossard, Guillaumin & Van Gool (2014), Food-101 – Mining Discriminative Components with Random Forests, ECCV. https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ ; Kaggle mirror https://www.kaggle.com/datasets/kmader/food41 (verify license and redistribution before sharing). ResNet: He et al. (2016), Deep Residual Learning for Image Recognition, CVPR. https://arxiv.org/abs/1512.03385 . HOG: Dalal & Triggs (2005), Histograms of Oriented Gradients for Human Detection. USDA FoodData Central API: https://fdc.nal.usda.gov/api-guide/ . Project guide and supplied notebooks are the source of historical results. Original dataset official train/test partition was not preserved in historical experiment; custom split results are not official benchmark results. No medical claims.
