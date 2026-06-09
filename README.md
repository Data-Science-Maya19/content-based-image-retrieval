# Project-2: Content-Based Image Retrieval (CBIR)
***CS5330- Pattern Recognition & Computer Vision***

***Author: Mayura Zadane***
 
---

## Project Overview:
Content based image Retrieval (CBIR) implementation in C++ with Python visualization front-end.. Given a query image, the system retrieves most visually similar images from data of images in \olympus folder by extracting and comparing feature vectors.

---

## Dependencies & Setup
 
### C++ Requirements
| Dependency | Version | Purpose |
|------------|---------|---------|
| CMake | ≥ 3.10 | Build system |
| GCC/G++ (MinGW) | ≥ 11 | C++17 compiler |
| OpenCV | 4.x | Image I/O, Sobel, color conversion |
 
Install OpenCV on Windows via MSYS2:
```cmd
pacman -S mingw-w64-ucrt-x86_64-opencv
```
 
### Python Requirements
```cmd
pip install matplotlib numpy opencv-python
```
 
---

## Build Instructions
 
```cmd
<<folder_path>>\CS5330\Content-based-Image-Retrieval
 
mkdir build
cd build
cmake .. -G "MinGW Makefiles"
cmake --build . --config Debug
cd ..
```
 
This produces three executables in `build/`:
- `cbir.exe` — main retrieval program
- `compute_features.exe` — pre-computes feature CSVs
- `cbir_query.exe` — fast query using pre-computed CSVs
---

## Execution Commands
 
Run all commands from the project root:
```cmd
cd C:\Users\mayur\Assignments\CS5330\Content-based-Image-Retrieval
```
 
### Pre-compute Features (one-time)
```cmd
mkdir src\output
.\build\compute_features.exe data\olympus baseline      src\output\features_baseline.csv
.\build\compute_features.exe data\olympus rg_hist       src\output\features_rg.csv
.\build\compute_features.exe data\olympus rgb_hist      src\output\features_rgb.csv
.\build\compute_features.exe data\olympus spatial_hist  src\output\features_spatial.csv
.\build\compute_features.exe data\olympus texture_color src\output\features_texture.csv
```

---

## Execution Commands
 
Run all commands from the project root:
```cmd
cd C:\Users\mayur\Assignments\CS5330\Content-based-Image-Retrieval
```
 
### Pre-compute Features (one-time)
```cmd
mkdir src\output
.\build\compute_features.exe data\olympus baseline      src\output\features_baseline.csv
.\build\compute_features.exe data\olympus rg_hist       src\output\features_rg.csv
.\build\compute_features.exe data\olympus rgb_hist      src\output\features_rgb.csv
.\build\compute_features.exe data\olympus spatial_hist  src\output\features_spatial.csv
.\build\compute_features.exe data\olympus texture_color src\output\features_texture.csv
```
 
### Direct Query with cbir.exe
```cmd
REM Task 1 — Baseline
.\build\cbir.exe data\query_images\pic.0013.jpg data\olympus baseline ssd 3
 
REM Task 2 — RG Histogram
.\build\cbir.exe data\query_images\pic.0033.jpg data\olympus rg_hist hist_intersect 3
 
REM Task 2 — RGB Histogram
.\build\cbir.exe data\query_images\pic.0136.jpg data\olympus rgb_hist hist_intersect 3
 
REM Task 3 — Spatial Histogram
.\build\cbir.exe data\query_images\pic.0210.jpg data\olympus spatial_hist combined 3
 
REM Task 4 — Texture + Color
.\build\cbir.exe data\query_images\pic.0282.jpg data\olympus texture_color combined 3
 
REM Task 5 — DNN Embeddings
.\build\cbir.exe data\query_images\pic.0309.jpg data\olympus dnn cosine 3 ResNet18_olym.csv
 
REM Task 6 — DNN vs Classic
.\build\cbir.exe data\query_images\pic.0349.jpg data\olympus compare texture_color 5 ResNet18_olym.csv
 
REM Task 7 — Custom Feature
.\build\cbir.exe data\query_images\pic.0371.jpg data\olympus custom hist_intersect 5
 
REM Extension 1 — HOG-Lite
.\build\cbir.exe data\query_images\pic.0381.jpg data\olympus hog_lite hist_intersect 5
 
REM Extension 1 — Color Moments
.\build\cbir.exe data\query_images\pic.0381.jpg data\olympus color_moments ssd 5
 
REM Extension 1 — LBP
.\build\cbir.exe data\query_images\pic.0381.jpg data\olympus lbp hist_intersect 5
 
REM Extension 1 — Combined Advanced
.\build\cbir.exe data\query_images\pic.0381.jpg data\olympus combined_adv ssd 5
 
REM Extension 1 — Full Benchmark (all methods)
.\build\cbir.exe data\query_images\pic.0456.jpg data\olympus benchmark - 5
```
 
### Fast Query with cbir_query.exe (uses pre-computed CSV)
```cmd
.\build\cbir_query.exe data\query_images\pic.0136.jpg src\output\features_rgb.csv rgb_hist hist_intersect 3
.\build\cbir_query.exe data\query_images\pic.0282.jpg src\output\features_texture.csv texture_color combined 5
```
 
### Display Results Visually (Python)
```cmd
set PYTHON=C:\Users\mayur\AppData\Local\Programs\Python\Python314\python.exe
 
%PYTHON% scripts\display_results.py --target data\query_images\pic.0013.jpg --dir data\olympus --feature baseline --metric ssd --n 3
%PYTHON% scripts\display_results.py --target data\query_images\pic.0033.jpg --dir data\olympus --feature rg_hist --metric hist_intersect --n 3
%PYTHON% scripts\display_results.py --target data\query_images\pic.0309.jpg --dir data\olympus --feature dnn --metric cosine --n 3 --dnn_csv ResNet18_olym.csv
%PYTHON% scripts\display_results.py --target data\query_images\pic.0349.jpg --dir data\olympus --feature compare --metric texture_color --n 5 --dnn_csv ResNet18_olym.csv --mode compare
```
 
---