# Interpolator: AlphaEarth teacher -> coordinate-only student

Run on Marvin from `<workspace>/emb` (data in `../data`, AlphaEarth COG index `aef_index.parquet`).

## w160 (main submission)

1. `punkte.py` (32 CPU jobs): 160 m AlphaEarth vector (COG overview, factor 16, year 2021) at every 5 km training point.
2. `lehrer.py`: teacher MLP (64-d AEF vector -> class) on 5.4 M training points. Held-out 86.6 %, official test 86.2 %.
3. `labels.py` (48 CPU jobs): teacher class for every cell of a lon/lat raster (360°/262,144 ≈ 153 m) over all land,
   `zusammen.py` merges the tiles into `w160/labels.npy` (10.8 billion labelled cells).
4. `gitter.py --art hash`: multiresolution hash grid (15 levels, 16 to 262,144 cells per 360°) + small MLP, input (lon, lat) in degrees,
   trained on teacher labels (87.5 %) and true 5 km labels (12.5 %).
5. `export.py`: ONNX export (tables stored as float16, verified against PyTorch fp32 and with onnxruntime).

The ONNX model only takes coordinates. AlphaEarth is used only to make training labels (rule 2).

## w640 (earlier attempt)

Same idea with the 640 m overview and a sine-MLP correction on top of the coordinate network (reached ~75 %).
