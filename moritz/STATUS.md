# Team 1 – status at submission close (8 Dec 2026, 08:35)

## Best submissions

| Award | Submission | Score | Rank (08:35) | File / code |
|---|---|---|---|---|
| Most Efficient Overfitter | klein-2 | E = 0, 1.7833 MB, S = 1.7833 | 4 | `submissions/klein-2.zip`, commit 5d7309a (`qat_rueck_torch.py`, `export_mix.py --halb_bias`) |
| Overparameterized Interpolator | genau-5 | 83.08 % held-out | 3 (T4 86.44 %, T2 85.71 %) | `interpolator/w160` (AlphaEarth 80 m teacher, regional hash-grid experts, int8, 3.22 GB) |

Earlier: klein-1 1.814 MB, calm-ibis 2.606 MB, bright-wren 3.096 MB, slow-river 4.511 MB (all E = 0);
still-heron 73.88 % (coordinate-only MLP ensemble), quiet-otter 73.43 % (single 1.2 MB sine MLP).

## Known issues

- **Team node down:** `mlgpu002` (reservation `hackathon_team1`) went to DRAIN at 21:22 on 7 Dec
  ("Kill task failed", job 29546739) and was not resumed overnight. All later runs used the general
  `mlgpu_medium` / `mlgpu_short` partitions; short time limits (`--time 02:30:00`) got scheduled fastest.
- **Space / file size:**
  - Interpolator submissions are several GB (genau-5: 3.22 GB, external weights). An ensemble of
    genau-3/-4/-5 would have been ~10 GB, too large to export, check and upload before 09:00.
  - The hub machine had only ~8 GB of free disk, so large ONNX files had to stay on MARVIN.
  - The overfitter score uses the size of the stored (uncompressed) ZIP. Deflate would save ~7.5 %
    but the starter notebook requires `ZIP_STORED`, so it was not used.
- **Precision:** float16 for the first sine layer (w0 = 300) breaks memorisation (192k errors);
  onnxruntime dynamic int8 also quantises activations (2.2M errors). Weight-only quantisation with
  layer-by-layer repair works.
- **AlphaEarth access:** point lookups in the 10 m Zarr mosaic run at ~13 points/s per job;
  the 160 m / 80 m COG overviews (Source Cooperative, Google bucket as fallback) are fast enough for
  global teacher labels.
- **Open rule question:** hash grids are not allowed for the overfitter; whether they are fine for
  the interpolator (genau-5) should be confirmed with the organisers.
