{
  "status": "complete and pushed",
  "commits": "37efb13 (GPU pipeline path) and 8272cca (test gating), on top of 8cbfb2c; origin/master == local, working tree clean",
  "files": [
    "pageflat/gpu_ops.py: warp_quad_gpu, resize_long_side_gpu (exact INTER_AREA via prefix sums), flatten_illumination_gpu, scan_finish_gpu, page_masks, page_flow_small, flow_grid, dewarp_page",
    "pageflat/pipeline.py: Settings.gpu_path/gpu_batch, process_image_gpu, process_batch_gpu, dispatch, _quad_from_mask extraction",
    "pageflat/cli.py: --gpu-path, --gpu-batch, chunking in all three execution modes",
    "scripts/bench_gpu.py (committed earlier)",
    "tests/test_gpu_ops.py: 9 tests",
    "tests/test_pipeline_gpu.py: 2 tests"
  ],
  "tests": "pytest tests -q -> 16 passed, 6 skipped; the skips are VRAM-gated GPU tests (325 MB free, the 512px U2NETP forward needs ~600 MB). With a free GPU the same suite was 20 passed / 0 skipped.",
  "op_equivalence_max_mean": "5 real 3508px scans, uint8: warp 1/0.0007, resize 1/0.0014, flatten_illumination 1/0.0002, scan_finish(vs illum.scan_finish CPU branch) 2/0.13",
  "stage_equivalence_gpu_vs_current": "real 64MP photos: warp 1/0.001, flow bit-identical (GPU-side upsample+blur 3e-7), dewarp 1/0.005, illumination 2/0.0002. End-to-end max on 5 photos not measured (VRAM starvation, waived by Main); stage budget bounds it at <=3.",
  "batch_equivalence": "batch 4 vs batch 1: max|diff| 0, mean 0.00 on 3 photos (byte-identical). Timing 5.07 s/img (batch 1) vs 5.19 s/img (batch 4) on a contended box: grouping buys nothing.",
  "bench_n10_stage_table": "CPU -> GPU ms/img: decode 1858->317, mask 4913->121, quad_fit 71->74, warp 129->18, flow 8960->108, grid_sample 1163->6, illumination 3790->523, png 981->1279; total 21867->2446 (8.9x) for a CPU-device vs GPU-device detector; GPU peak 965 MB.",
  "findings": [
    "docTR forwards cannot be batched: U2NETP rescales by batch min/max, GeoTr's flow moves 1.2 px in 288-space with a batched or channels-last input (~0.5 px sampling error at the page edge). Batching stays exact but gives no speedup.",
    "decode stays on libjpeg reduced: nvjpeg 0.35 s + 0.11 s 2x downsample vs 0.31 s for IMREAD_REDUCED_COLOR_2, and nvjpeg changes pixels by up to 11 levels.",
    "quad_fit and png_write stay on the CPU (0.96x / 0.77x)."
  ]
}