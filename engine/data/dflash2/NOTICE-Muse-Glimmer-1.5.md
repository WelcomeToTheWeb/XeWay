# The DFlash2 drafter of Muse Glimmer 1.5 (Apache-2.0)

`muse-glimmer-1.5-dflash.q4_0.pack` and `muse-glimmer-1.5-dflash.q4_0-selq4.pack` are packed copies of the DFlash
draft model in [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF),
revision `3fd47b689ebdc2e160b537717cae869a85e1811a`, file
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (SHA-256
`06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`). The repository and the pinned mmproj's
`general.license = apache-2.0` metadata identify the Apache License, Version 2.0; its text is in `LICENSE` beside
this file. The drafter was trained for [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
also Apache-2.0.

**What XeStrata changed:** the container and, necessarily, some weight encodings. `tools/dflash2_pack.py --from-gguf`
dequantizes the published Q4_K matrices and BF16 projections to float32 and requantizes them as Q4_0 with ggml's
reference rounding. F32 norms and convolution bases and the base pack's BF16 selector codebooks are byte-copied.
The `.q4_0-selq4.pack` additionally requantizes those codebooks as Q4_0. This is a lossy conversion, not a
byte-identical copy of the published weights; draft quality and runtime compatibility are unverified until measured.
Nothing is hosted by XeStrata: setup downloads and packs the drafter on the person's own computer.

This file and `LICENSE` are copied next to the drafter file when setup fetches it, and are part of XeStrata's own
tree. XeStrata's code stays LGPL-3.0-or-later; this drafter's weights are Apache-2.0.
