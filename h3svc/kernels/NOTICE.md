# Star7 SM75 Sol attention kernel (vendored binary)

`star7_sla_sm75_v7_sol_nativepreprocess.dll` is the Windows x64 build of the
Star7 SM75 Sol Q64/K64 attention core, taken unmodified from the
`minimax-h3-chunk-star7` ComfyUI node pack (the `default` variant entry in its
`bin/sm75_manifest.json`). It is loaded here through `ctypes` directly; the
service never imports the node pack or any ComfyUI module.

- sha256: `cb9876952b6e5f969bbee12a1f2a725e38960129e6b08abe036adccf38759574`
- ABI version: 7, CUDA toolkit 13.0.88, arch sm_75, static cudart
- Variant semantics: `sol_sm75_all_int8` (the pack's `_local` variant is a
  different binary and is not used)
- Kernel: per-16-row Q / per-64-row K signed INT8 Tensor Core IMMA with INT32
  accumulation; U8 probability x INT8 V for the PV product; FP32 online
  softmax; Q64/K64 threshold routing at tau=1.0 with full attention for the
  audio-sink key blocks
- Upstream provenance: Star7 SLA/Sol kernels over Apache-2.0 SageAttention
  SM75 and Comfy Kitchen primitives; NVIDIA Sol-Attn interface vendored from
  `NVlabs/Sana` (Apache-2.0). See the node pack's `vendor/SOURCE.md`,
  `vendor/LICENSE.NVIDIA-Sana-Apache-2.0`, and `bin/sm75_manifest.json`.

The node pack itself is MIT licensed; its license text is reproduced here:

```
MIT License

Copyright (c) 2026 Star7

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
