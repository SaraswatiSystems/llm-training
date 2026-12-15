# Third-party notices

The licenses in [NOTICE](NOTICE) cover only the work of Saraswati Systems LLP. The components below belong to others and stay under their own licenses.

## NVIDIA CUTLASS (BSD-3-Clause)

- **Where it is used:** `cuda/cutlass_gemm.cu` and `cuda/cutlass_ln_gemm.cu` include CUTLASS headers, and `cutlass_ln_gemm.cu` uses components from CUTLASS example 37 (`37_gemm_layernorm_gemm_fusion`). If you build them, the resulting shared libraries (`cutlass_gemm.so`, `cutlass_ln_gemm.so`) contain compiled CUTLASS template code. They are optional and the default trainer does not load them.
- **How it is obtained:** CUTLASS v3.7.0 is not distributed with this source. The build expects its files under `cuda/third_party/cutlass`.
- **License text:**

```
Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Runtime dependencies (not distributed here)

| Component | Used for | License |
|---|---|---|
| NumPy | weight init, generation, reference models | BSD-3-Clause |
| NVIDIA CUDA Toolkit, cuBLAS | compiling and running the kernels | NVIDIA Software License Agreement (CUDA EULA) |
| OpenBLAS (optional) | CPU BLAS backend, `blas_ops.py` | BSD-3-Clause |
| PyTorch (optional) | the comparison benchmark only | BSD-3-Clause |
