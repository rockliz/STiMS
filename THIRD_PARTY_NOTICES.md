# Third-Party Notices & Provenance

All C++20 host code, HLSL shaders, procedural benchmark scenes, FP64 analytical oracles, experiment scripts, figures, and manuscript text in this repository were authored from scratch for this study. **No third-party binaries, SDK headers, proprietary game assets, or external source files are vendored or redistributed in this repository.**

Building the testbed and regenerating artifacts from source relies on standard external developer tools and Python libraries installed separately by the user:

| External Tool / Library | Role | Upstream License | Vendored? |
| :--- | :--- | :--- | :--- |
| **Khronos Vulkan Headers / LunarG Vulkan SDK** | C header (`vulkan/vulkan.h`) & runtime ICD loader | Apache-2.0 / MIT | No (discovered via `VULKAN_SDK`) |
| **DirectX Shader Compiler (`dxc.exe`)** | Compiles HLSL compute shaders (`cs_6_6`) to SPIR-V | University of Illinois/NCSA Open Source License | No (discovered via `VULKAN_SDK` or `PATH`) |
| **Microsoft Visual C++ (MSVC)** | Compiles C++20 host executable (`build.ps1`) | Microsoft Visual Studio License | No |
| **NumPy** | FP64 numerical oracle & statistical metric scripts | BSD-3-Clause | No |
| **Pillow (`PIL`)** | Image crop compositing & PNG export | MIT-CMU | No |
| **PyMuPDF (`pymupdf`)** | *Optional* offline HTML/SVG-to-PDF builder (`paper/build_pdf.py`) | GNU AGPL-3.0 (or commercial Artifex license) | No (optional; users may alternatively compile `paper/stims_paper.tex` with TeX Live / MiKTeX + ACM `acmart`) |

### Note on Baseline Implementations
The competitor baselines evaluated in `src/shaders/` (Path Tracing, ReSTIR PT, Forward Light Tracing, SPPM, Unbiased SMS, SSP-SMS+ReSTIR, ReSTIR BDPT reconnection, and Zeng et al.'s analytical mean-curvature motion vectors) are clean-room re-implementations of the algorithms described in their respective peer-reviewed publications, written from scratch inside our unified Vulkan 1.4 testbed for controlled comparison. All original papers are cited in `paper/references.bib`.
