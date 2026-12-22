# PO-ReMi multi-dataset mixing benchmark

Packs: **31**
- PO-ReMi less CS-chase than DoReMi: **66.7%**
- PO-ReMi more CD-weight than DoReMi: **95.2%**
- Joint Gotcha pattern (DoReMi→CS, PO-ReMi→CD): **90.9%**

Mean final CS weight: DoReMi 0.653 vs PO-ReMi 0.410
Mean final CD weight: DoReMi 0.245 vs PO-ReMi 0.688

| dataset | scenario | DoReMi w_cs | DoReMi w_cd | PO-ReMi w_cs | PO-ReMi w_cd | gotcha |
|---|---|---:|---:|---:|---:|---:|
| synth_lin_cs_only | cs_only | 0.754 | — | 0.875 | — | — |
| synth_lin_cd_only | cd_only | — | 0.320 | — | 0.811 | — |
| synth_lin_joint | joint | 0.725 | 0.131 | 0.279 | 0.626 | 1.000 |
| synth_nlin_cs_only | cs_only | 0.639 | — | 0.546 | — | — |
| synth_nlin_cd_only | cd_only | — | 0.354 | — | 0.588 | — |
| synth_nlin_joint | joint | 0.615 | 0.187 | 0.081 | 0.838 | 1.000 |
| gotcha_llm_proxy_joint | joint | 0.578 | 0.220 | 0.150 | 0.714 | 1.000 |
| tabular_kin_cs_only | cs_only | 0.753 | — | 0.855 | — | — |
| tabular_kin_cd_only | cd_only | — | 0.411 | — | 0.868 | — |
| tabular_kin_joint | joint | 0.740 | 0.128 | 0.270 | 0.643 | 1.000 |
| tabular_house16H_cs_only | cs_only | 0.735 | — | 0.338 | — | — |
| tabular_house16H_cd_only | cd_only | — | 0.334 | — | 0.390 | — |
| tabular_house16H_joint | joint | 0.747 | 0.135 | 0.163 | 0.774 | 1.000 |
| tabular_pol_cs_only | cs_only | 0.680 | — | 0.342 | — | — |
| tabular_pol_cd_only | cd_only | — | 0.346 | — | 0.869 | — |
| tabular_pol_joint | joint | 0.692 | 0.159 | 0.074 | 0.859 | 1.000 |
| tabular_bank32nh_cs_only | cs_only | 0.716 | — | 0.210 | — | — |
| tabular_bank32nh_cd_only | cd_only | — | 0.274 | — | 0.442 | — |
| tabular_bank32nh_joint | joint | 0.730 | 0.133 | 0.875 | 0.064 | 0.000 |
| tabular_cpu_cs_only | cs_only | 0.727 | — | 0.838 | — | — |
| tabular_cpu_cd_only | cd_only | — | 0.386 | — | 0.391 | — |
| tabular_cpu_joint | joint | 0.480 | 0.266 | 0.109 | 0.799 | 1.000 |
| tabular_adult_cs_only | cs_only | 0.718 | — | 0.879 | — | — |
| tabular_adult_cd_only | cd_only | — | 0.297 | — | 0.784 | — |
| tabular_adult_joint | joint | 0.755 | 0.125 | 0.160 | 0.748 | 1.000 |
| chronoberg_cs_only | cs_only | 0.108 | — | 0.333 | — | — |
| chronoberg_cd_only | cd_only | — | 0.201 | — | 0.873 | — |
| chronoberg_joint | joint | 0.387 | 0.294 | 0.062 | 0.875 | 1.000 |
| fmow_cs_only | cs_only | 0.726 | — | 0.862 | — | — |
| fmow_cd_only | cd_only | — | 0.304 | — | 0.879 | — |
| fmow_joint | joint | 0.713 | 0.144 | 0.305 | 0.607 | 1.000 |
