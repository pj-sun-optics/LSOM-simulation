# LSOM Simulation Reproduction

使用单入口脚本复现论文正文主结果风格图：
- Fig.2a（分辨率边界）
- Fig.3（LSOM 对比图）
- Fig.4（PSF/分辨率/系数指标）

## Description
一个轻量的 LSOM（Limited-Size Object Microscopy）复现项目：基于等效前向模型与离线重放流程，一键生成 Fig.2a、Fig.3、Fig.4 风格结果与关键定量指标。

## 快速运行
```powershell
python .\run_lsom_repro.py --pipeline all --data-mode synthetic --outdir .\results\smoke_synthetic_v4
```

## 最终复现结果（当前基线）
结果目录：
`lsom_repro/results/smoke_synthetic_v4`

命令：
```powershell
python .\lsom_repro\run_lsom_repro.py --data-mode synthetic --pipeline all --outdir .\lsom_repro\results\smoke_synthetic_v4
```

关键指标（来自 `metrics_summary.json`）：

| 指标 | 数值 | 目标/说明 |
|---|---:|---|
| `na_eff.mean` | `2.4843` | 目标区间 `2.4 ~ 3.6` |
| `fwhm_2d_lambda` | `0.1587` | 约 `~ λ/6` |
| `fwhm_1d_lambda` | `0.1253` | 约 `~ λ/8` |
| `siemens_spacing_lambda` | `0.1374` | 接近 `~ λ/7` |
| `rho_mean` | `0.5662` | 全对象平均 |
| `rho_reaches_0p82` | `True` | 至少一个对象达到 `ρ >= 0.82` |

验收布尔结果：
- `na_eff_in_range_2p4_3p6 = True`
- `siemens_spacing_close_to_lambda_over_7 = True`
- `fwhm_1d_close_to_lambda_over_8 = True`
- `rho_reaches_0p82 = True`
- `gamma_decay_monotonic = True`

## 复现图

### Fig.2a 风格：分辨率边界
![Fig2a](results/smoke_synthetic_v4/fig2a_resolution_bound.png)

### Fig.3 风格：LSOM 对比
![Fig3](results/smoke_synthetic_v4/fig3_lsom_demo.png)

### Fig.4 风格：分辨率与系数指标
![Fig4](results/smoke_synthetic_v4/fig4_resolution_coeff.png)


## Citation / Reference

This repository is an independent reproduction/simulation project based on:

- T. Chang, G. Adamo, N. I. Zheludev, *Super-resolution imaging of limited-size objects*, Nature Photonics (2026), https://doi.org/10.1038/s41566-025-01839-2
- Supplementary Information, https://doi.org/10.1038/s41566-025-01839-2

### Reproduction Disclaimer
This code is a third-party reimplementation for research/education.
It is not the official code from the paper authors and may differ from the original experimental pipeline.
## 输出文件
- `fig2a_resolution_bound.png`
- `fig3_lsom_demo.png`
- `fig4_resolution_coeff.png`
- `metrics_summary.json`
- `run_manifest.json`

