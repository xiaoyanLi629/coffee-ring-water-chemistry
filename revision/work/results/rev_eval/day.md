# Acquisition-batch analyses

## recipe split

### Reference predictors without images (fold-mean)

| predictor | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 (mM) | MAE CaCl2 (mM) | MAE MgSO4 (mM) | test droplets without a matching training group |
|---|---|---|---|---|---|---|---|
| imaging day (train) | 0.784 | -0.203 | 0.086 | 0.084 | 0.500 | 0.437 | 0 |
| detector mode (train) | 0.503 | -0.025 | -0.008 | 0.356 | 0.485 | 0.473 | 0 |
| all training droplets (train) | -0.003 | -0.015 | -0.015 | 0.484 | 0.482 | 0.478 | -- |
| imaging day (train+val) | 0.829 | -0.221 | 0.081 | 0.083 | 0.502 | 0.442 | 0 |
| detector mode (train+val) | 0.512 | -0.030 | -0.010 | 0.353 | 0.486 | 0.478 | 0 |
| all training droplets (train+val) | 0.000 | -0.014 | -0.011 | 0.480 | 0.482 | 0.482 | -- |
| Ours (single model) | 0.914 | 0.735 | 0.645 | 0.114 | 0.197 | 0.259 | -- |

### NaHCO3 by imaging day and recipe table

| model | date | table | detector | n | true (mM) | mean predicted | bias | MAE | MAE CaCl2 | MAE MgSO4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.274 | +0.024 | 0.061 | 0.204 | 0.264 |
| Ours (single model) | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.357 | +0.107 | 0.129 | 0.261 | 0.246 |
| Ours (single model) | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.306 | +0.056 | 0.060 | 0.262 | 0.349 |
| Ours (single model) | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.481 | -0.019 | 0.064 | 0.306 | 0.320 |
| Ours (single model) | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.451 | -0.049 | 0.085 | 0.180 | 0.254 |
| Ours (single model) | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.858 | +0.358 | 0.358 | 0.225 | 0.159 |
| Ours (single model) | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.971 | -0.029 | 0.053 | 0.223 | 0.211 |
| Ours (single model) | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.990 | -0.010 | 0.045 | 0.209 | 0.210 |
| Ours (single model) | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.835 | -0.165 | 0.185 | 0.245 | 0.267 |
| Ours (single model) | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.971 | -0.029 | 0.118 | 0.126 | 0.167 |
| Ours (single model) | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.973 | +0.223 | 0.223 | 0.153 | 0.172 |
| Ours (single model) | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.021 | +0.021 | 0.098 | 0.120 | 0.463 |
| Ours (single model) | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.917 | +0.167 | 0.182 | 0.206 | 0.255 |
| Ours (single model) | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.780 | +0.030 | 0.114 | 0.144 | 0.196 |
| Ours (single model) | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.721 | -0.029 | 0.077 | 0.231 | 0.290 |
| Ours, 7-run ensemble | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.264 | +0.014 | 0.049 | 0.207 | 0.250 |
| Ours, 7-run ensemble | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.350 | +0.100 | 0.119 | 0.301 | 0.225 |
| Ours, 7-run ensemble | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.303 | +0.053 | 0.054 | 0.208 | 0.346 |
| Ours, 7-run ensemble | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.475 | -0.025 | 0.060 | 0.319 | 0.318 |
| Ours, 7-run ensemble | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.434 | -0.066 | 0.088 | 0.184 | 0.230 |
| Ours, 7-run ensemble | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.756 | +0.256 | 0.256 | 0.286 | 0.131 |
| Ours, 7-run ensemble | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.971 | -0.029 | 0.047 | 0.230 | 0.191 |
| Ours, 7-run ensemble | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.997 | -0.003 | 0.034 | 0.188 | 0.227 |
| Ours, 7-run ensemble | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.848 | -0.152 | 0.166 | 0.225 | 0.249 |
| Ours, 7-run ensemble | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.964 | -0.036 | 0.114 | 0.122 | 0.152 |
| Ours, 7-run ensemble | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.959 | +0.209 | 0.209 | 0.135 | 0.137 |
| Ours, 7-run ensemble | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.013 | +0.013 | 0.080 | 0.107 | 0.420 |
| Ours, 7-run ensemble | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.901 | +0.151 | 0.155 | 0.202 | 0.231 |
| Ours, 7-run ensemble | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.760 | +0.010 | 0.093 | 0.136 | 0.164 |
| Ours, 7-run ensemble | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.689 | -0.061 | 0.061 | 0.219 | 0.215 |
| Swin-T, 7-run ensemble | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.263 | +0.013 | 0.053 | 0.195 | 0.237 |
| Swin-T, 7-run ensemble | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.327 | +0.077 | 0.086 | 0.265 | 0.160 |
| Swin-T, 7-run ensemble | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.298 | +0.048 | 0.057 | 0.460 | 0.420 |
| Swin-T, 7-run ensemble | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.459 | -0.041 | 0.058 | 0.290 | 0.313 |
| Swin-T, 7-run ensemble | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.441 | -0.059 | 0.078 | 0.170 | 0.183 |
| Swin-T, 7-run ensemble | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.796 | +0.296 | 0.296 | 0.296 | 0.096 |
| Swin-T, 7-run ensemble | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.980 | -0.020 | 0.075 | 0.279 | 0.187 |
| Swin-T, 7-run ensemble | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.992 | -0.008 | 0.079 | 0.186 | 0.443 |
| Swin-T, 7-run ensemble | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.849 | -0.151 | 0.183 | 0.228 | 0.251 |
| Swin-T, 7-run ensemble | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.987 | -0.013 | 0.088 | 0.116 | 0.143 |
| Swin-T, 7-run ensemble | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.892 | +0.142 | 0.142 | 0.184 | 0.111 |
| Swin-T, 7-run ensemble | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.035 | +0.035 | 0.080 | 0.102 | 0.500 |
| Swin-T, 7-run ensemble | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.953 | +0.203 | 0.209 | 0.194 | 0.302 |
| Swin-T, 7-run ensemble | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.734 | -0.016 | 0.074 | 0.155 | 0.155 |
| Swin-T, 7-run ensemble | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.707 | -0.043 | 0.043 | 0.271 | 0.163 |
| ConvNeXt-T, 7-run ensemble | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.277 | +0.027 | 0.054 | 0.197 | 0.217 |
| ConvNeXt-T, 7-run ensemble | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.340 | +0.090 | 0.094 | 0.296 | 0.182 |
| ConvNeXt-T, 7-run ensemble | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.309 | +0.059 | 0.068 | 0.435 | 0.419 |
| ConvNeXt-T, 7-run ensemble | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.479 | -0.021 | 0.050 | 0.303 | 0.286 |
| ConvNeXt-T, 7-run ensemble | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.452 | -0.048 | 0.069 | 0.186 | 0.173 |
| ConvNeXt-T, 7-run ensemble | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.802 | +0.302 | 0.303 | 0.296 | 0.107 |
| ConvNeXt-T, 7-run ensemble | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.968 | -0.032 | 0.072 | 0.269 | 0.191 |
| ConvNeXt-T, 7-run ensemble | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.989 | -0.011 | 0.049 | 0.215 | 0.440 |
| ConvNeXt-T, 7-run ensemble | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.809 | -0.191 | 0.203 | 0.224 | 0.268 |
| ConvNeXt-T, 7-run ensemble | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.996 | -0.004 | 0.084 | 0.114 | 0.156 |
| ConvNeXt-T, 7-run ensemble | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.877 | +0.127 | 0.127 | 0.181 | 0.106 |
| ConvNeXt-T, 7-run ensemble | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.013 | +0.013 | 0.075 | 0.092 | 0.542 |
| ConvNeXt-T, 7-run ensemble | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.965 | +0.215 | 0.215 | 0.163 | 0.359 |
| ConvNeXt-T, 7-run ensemble | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.738 | -0.012 | 0.085 | 0.137 | 0.164 |
| ConvNeXt-T, 7-run ensemble | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.700 | -0.050 | 0.057 | 0.240 | 0.194 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.294 | +0.044 | 0.052 | 0.207 | 0.253 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.350 | +0.100 | 0.100 | 0.261 | 0.185 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.326 | +0.076 | 0.079 | 0.522 | 0.397 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.475 | -0.025 | 0.050 | 0.324 | 0.309 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.451 | -0.049 | 0.069 | 0.192 | 0.217 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.829 | +0.329 | 0.329 | 0.272 | 0.143 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.947 | -0.053 | 0.066 | 0.319 | 0.203 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.961 | -0.039 | 0.048 | 0.196 | 0.441 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.798 | -0.202 | 0.208 | 0.246 | 0.275 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.973 | -0.027 | 0.077 | 0.107 | 0.139 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.905 | +0.155 | 0.155 | 0.145 | 0.118 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.012 | +0.012 | 0.059 | 0.114 | 0.520 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.922 | +0.172 | 0.179 | 0.163 | 0.294 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.735 | -0.015 | 0.068 | 0.151 | 0.163 |
| DINOv2 ViT-S/14, 7-run ensemble | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.718 | -0.032 | 0.033 | 0.308 | 0.196 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.282 | +0.032 | 0.055 | 0.179 | 0.240 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.350 | +0.100 | 0.104 | 0.268 | 0.221 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.310 | +0.060 | 0.060 | 0.377 | 0.370 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.498 | -0.002 | 0.048 | 0.319 | 0.304 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.459 | -0.041 | 0.079 | 0.168 | 0.219 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.841 | +0.341 | 0.341 | 0.240 | 0.162 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.900 | -0.100 | 0.133 | 0.267 | 0.196 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.928 | -0.072 | 0.090 | 0.197 | 0.365 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.782 | -0.218 | 0.227 | 0.214 | 0.288 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.978 | -0.022 | 0.095 | 0.113 | 0.149 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.930 | +0.180 | 0.180 | 0.156 | 0.149 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.029 | +0.029 | 0.075 | 0.113 | 0.515 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.992 | +0.242 | 0.246 | 0.168 | 0.345 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.736 | -0.014 | 0.083 | 0.129 | 0.195 |
| EfficientNetV2-S, 7-run ensemble | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.695 | -0.055 | 0.064 | 0.253 | 0.279 |
| Swin-T | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.265 | +0.015 | 0.056 | 0.209 | 0.250 |
| Swin-T | 2021-08-15 | 1 | BEC | 29 | 0.25 | 0.326 | +0.076 | 0.087 | 0.238 | 0.153 |
| Swin-T | 2021-08-16 | 1 | BEC | 10 | 0.25 | 0.298 | +0.048 | 0.063 | 0.478 | 0.402 |
| Swin-T | 2021-08-16 | 2 | BEC | 55 | 0.50 | 0.457 | -0.043 | 0.064 | 0.292 | 0.318 |
| Swin-T | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.451 | -0.049 | 0.085 | 0.162 | 0.211 |
| Swin-T | 2021-08-19 | 2 | SEI | 20 | 0.50 | 0.882 | +0.382 | 0.382 | 0.256 | 0.115 |
| Swin-T | 2021-08-19 | 5 | SEI | 32 | 2.00 | 1.972 | -0.028 | 0.084 | 0.288 | 0.188 |
| Swin-T | 2021-08-20 | 5 | SEI | 23 | 2.00 | 2.000 | +0.000 | 0.076 | 0.202 | 0.399 |
| Swin-T | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.825 | -0.175 | 0.215 | 0.259 | 0.288 |
| Swin-T | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.978 | -0.022 | 0.093 | 0.130 | 0.146 |
| Swin-T | 2021-08-23 | 3 | SEI | 15 | 0.75 | 0.892 | +0.142 | 0.142 | 0.178 | 0.119 |
| Swin-T | 2021-08-23 | 4 | SEI | 60 | 1.00 | 1.052 | +0.052 | 0.102 | 0.124 | 0.545 |
| Swin-T | 2021-08-24 | 3 | SEI | 25 | 0.75 | 0.964 | +0.214 | 0.221 | 0.183 | 0.321 |
| Swin-T | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.738 | -0.012 | 0.090 | 0.153 | 0.178 |
| Swin-T | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.704 | -0.046 | 0.059 | 0.292 | 0.186 |

### AUC of predicted NaHCO3 on the days with two tables [95% CI]

| model | 2021-08-16 (0.25 vs 0.5 mM, n=10/55, recipes [2, 11]) | 2021-08-19 (0.5 vs 2.0 mM, n=20/32, recipes [4, 7]) | 2021-08-23 (0.75 vs 1.0 mM, n=15/60, recipes [3, 12]) |
|---|---|---|---|
| Ours (single model) | 0.974 [0.937, 0.996] | 1.000 [1.000, 1.000] | 0.638 [0.397, 0.865] |
| Ours, 7-run ensemble | 0.996 [0.985, 1.000] | 1.000 [1.000, 1.000] | 0.679 [0.407, 0.950] |
| Swin-T, 7-run ensemble | 0.978 [0.924, 1.000] | 1.000 [1.000, 1.000] | 0.871 [0.687, 1.000] |
| ConvNeXt-T, 7-run ensemble | 0.985 [0.956, 1.000] | 1.000 [1.000, 1.000] | 0.860 [0.723, 1.000] |
| DINOv2 ViT-S/14, 7-run ensemble | 0.964 [0.911, 1.000] | 1.000 [1.000, 1.000] | 0.867 [0.717, 0.987] |
| EfficientNetV2-S, 7-run ensemble | 0.995 [0.982, 1.000] | 1.000 [1.000, 1.000] | 0.767 [0.510, 0.990] |
| No global bypass | 0.965 [0.895, 0.998] | 1.000 [1.000, 1.000] | 0.775 [0.623, 0.910] |
| No global bypass, concept gradient cut | 0.968 [0.910, 1.000] | 0.999 [0.997, 1.000] | 0.697 [0.519, 0.886] |
| No crystal branch | 0.966 [0.903, 0.998] | 1.000 [1.000, 1.000] | 0.664 [0.356, 0.929] |
| No EDS-pretrained init | 0.934 [0.846, 0.993] | 1.000 [1.000, 1.000] | 0.575 [0.388, 0.773] |
| Step losses off, no init | 0.946 [0.881, 0.998] | 0.992 [0.971, 1.000] | 0.710 [0.473, 0.936] |
| Step losses off, init kept | 0.918 [0.798, 0.987] | 1.000 [1.000, 1.000] | 0.654 [0.388, 0.921] |
| No SEM branch | 0.937 [0.864, 0.992] | 1.000 [1.000, 1.000] | 0.830 [0.683, 0.959] |
| No map loss | 0.961 [0.903, 0.998] | 0.990 [0.969, 1.000] | 0.501 [0.337, 0.662] |
| No map loss, init kept | 0.987 [0.968, 1.000] | 1.000 [1.000, 1.000] | 0.595 [0.354, 0.890] |
| No ring statistics | 0.964 [0.901, 0.998] | 1.000 [1.000, 1.000] | 0.677 [0.461, 0.910] |
| No concept CNN | 0.958 [0.887, 0.998] | 1.000 [1.000, 1.000] | 0.606 [0.330, 0.987] |
| Mean pooling | 0.990 [0.966, 1.000] | 1.000 [1.000, 1.000] | 0.659 [0.395, 0.906] |
| No radial prior | 0.983 [0.965, 0.998] | 1.000 [1.000, 1.000] | 0.609 [0.381, 0.846] |
| Fixed disks | 0.984 [0.955, 0.998] | 1.000 [1.000, 1.000] | 0.591 [0.354, 0.836] |
| One growth round | 0.978 [0.942, 0.998] | 1.000 [1.000, 1.000] | 0.651 [0.396, 0.868] |
| Cellpose seeds | 0.972 [0.924, 0.998] | 1.000 [1.000, 1.000] | 0.566 [0.351, 0.806] |
| Window radius 6 | 0.987 [0.975, 0.999] | 1.000 [1.000, 1.000] | 0.596 [0.308, 0.893] |
| Window radius 15 | 0.952 [0.881, 0.998] | 1.000 [1.000, 1.000] | 0.672 [0.433, 0.897] |
| Window radius 20 | 0.988 [0.967, 0.999] | 1.000 [1.000, 1.000] | 0.625 [0.369, 0.900] |
| Hot-spot threshold z=3 | 0.993 [0.971, 1.000] | 1.000 [1.000, 1.000] | 0.634 [0.377, 0.874] |
| Hot-spot threshold z=5 | 0.975 [0.938, 1.000] | 1.000 [1.000, 1.000] | 0.594 [0.360, 0.846] |
| ConvNeXt-T, train+val | 0.984 [0.955, 1.000] | 1.000 [1.000, 1.000] | 0.844 [0.699, 0.996] |
| EfficientNetV2-S, train+val | 0.991 [0.981, 1.000] | 1.000 [1.000, 1.000] | 0.744 [0.507, 0.980] |
| ResNet-50 | 0.888 [0.748, 0.989] | 1.000 [1.000, 1.000] | 0.745 [0.549, 0.980] |
| ResNet-101 | 0.980 [0.945, 0.999] | 1.000 [1.000, 1.000] | 0.778 [0.577, 0.985] |
| DenseNet-121 | 0.930 [0.813, 0.998] | 1.000 [1.000, 1.000] | 0.793 [0.603, 0.981] |
| RegNetY-3.2GF | 0.934 [0.873, 0.980] | 1.000 [1.000, 1.000] | 0.871 [0.713, 0.994] |
| EfficientNet-B4 | 0.983 [0.969, 0.996] | 1.000 [1.000, 1.000] | 0.794 [0.572, 0.969] |
| EfficientNetV2-S | 0.980 [0.948, 1.000] | 1.000 [1.000, 1.000] | 0.779 [0.576, 0.971] |
| ConvNeXt-T | 0.969 [0.934, 0.993] | 1.000 [1.000, 1.000] | 0.848 [0.708, 0.989] |
| ConvNeXt-S | 0.977 [0.951, 0.998] | 1.000 [1.000, 1.000] | 0.776 [0.589, 0.975] |
| ViT-S/16 | 0.940 [0.879, 0.980] | 0.999 [0.997, 1.000] | 0.690 [0.505, 0.867] |
| DINOv2 ViT-S/14 | 0.943 [0.876, 0.991] | 1.000 [1.000, 1.000] | 0.852 [0.692, 0.981] |
| Swin-T | 0.953 [0.900, 0.988] | 1.000 [1.000, 1.000] | 0.861 [0.714, 0.989] |

### Detector mode

| model | mode | n | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 | MAE CaCl2 | MAE MgSO4 |
|---|---|---|---|---|---|---|---|---|
| Ours (single model) | BEC | 315 | 0.505 | 0.696 | 0.662 | 0.085 | 0.211 | 0.257 |
| Ours (single model) | SEI | 310 | 0.862 | 0.810 | 0.608 | 0.143 | 0.182 | 0.261 |
| Ours, 7-run ensemble | BEC | 315 | 0.668 | 0.687 | 0.701 | 0.075 | 0.214 | 0.237 |
| Ours, 7-run ensemble | SEI | 310 | 0.894 | 0.825 | 0.657 | 0.123 | 0.176 | 0.240 |
| Swin-T, 7-run ensemble | BEC | 315 | 0.816 | 0.681 | 0.721 | 0.066 | 0.215 | 0.219 |
| Swin-T, 7-run ensemble | SEI | 310 | 0.870 | 0.802 | 0.521 | 0.132 | 0.182 | 0.272 |
| ConvNeXt-T, 7-run ensemble | BEC | 315 | 0.791 | 0.670 | 0.740 | 0.068 | 0.217 | 0.212 |
| ConvNeXt-T, 7-run ensemble | SEI | 310 | 0.862 | 0.805 | 0.453 | 0.132 | 0.177 | 0.292 |
| DINOv2 ViT-S/14, 7-run ensemble | BEC | 315 | 0.802 | 0.658 | 0.703 | 0.063 | 0.229 | 0.232 |
| DINOv2 ViT-S/14, 7-run ensemble | SEI | 310 | 0.859 | 0.778 | 0.481 | 0.128 | 0.185 | 0.284 |
| EfficientNetV2-S, 7-run ensemble | BEC | 315 | 0.766 | 0.710 | 0.682 | 0.069 | 0.206 | 0.240 |
| EfficientNetV2-S, 7-run ensemble | SEI | 310 | 0.841 | 0.815 | 0.509 | 0.157 | 0.173 | 0.289 |
| No global bypass | BEC | 315 | 0.365 | 0.666 | 0.640 | 0.103 | 0.223 | 0.263 |
| No global bypass | SEI | 310 | 0.845 | 0.798 | 0.574 | 0.158 | 0.182 | 0.275 |
| No global bypass, concept gradient cut | BEC | 315 | 0.231 | 0.668 | 0.481 | 0.114 | 0.222 | 0.329 |
| No global bypass, concept gradient cut | SEI | 310 | 0.813 | 0.774 | 0.457 | 0.170 | 0.196 | 0.327 |
| No crystal branch | BEC | 315 | 0.537 | 0.697 | 0.669 | 0.088 | 0.210 | 0.256 |
| No crystal branch | SEI | 310 | 0.859 | 0.785 | 0.614 | 0.141 | 0.187 | 0.264 |
| No EDS-pretrained init | BEC | 315 | 0.581 | 0.669 | 0.579 | 0.086 | 0.221 | 0.286 |
| No EDS-pretrained init | SEI | 310 | 0.798 | 0.817 | 0.387 | 0.172 | 0.176 | 0.326 |
| Step losses off, no init | BEC | 315 | 0.691 | 0.678 | 0.610 | 0.071 | 0.217 | 0.265 |
| Step losses off, no init | SEI | 310 | 0.807 | 0.826 | 0.476 | 0.161 | 0.173 | 0.294 |
| Step losses off, init kept | BEC | 315 | 0.604 | 0.649 | 0.663 | 0.084 | 0.221 | 0.245 |
| Step losses off, init kept | SEI | 310 | 0.872 | 0.809 | 0.528 | 0.136 | 0.176 | 0.267 |
| No SEM branch | BEC | 315 | 0.530 | 0.666 | 0.674 | 0.089 | 0.218 | 0.245 |
| No SEM branch | SEI | 310 | 0.870 | 0.795 | 0.608 | 0.136 | 0.185 | 0.267 |
| No map loss | BEC | 315 | 0.518 | 0.639 | 0.578 | 0.093 | 0.233 | 0.292 |
| No map loss | SEI | 310 | 0.771 | 0.805 | 0.395 | 0.181 | 0.178 | 0.333 |
| No map loss, init kept | BEC | 315 | 0.640 | 0.669 | 0.683 | 0.079 | 0.222 | 0.251 |
| No map loss, init kept | SEI | 310 | 0.862 | 0.792 | 0.580 | 0.143 | 0.192 | 0.270 |
| No ring statistics | BEC | 315 | 0.592 | 0.682 | 0.634 | 0.079 | 0.213 | 0.277 |
| No ring statistics | SEI | 310 | 0.875 | 0.812 | 0.597 | 0.139 | 0.182 | 0.271 |
| No concept CNN | BEC | 315 | 0.711 | 0.697 | 0.668 | 0.070 | 0.207 | 0.250 |
| No concept CNN | SEI | 310 | 0.861 | 0.799 | 0.568 | 0.137 | 0.186 | 0.268 |
| Mean pooling | BEC | 315 | 0.547 | 0.677 | 0.671 | 0.083 | 0.220 | 0.257 |
| Mean pooling | SEI | 310 | 0.862 | 0.789 | 0.609 | 0.142 | 0.188 | 0.267 |
| No radial prior | BEC | 315 | 0.516 | 0.670 | 0.660 | 0.085 | 0.219 | 0.263 |
| No radial prior | SEI | 310 | 0.862 | 0.790 | 0.587 | 0.145 | 0.189 | 0.271 |
| Fixed disks | BEC | 315 | 0.521 | 0.673 | 0.670 | 0.087 | 0.221 | 0.259 |
| Fixed disks | SEI | 310 | 0.854 | 0.795 | 0.611 | 0.151 | 0.190 | 0.265 |
| One growth round | BEC | 315 | 0.546 | 0.680 | 0.672 | 0.084 | 0.217 | 0.257 |
| One growth round | SEI | 310 | 0.861 | 0.791 | 0.602 | 0.141 | 0.189 | 0.264 |
| Cellpose seeds | BEC | 315 | 0.548 | 0.682 | 0.662 | 0.085 | 0.217 | 0.262 |
| Cellpose seeds | SEI | 310 | 0.858 | 0.786 | 0.606 | 0.147 | 0.193 | 0.272 |
| Window radius 6 | BEC | 315 | 0.536 | 0.681 | 0.644 | 0.085 | 0.218 | 0.268 |
| Window radius 6 | SEI | 310 | 0.857 | 0.789 | 0.602 | 0.146 | 0.193 | 0.271 |
| Window radius 15 | BEC | 315 | 0.501 | 0.680 | 0.664 | 0.089 | 0.220 | 0.256 |
| Window radius 15 | SEI | 310 | 0.859 | 0.818 | 0.617 | 0.144 | 0.179 | 0.261 |
| Window radius 20 | BEC | 315 | 0.550 | 0.676 | 0.676 | 0.087 | 0.220 | 0.255 |
| Window radius 20 | SEI | 310 | 0.849 | 0.801 | 0.611 | 0.150 | 0.190 | 0.266 |
| Hot-spot threshold z=3 | BEC | 315 | 0.539 | 0.663 | 0.669 | 0.084 | 0.219 | 0.256 |
| Hot-spot threshold z=3 | SEI | 310 | 0.867 | 0.809 | 0.617 | 0.144 | 0.183 | 0.266 |
| Hot-spot threshold z=5 | BEC | 315 | 0.527 | 0.689 | 0.670 | 0.087 | 0.214 | 0.259 |
| Hot-spot threshold z=5 | SEI | 310 | 0.854 | 0.801 | 0.586 | 0.147 | 0.185 | 0.276 |
| ConvNeXt-T, train+val | BEC | 315 | 0.803 | 0.659 | 0.731 | 0.067 | 0.222 | 0.211 |
| ConvNeXt-T, train+val | SEI | 310 | 0.873 | 0.802 | 0.422 | 0.129 | 0.177 | 0.292 |
| EfficientNetV2-S, train+val | BEC | 315 | 0.770 | 0.689 | 0.686 | 0.073 | 0.215 | 0.238 |
| EfficientNetV2-S, train+val | SEI | 310 | 0.856 | 0.810 | 0.492 | 0.152 | 0.176 | 0.290 |
| ResNet-50 | BEC | 315 | 0.696 | 0.648 | 0.637 | 0.080 | 0.233 | 0.272 |
| ResNet-50 | SEI | 310 | 0.724 | 0.661 | 0.267 | 0.213 | 0.228 | 0.354 |
| ResNet-101 | BEC | 315 | 0.690 | 0.639 | 0.608 | 0.082 | 0.228 | 0.276 |
| ResNet-101 | SEI | 310 | 0.754 | 0.673 | 0.299 | 0.191 | 0.227 | 0.344 |
| DenseNet-121 | BEC | 315 | 0.706 | 0.693 | 0.667 | 0.080 | 0.211 | 0.252 |
| DenseNet-121 | SEI | 310 | 0.794 | 0.750 | 0.402 | 0.176 | 0.201 | 0.320 |
| RegNetY-3.2GF | BEC | 315 | 0.708 | 0.652 | 0.679 | 0.079 | 0.234 | 0.244 |
| RegNetY-3.2GF | SEI | 310 | 0.813 | 0.754 | 0.317 | 0.159 | 0.198 | 0.324 |
| EfficientNet-B4 | BEC | 315 | 0.687 | 0.609 | 0.594 | 0.087 | 0.245 | 0.287 |
| EfficientNet-B4 | SEI | 310 | 0.753 | 0.690 | 0.296 | 0.206 | 0.219 | 0.349 |
| EfficientNetV2-S | BEC | 315 | 0.687 | 0.700 | 0.650 | 0.078 | 0.210 | 0.254 |
| EfficientNetV2-S | SEI | 310 | 0.801 | 0.787 | 0.479 | 0.175 | 0.187 | 0.302 |
| ConvNeXt-T | BEC | 315 | 0.661 | 0.652 | 0.703 | 0.080 | 0.221 | 0.234 |
| ConvNeXt-T | SEI | 310 | 0.825 | 0.786 | 0.430 | 0.150 | 0.185 | 0.303 |
| ConvNeXt-S | BEC | 315 | 0.659 | 0.643 | 0.674 | 0.084 | 0.229 | 0.247 |
| ConvNeXt-S | SEI | 310 | 0.804 | 0.749 | 0.424 | 0.154 | 0.201 | 0.302 |
| ViT-S/16 | BEC | 315 | 0.670 | 0.617 | 0.636 | 0.080 | 0.251 | 0.257 |
| ViT-S/16 | SEI | 310 | 0.810 | 0.713 | 0.338 | 0.153 | 0.215 | 0.316 |
| DINOv2 ViT-S/14 | BEC | 315 | 0.693 | 0.647 | 0.664 | 0.077 | 0.233 | 0.253 |
| DINOv2 ViT-S/14 | SEI | 310 | 0.818 | 0.741 | 0.404 | 0.150 | 0.201 | 0.301 |
| Swin-T | BEC | 315 | 0.734 | 0.669 | 0.697 | 0.073 | 0.216 | 0.232 |
| Swin-T | SEI | 310 | 0.822 | 0.771 | 0.474 | 0.151 | 0.194 | 0.289 |

### Tables imaged in both detector modes (NaHCO3)

| model | table | droplets | n BEC | n SEI | true | predicted BEC | predicted SEI | SEI - BEC [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Ours (single model) | T2 | all droplets | 105 | 20 | 0.50 | 0.467 | 0.858 | +0.391 [+0.271, +0.521] |
| Ours (single model) | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.472 | 0.858 | +0.386 [+0.262, +0.518] |
| Ours (single model) | T3 | all droplets | 85 | 40 | 0.75 | 0.774 | 0.938 | +0.164 [+0.050, +0.254] |
| Ours (single model) | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.699 | 0.923 | +0.224 [+0.169, +0.280] |
| Ours, 7-run ensemble | T2 | all droplets | 105 | 20 | 0.50 | 0.456 | 0.756 | +0.301 [+0.209, +0.386] |
| Ours, 7-run ensemble | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.469 | 0.756 | +0.288 [+0.193, +0.373] |
| Ours, 7-run ensemble | T3 | all droplets | 85 | 40 | 0.75 | 0.753 | 0.923 | +0.170 [+0.078, +0.247] |
| Ours, 7-run ensemble | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.699 | 0.907 | +0.208 [+0.172, +0.245] |
| Swin-T, 7-run ensemble | T2 | all droplets | 105 | 20 | 0.50 | 0.450 | 0.796 | +0.345 [+0.215, +0.451] |
| Swin-T, 7-run ensemble | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.453 | 0.796 | +0.342 [+0.211, +0.449] |
| Swin-T, 7-run ensemble | T3 | all droplets | 85 | 40 | 0.75 | 0.732 | 0.930 | +0.199 [+0.128, +0.271] |
| Swin-T, 7-run ensemble | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.697 | 1.006 | +0.309 [+0.214, +0.375] |
| ConvNeXt-T, 7-run ensemble | T2 | all droplets | 105 | 20 | 0.50 | 0.466 | 0.802 | +0.336 [+0.177, +0.445] |
| ConvNeXt-T, 7-run ensemble | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.472 | 0.802 | +0.330 [+0.174, +0.445] |
| ConvNeXt-T, 7-run ensemble | T3 | all droplets | 85 | 40 | 0.75 | 0.735 | 0.932 | +0.197 [+0.118, +0.267] |
| ConvNeXt-T, 7-run ensemble | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.691 | 1.001 | +0.311 [+0.265, +0.377] |
| DINOv2 ViT-S/14, 7-run ensemble | T2 | all droplets | 105 | 20 | 0.50 | 0.464 | 0.829 | +0.366 [+0.241, +0.459] |
| DINOv2 ViT-S/14, 7-run ensemble | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.479 | 0.829 | +0.350 [+0.230, +0.444] |
| DINOv2 ViT-S/14, 7-run ensemble | T3 | all droplets | 85 | 40 | 0.75 | 0.733 | 0.916 | +0.183 [+0.118, +0.242] |
| DINOv2 ViT-S/14, 7-run ensemble | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.701 | 0.970 | +0.269 [+0.211, +0.309] |
| EfficientNetV2-S, 7-run ensemble | T2 | all droplets | 105 | 20 | 0.50 | 0.480 | 0.841 | +0.361 [+0.206, +0.482] |
| EfficientNetV2-S, 7-run ensemble | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.486 | 0.841 | +0.355 [+0.200, +0.484] |
| EfficientNetV2-S, 7-run ensemble | T3 | all droplets | 85 | 40 | 0.75 | 0.732 | 0.969 | +0.237 [+0.153, +0.312] |
| EfficientNetV2-S, 7-run ensemble | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.705 | 1.032 | +0.326 [+0.256, +0.380] |
| No global bypass | T2 | all droplets | 105 | 20 | 0.50 | 0.439 | 0.810 | +0.372 [+0.244, +0.512] |
| No global bypass | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.452 | 0.810 | +0.358 [+0.230, +0.501] |
| No global bypass | T3 | all droplets | 85 | 40 | 0.75 | 0.773 | 0.890 | +0.116 [-0.001, +0.209] |
| No global bypass | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.742 | 0.923 | +0.181 [+0.144, +0.217] |
| No global bypass, concept gradient cut | T2 | all droplets | 105 | 20 | 0.50 | 0.434 | 0.762 | +0.328 [+0.276, +0.383] |
| No global bypass, concept gradient cut | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.454 | 0.762 | +0.308 [+0.231, +0.390] |
| No global bypass, concept gradient cut | T3 | all droplets | 85 | 40 | 0.75 | 0.807 | 0.867 | +0.060 [-0.068, +0.160] |
| No global bypass, concept gradient cut | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.759 | 0.896 | +0.137 [+0.096, +0.177] |
| No crystal branch | T2 | all droplets | 105 | 20 | 0.50 | 0.469 | 0.890 | +0.421 [+0.328, +0.520] |
| No crystal branch | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.478 | 0.890 | +0.412 [+0.314, +0.516] |
| No crystal branch | T3 | all droplets | 85 | 40 | 0.75 | 0.773 | 0.932 | +0.158 [+0.052, +0.243] |
| No crystal branch | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.698 | 0.936 | +0.238 [+0.151, +0.325] |
| No EDS-pretrained init | T2 | all droplets | 105 | 20 | 0.50 | 0.458 | 0.885 | +0.427 [+0.284, +0.578] |
| No EDS-pretrained init | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.463 | 0.885 | +0.422 [+0.280, +0.569] |
| No EDS-pretrained init | T3 | all droplets | 85 | 40 | 0.75 | 0.740 | 0.985 | +0.246 [+0.130, +0.347] |
| No EDS-pretrained init | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.645 | 0.928 | +0.283 [+0.152, +0.403] |
| Step losses off, no init | T2 | all droplets | 105 | 20 | 0.50 | 0.473 | 0.902 | +0.430 [+0.255, +0.568] |
| Step losses off, no init | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.485 | 0.902 | +0.418 [+0.247, +0.549] |
| Step losses off, no init | T3 | all droplets | 85 | 40 | 0.75 | 0.763 | 1.008 | +0.244 [+0.152, +0.327] |
| Step losses off, no init | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.701 | 1.032 | +0.331 [+0.226, +0.407] |
| Step losses off, init kept | T2 | all droplets | 105 | 20 | 0.50 | 0.467 | 0.831 | +0.364 [+0.263, +0.445] |
| Step losses off, init kept | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.478 | 0.831 | +0.353 [+0.253, +0.448] |
| Step losses off, init kept | T3 | all droplets | 85 | 40 | 0.75 | 0.761 | 0.939 | +0.178 [+0.074, +0.265] |
| Step losses off, init kept | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.708 | 0.977 | +0.268 [+0.191, +0.343] |
| No SEM branch | T2 | all droplets | 105 | 20 | 0.50 | 0.444 | 0.868 | +0.424 [+0.292, +0.564] |
| No SEM branch | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.451 | 0.868 | +0.417 [+0.283, +0.561] |
| No SEM branch | T3 | all droplets | 85 | 40 | 0.75 | 0.763 | 0.919 | +0.156 [+0.040, +0.258] |
| No SEM branch | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.718 | 0.999 | +0.281 [+0.212, +0.406] |
| No map loss | T2 | all droplets | 105 | 20 | 0.50 | 0.452 | 0.885 | +0.433 [+0.285, +0.599] |
| No map loss | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.462 | 0.885 | +0.423 [+0.277, +0.587] |
| No map loss | T3 | all droplets | 85 | 40 | 0.75 | 0.740 | 1.018 | +0.278 [+0.165, +0.376] |
| No map loss | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.671 | 0.946 | +0.274 [+0.167, +0.382] |
| No map loss, init kept | T2 | all droplets | 105 | 20 | 0.50 | 0.463 | 0.848 | +0.385 [+0.263, +0.499] |
| No map loss, init kept | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.468 | 0.848 | +0.380 [+0.261, +0.501] |
| No map loss, init kept | T3 | all droplets | 85 | 40 | 0.75 | 0.748 | 0.950 | +0.202 [+0.102, +0.289] |
| No map loss, init kept | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.700 | 0.961 | +0.260 [+0.188, +0.346] |
| No ring statistics | T2 | all droplets | 105 | 20 | 0.50 | 0.458 | 0.853 | +0.395 [+0.314, +0.494] |
| No ring statistics | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.463 | 0.853 | +0.390 [+0.304, +0.491] |
| No ring statistics | T3 | all droplets | 85 | 40 | 0.75 | 0.771 | 0.929 | +0.158 [+0.061, +0.239] |
| No ring statistics | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.720 | 0.932 | +0.211 [+0.131, +0.309] |
| No concept CNN | T2 | all droplets | 105 | 20 | 0.50 | 0.470 | 0.818 | +0.348 [+0.232, +0.422] |
| No concept CNN | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.486 | 0.818 | +0.333 [+0.216, +0.406] |
| No concept CNN | T3 | all droplets | 85 | 40 | 0.75 | 0.761 | 0.945 | +0.184 [+0.082, +0.279] |
| No concept CNN | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.662 | 0.969 | +0.308 [+0.241, +0.365] |
| Mean pooling | T2 | all droplets | 105 | 20 | 0.50 | 0.460 | 0.874 | +0.414 [+0.306, +0.517] |
| Mean pooling | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.483 | 0.874 | +0.391 [+0.280, +0.491] |
| Mean pooling | T3 | all droplets | 85 | 40 | 0.75 | 0.764 | 0.945 | +0.181 [+0.070, +0.274] |
| Mean pooling | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.674 | 0.938 | +0.265 [+0.214, +0.316] |
| No radial prior | T2 | all droplets | 105 | 20 | 0.50 | 0.458 | 0.868 | +0.410 [+0.297, +0.515] |
| No radial prior | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.485 | 0.868 | +0.383 [+0.270, +0.485] |
| No radial prior | T3 | all droplets | 85 | 40 | 0.75 | 0.770 | 0.947 | +0.177 [+0.062, +0.269] |
| No radial prior | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.681 | 0.906 | +0.225 [+0.179, +0.271] |
| Fixed disks | T2 | all droplets | 105 | 20 | 0.50 | 0.464 | 0.884 | +0.420 [+0.308, +0.540] |
| Fixed disks | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.490 | 0.884 | +0.394 [+0.284, +0.512] |
| Fixed disks | T3 | all droplets | 85 | 40 | 0.75 | 0.761 | 0.944 | +0.182 [+0.070, +0.276] |
| Fixed disks | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.688 | 0.920 | +0.232 [+0.129, +0.335] |
| One growth round | T2 | all droplets | 105 | 20 | 0.50 | 0.461 | 0.853 | +0.392 [+0.264, +0.522] |
| One growth round | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.471 | 0.853 | +0.382 [+0.259, +0.511] |
| One growth round | T3 | all droplets | 85 | 40 | 0.75 | 0.761 | 0.926 | +0.165 [+0.047, +0.265] |
| One growth round | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.690 | 0.914 | +0.224 [+0.158, +0.307] |
| Cellpose seeds | T2 | all droplets | 105 | 20 | 0.50 | 0.455 | 0.863 | +0.408 [+0.285, +0.523] |
| Cellpose seeds | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.454 | 0.863 | +0.409 [+0.280, +0.524] |
| Cellpose seeds | T3 | all droplets | 85 | 40 | 0.75 | 0.759 | 0.948 | +0.189 [+0.082, +0.282] |
| Cellpose seeds | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.678 | 0.917 | +0.239 [+0.177, +0.301] |
| Window radius 6 | T2 | all droplets | 105 | 20 | 0.50 | 0.456 | 0.867 | +0.411 [+0.291, +0.524] |
| Window radius 6 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.474 | 0.867 | +0.393 [+0.272, +0.502] |
| Window radius 6 | T3 | all droplets | 85 | 40 | 0.75 | 0.776 | 0.951 | +0.174 [+0.060, +0.275] |
| Window radius 6 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.704 | 0.936 | +0.232 [+0.167, +0.298] |
| Window radius 15 | T2 | all droplets | 105 | 20 | 0.50 | 0.467 | 0.889 | +0.422 [+0.299, +0.551] |
| Window radius 15 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.485 | 0.889 | +0.403 [+0.282, +0.532] |
| Window radius 15 | T3 | all droplets | 85 | 40 | 0.75 | 0.771 | 0.948 | +0.177 [+0.062, +0.264] |
| Window radius 15 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.690 | 0.944 | +0.254 [+0.223, +0.275] |
| Window radius 20 | T2 | all droplets | 105 | 20 | 0.50 | 0.460 | 0.873 | +0.413 [+0.290, +0.539] |
| Window radius 20 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.469 | 0.873 | +0.404 [+0.284, +0.531] |
| Window radius 20 | T3 | all droplets | 85 | 40 | 0.75 | 0.768 | 0.935 | +0.166 [+0.063, +0.260] |
| Window radius 20 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.686 | 0.920 | +0.233 [+0.176, +0.290] |
| Hot-spot threshold z=3 | T2 | all droplets | 105 | 20 | 0.50 | 0.465 | 0.852 | +0.387 [+0.290, +0.494] |
| Hot-spot threshold z=3 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.479 | 0.852 | +0.373 [+0.276, +0.485] |
| Hot-spot threshold z=3 | T3 | all droplets | 85 | 40 | 0.75 | 0.773 | 0.963 | +0.189 [+0.075, +0.283] |
| Hot-spot threshold z=3 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.700 | 0.984 | +0.285 [+0.197, +0.357] |
| Hot-spot threshold z=5 | T2 | all droplets | 105 | 20 | 0.50 | 0.444 | 0.838 | +0.395 [+0.231, +0.523] |
| Hot-spot threshold z=5 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.468 | 0.838 | +0.371 [+0.211, +0.499] |
| Hot-spot threshold z=5 | T3 | all droplets | 85 | 40 | 0.75 | 0.749 | 0.929 | +0.180 [+0.063, +0.273] |
| Hot-spot threshold z=5 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.686 | 0.908 | +0.222 [+0.147, +0.296] |
| ConvNeXt-T, train+val | T2 | all droplets | 105 | 20 | 0.50 | 0.469 | 0.733 | +0.265 [+0.129, +0.383] |
| ConvNeXt-T, train+val | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.488 | 0.733 | +0.246 [+0.114, +0.362] |
| ConvNeXt-T, train+val | T3 | all droplets | 85 | 40 | 0.75 | 0.736 | 0.925 | +0.189 [+0.123, +0.245] |
| ConvNeXt-T, train+val | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.689 | 0.979 | +0.290 [+0.276, +0.310] |
| EfficientNetV2-S, train+val | T2 | all droplets | 105 | 20 | 0.50 | 0.477 | 0.749 | +0.273 [+0.160, +0.368] |
| EfficientNetV2-S, train+val | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.485 | 0.749 | +0.264 [+0.149, +0.370] |
| EfficientNetV2-S, train+val | T3 | all droplets | 85 | 40 | 0.75 | 0.726 | 0.964 | +0.238 [+0.163, +0.305] |
| EfficientNetV2-S, train+val | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.700 | 1.024 | +0.324 [+0.280, +0.358] |
| ResNet-50 | T2 | all droplets | 105 | 20 | 0.50 | 0.478 | 0.946 | +0.468 [+0.338, +0.582] |
| ResNet-50 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.481 | 0.946 | +0.464 [+0.333, +0.586] |
| ResNet-50 | T3 | all droplets | 85 | 40 | 0.75 | 0.761 | 1.011 | +0.250 [+0.148, +0.348] |
| ResNet-50 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.680 | 1.103 | +0.422 [+0.255, +0.554] |
| ResNet-101 | T2 | all droplets | 105 | 20 | 0.50 | 0.492 | 0.937 | +0.445 [+0.302, +0.575] |
| ResNet-101 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.528 | 0.937 | +0.410 [+0.272, +0.542] |
| ResNet-101 | T3 | all droplets | 85 | 40 | 0.75 | 0.765 | 0.949 | +0.184 [+0.105, +0.260] |
| ResNet-101 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.718 | 0.968 | +0.250 [+0.139, +0.348] |
| DenseNet-121 | T2 | all droplets | 105 | 20 | 0.50 | 0.465 | 0.872 | +0.406 [+0.239, +0.532] |
| DenseNet-121 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.480 | 0.872 | +0.392 [+0.219, +0.517] |
| DenseNet-121 | T3 | all droplets | 85 | 40 | 0.75 | 0.733 | 0.961 | +0.229 [+0.137, +0.325] |
| DenseNet-121 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.681 | 1.064 | +0.383 [+0.262, +0.524] |
| RegNetY-3.2GF | T2 | all droplets | 105 | 20 | 0.50 | 0.483 | 0.852 | +0.369 [+0.241, +0.455] |
| RegNetY-3.2GF | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.472 | 0.852 | +0.380 [+0.257, +0.471] |
| RegNetY-3.2GF | T3 | all droplets | 85 | 40 | 0.75 | 0.736 | 0.952 | +0.215 [+0.122, +0.314] |
| RegNetY-3.2GF | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.687 | 1.053 | +0.366 [+0.230, +0.522] |
| EfficientNet-B4 | T2 | all droplets | 105 | 20 | 0.50 | 0.489 | 0.944 | +0.455 [+0.302, +0.555] |
| EfficientNet-B4 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.501 | 0.944 | +0.442 [+0.285, +0.546] |
| EfficientNet-B4 | T3 | all droplets | 85 | 40 | 0.75 | 0.742 | 0.975 | +0.233 [+0.134, +0.327] |
| EfficientNet-B4 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.656 | 1.046 | +0.390 [+0.213, +0.524] |
| EfficientNetV2-S | T2 | all droplets | 105 | 20 | 0.50 | 0.486 | 0.942 | +0.456 [+0.255, +0.632] |
| EfficientNetV2-S | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.492 | 0.942 | +0.450 [+0.254, +0.627] |
| EfficientNetV2-S | T3 | all droplets | 85 | 40 | 0.75 | 0.737 | 0.973 | +0.236 [+0.147, +0.317] |
| EfficientNetV2-S | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.711 | 1.041 | +0.331 [+0.244, +0.419] |
| ConvNeXt-T | T2 | all droplets | 105 | 20 | 0.50 | 0.469 | 0.895 | +0.426 [+0.237, +0.552] |
| ConvNeXt-T | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.461 | 0.895 | +0.434 [+0.249, +0.568] |
| ConvNeXt-T | T3 | all droplets | 85 | 40 | 0.75 | 0.740 | 0.935 | +0.195 [+0.089, +0.289] |
| ConvNeXt-T | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.694 | 1.026 | +0.332 [+0.249, +0.454] |
| ConvNeXt-S | T2 | all droplets | 105 | 20 | 0.50 | 0.458 | 0.874 | +0.415 [+0.251, +0.527] |
| ConvNeXt-S | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.457 | 0.874 | +0.416 [+0.252, +0.532] |
| ConvNeXt-S | T3 | all droplets | 85 | 40 | 0.75 | 0.723 | 0.927 | +0.204 [+0.108, +0.289] |
| ConvNeXt-S | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.684 | 0.987 | +0.303 [+0.213, +0.373] |
| ViT-S/16 | T2 | all droplets | 105 | 20 | 0.50 | 0.472 | 0.915 | +0.443 [+0.288, +0.542] |
| ViT-S/16 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.485 | 0.915 | +0.431 [+0.273, +0.532] |
| ViT-S/16 | T3 | all droplets | 85 | 40 | 0.75 | 0.731 | 0.960 | +0.229 [+0.148, +0.307] |
| ViT-S/16 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.680 | 1.011 | +0.331 [+0.200, +0.415] |
| DINOv2 ViT-S/14 | T2 | all droplets | 105 | 20 | 0.50 | 0.459 | 0.908 | +0.449 [+0.330, +0.531] |
| DINOv2 ViT-S/14 | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.477 | 0.908 | +0.431 [+0.310, +0.510] |
| DINOv2 ViT-S/14 | T3 | all droplets | 85 | 40 | 0.75 | 0.736 | 0.931 | +0.195 [+0.107, +0.274] |
| DINOv2 ViT-S/14 | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.702 | 1.002 | +0.300 [+0.214, +0.403] |
| Swin-T | T2 | all droplets | 105 | 20 | 0.50 | 0.454 | 0.882 | +0.428 [+0.272, +0.526] |
| Swin-T | T2 | common MgSO4 levels | 30 | 20 | 0.50 | 0.448 | 0.882 | +0.433 [+0.276, +0.538] |
| Swin-T | T3 | all droplets | 85 | 40 | 0.75 | 0.735 | 0.937 | +0.203 [+0.115, +0.288] |
| Swin-T | T3 | common MgSO4 levels | 10 | 15 | 0.75 | 0.694 | 1.019 | +0.325 [+0.200, +0.404] |

### Within-day R2

| model | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|
| Ours (single model) | 0.321 | 0.739 | 0.506 |
| Ours, 7-run ensemble | 0.497 | 0.742 | 0.565 |
| Swin-T, 7-run ensemble | 0.485 | 0.727 | 0.490 |
| ConvNeXt-T, 7-run ensemble | 0.445 | 0.723 | 0.459 |
| DINOv2 ViT-S/14, 7-run ensemble | 0.441 | 0.702 | 0.451 |
| EfficientNetV2-S, 7-run ensemble | 0.364 | 0.749 | 0.455 |
| No global bypass | 0.199 | 0.717 | 0.468 |
| No global bypass, concept gradient cut | 0.034 | 0.706 | 0.279 |
| No crystal branch | 0.324 | 0.727 | 0.514 |
| No EDS-pretrained init | 0.138 | 0.728 | 0.302 |
| Step losses off, no init | 0.217 | 0.738 | 0.383 |
| Step losses off, init kept | 0.397 | 0.713 | 0.454 |
| No SEM branch | 0.357 | 0.715 | 0.514 |
| No map loss | 0.020 | 0.706 | 0.306 |
| No map loss, init kept | 0.380 | 0.715 | 0.502 |
| No ring statistics | 0.401 | 0.732 | 0.478 |
| No concept CNN | 0.409 | 0.734 | 0.483 |
| Mean pooling | 0.339 | 0.718 | 0.512 |
| No radial prior | 0.323 | 0.715 | 0.490 |
| Fixed disks | 0.300 | 0.719 | 0.512 |
| One growth round | 0.335 | 0.721 | 0.508 |
| Cellpose seeds | 0.324 | 0.719 | 0.504 |
| Window radius 6 | 0.315 | 0.720 | 0.488 |
| Window radius 15 | 0.309 | 0.734 | 0.512 |
| Window radius 20 | 0.296 | 0.724 | 0.517 |
| Hot-spot threshold z=3 | 0.350 | 0.721 | 0.516 |
| Hot-spot threshold z=5 | 0.301 | 0.730 | 0.497 |
| ConvNeXt-T, train+val | 0.487 | 0.715 | 0.432 |
| EfficientNetV2-S, train+val | 0.417 | 0.735 | 0.446 |
| ResNet-50 | -0.058 | 0.637 | 0.264 |
| ResNet-101 | 0.041 | 0.638 | 0.265 |
| DenseNet-121 | 0.181 | 0.707 | 0.374 |
| RegNetY-3.2GF | 0.245 | 0.687 | 0.327 |
| EfficientNet-B4 | 0.036 | 0.631 | 0.253 |
| EfficientNetV2-S | 0.194 | 0.730 | 0.413 |
| ConvNeXt-T | 0.265 | 0.703 | 0.418 |
| ConvNeXt-S | 0.195 | 0.680 | 0.393 |
| ViT-S/16 | 0.218 | 0.647 | 0.310 |
| DINOv2 ViT-S/14 | 0.256 | 0.678 | 0.373 |
| Swin-T | 0.288 | 0.705 | 0.442 |

## session split

### Reference predictors without images (pooled)

| predictor | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 (mM) | MAE CaCl2 (mM) | MAE MgSO4 (mM) | test droplets without a matching training group |
|---|---|---|---|---|---|---|---|
| imaging day (train) | -0.204 | 0.002 | -0.093 | 0.571 | 0.467 | 0.466 | 379 |
| detector mode (train) | 0.438 | -0.003 | -0.053 | 0.423 | 0.468 | 0.455 | 0 |
| all training droplets (train) | -0.204 | 0.002 | -0.093 | 0.571 | 0.467 | 0.466 | -- |
| imaging day (train+val) | -0.240 | -0.006 | -0.104 | 0.578 | 0.469 | 0.469 | 379 |
| detector mode (train+val) | 0.396 | -0.017 | -0.063 | 0.436 | 0.471 | 0.458 | 0 |
| all training droplets (train+val) | -0.240 | -0.006 | -0.104 | 0.578 | 0.469 | 0.469 | -- |
| Ours (single model) | 0.727 | 0.677 | 0.397 | 0.244 | 0.227 | 0.337 | -- |

### NaHCO3 by imaging day and recipe table

| model | date | table | detector | n | true (mM) | mean predicted | bias | MAE | MAE CaCl2 | MAE MgSO4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.421 | +0.171 | 0.172 | 0.291 | 0.270 |
| Ours (single model) | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.343 | -0.157 | 0.162 | 0.224 | 0.367 |
| Ours (single model) | 2021-08-20 | 5 | SEI | 23 | 2.00 | 2.001 | +0.001 | 0.026 | 0.238 | 0.652 |
| Ours (single model) | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.488 | -0.512 | 0.541 | 0.270 | 0.471 |
| Ours (single model) | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.929 | -0.071 | 0.153 | 0.122 | 0.267 |
| Ours (single model) | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.620 | -0.130 | 0.245 | 0.202 | 0.241 |
| Ours (single model) | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.482 | -0.268 | 0.269 | 0.243 | 0.277 |
| EfficientNetV2-S | 2021-08-14 | 1 | BEC | 86 | 0.25 | 0.447 | +0.197 | 0.197 | 0.246 | 0.287 |
| EfficientNetV2-S | 2021-08-17 | 2 | BEC | 50 | 0.50 | 0.380 | -0.120 | 0.143 | 0.208 | 0.338 |
| EfficientNetV2-S | 2021-08-20 | 5 | SEI | 23 | 2.00 | 1.873 | -0.127 | 0.162 | 0.212 | 0.681 |
| EfficientNetV2-S | 2021-08-21 | 5 | SEI | 70 | 2.00 | 1.356 | -0.644 | 0.644 | 0.285 | 0.390 |
| EfficientNetV2-S | 2021-08-22 | 4 | SEI | 65 | 1.00 | 0.977 | -0.023 | 0.171 | 0.135 | 0.249 |
| EfficientNetV2-S | 2021-08-27 | 3 | BEC | 77 | 0.75 | 0.673 | -0.077 | 0.210 | 0.191 | 0.309 |
| EfficientNetV2-S | 2021-08-28 | 3 | BEC | 8 | 0.75 | 0.584 | -0.166 | 0.201 | 0.297 | 0.457 |

### AUC on days with two tables

The test sets of this split contain no day with two recipe tables.

### Detector mode

| model | mode | n | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 | MAE CaCl2 | MAE MgSO4 |
|---|---|---|---|---|---|---|---|---|
| Ours (single model) | BEC | 221 | -0.105 | 0.636 | 0.613 | 0.199 | 0.243 | 0.282 |
| Ours (single model) | SEI | 158 | 0.177 | 0.735 | -0.046 | 0.306 | 0.204 | 0.414 |
| No global bypass | BEC | 221 | -0.353 | 0.609 | 0.620 | 0.216 | 0.261 | 0.271 |
| No global bypass | SEI | 158 | 0.236 | 0.690 | 0.104 | 0.325 | 0.221 | 0.387 |
| No global bypass, concept gradient cut | BEC | 221 | -0.582 | 0.679 | 0.417 | 0.226 | 0.235 | 0.352 |
| No global bypass, concept gradient cut | SEI | 158 | 0.495 | 0.720 | -0.090 | 0.242 | 0.213 | 0.435 |
| No crystal branch | BEC | 221 | -0.085 | 0.633 | 0.644 | 0.204 | 0.234 | 0.271 |
| No crystal branch | SEI | 158 | 0.201 | 0.762 | -0.082 | 0.301 | 0.194 | 0.441 |
| No EDS-pretrained init | BEC | 221 | -0.677 | 0.647 | 0.485 | 0.252 | 0.237 | 0.324 |
| No EDS-pretrained init | SEI | 158 | 0.038 | 0.725 | -0.154 | 0.359 | 0.211 | 0.429 |
| Step losses off, no init | BEC | 221 | -0.698 | 0.661 | 0.404 | 0.241 | 0.226 | 0.342 |
| Step losses off, no init | SEI | 158 | -0.203 | 0.819 | -0.253 | 0.388 | 0.177 | 0.443 |
| Step losses off, init kept | BEC | 221 | -0.266 | 0.558 | 0.551 | 0.214 | 0.257 | 0.304 |
| Step losses off, init kept | SEI | 158 | 0.139 | 0.766 | -0.103 | 0.319 | 0.193 | 0.428 |
| No SEM branch | BEC | 221 | -0.248 | 0.560 | 0.590 | 0.224 | 0.272 | 0.280 |
| No SEM branch | SEI | 158 | 0.104 | 0.721 | -0.034 | 0.321 | 0.209 | 0.408 |
| ResNet-50 | BEC | 221 | -0.506 | 0.432 | 0.607 | 0.238 | 0.322 | 0.293 |
| ResNet-50 | SEI | 158 | -0.186 | 0.561 | -0.141 | 0.409 | 0.268 | 0.399 |
| ResNet-101 | BEC | 221 | -0.439 | 0.543 | 0.516 | 0.229 | 0.279 | 0.320 |
| ResNet-101 | SEI | 158 | -0.130 | 0.638 | -0.101 | 0.402 | 0.243 | 0.394 |
| DenseNet-121 | BEC | 221 | -0.997 | 0.523 | 0.587 | 0.271 | 0.292 | 0.295 |
| DenseNet-121 | SEI | 158 | -0.187 | 0.618 | -0.183 | 0.393 | 0.255 | 0.421 |
| RegNetY-3.2GF | BEC | 221 | -0.808 | 0.406 | 0.518 | 0.264 | 0.328 | 0.308 |
| RegNetY-3.2GF | SEI | 158 | -0.110 | 0.610 | -0.155 | 0.377 | 0.245 | 0.416 |
| EfficientNet-B4 | BEC | 221 | -1.382 | -3.127 | -3.764 | 0.213 | 0.369 | 0.429 |
| EfficientNet-B4 | SEI | 158 | -0.090 | 0.648 | -0.241 | 0.402 | 0.245 | 0.433 |
| EfficientNetV2-S | BEC | 221 | 0.016 | 0.704 | 0.517 | 0.190 | 0.220 | 0.312 |
| EfficientNetV2-S | SEI | 158 | -0.074 | 0.711 | -0.033 | 0.379 | 0.213 | 0.375 |
| ConvNeXt-T | BEC | 221 | -0.672 | 0.624 | 0.671 | 0.248 | 0.260 | 0.261 |
| ConvNeXt-T | SEI | 158 | -0.088 | 0.699 | -0.075 | 0.366 | 0.219 | 0.391 |
| ConvNeXt-S | BEC | 221 | -0.694 | 0.538 | 0.613 | 0.252 | 0.285 | 0.284 |
| ConvNeXt-S | SEI | 158 | 0.092 | 0.695 | -0.062 | 0.347 | 0.218 | 0.389 |
| ViT-S/16 | BEC | 221 | -0.862 | 0.553 | 0.500 | 0.267 | 0.280 | 0.312 |
| ViT-S/16 | SEI | 158 | -0.478 | 0.654 | -0.207 | 0.423 | 0.223 | 0.416 |
| DINOv2 ViT-S/14 | BEC | 221 | -0.832 | 0.529 | 0.567 | 0.261 | 0.288 | 0.303 |
| DINOv2 ViT-S/14 | SEI | 158 | -0.257 | 0.609 | -0.111 | 0.394 | 0.246 | 0.392 |
| Swin-T | BEC | 221 | -0.644 | 0.572 | 0.604 | 0.247 | 0.278 | 0.283 |
| Swin-T | SEI | 158 | -0.150 | 0.692 | -0.118 | 0.387 | 0.220 | 0.399 |

### Within-day R2

| model | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|
| Ours (single model) | -- | 0.661 | 0.235 |
| No global bypass | -- | 0.625 | 0.309 |
| No global bypass, concept gradient cut | -- | 0.681 | 0.072 |
| No crystal branch | -- | 0.672 | 0.241 |
| No EDS-pretrained init | -- | 0.664 | 0.091 |
| Step losses off, no init | -- | 0.714 | -0.013 |
| Step losses off, init kept | -- | 0.628 | 0.164 |
| No SEM branch | -- | 0.609 | 0.223 |
| ResNet-50 | -- | 0.460 | 0.187 |
| ResNet-101 | -- | 0.562 | 0.139 |
| DenseNet-121 | -- | 0.541 | 0.152 |
| RegNetY-3.2GF | -- | 0.466 | 0.115 |
| EfficientNet-B4 | -- | -1.669 | -3.057 |
| EfficientNetV2-S | -- | 0.692 | 0.171 |
| ConvNeXt-T | -- | 0.639 | 0.264 |
| ConvNeXt-S | -- | 0.584 | 0.228 |
| ViT-S/16 | -- | 0.575 | 0.078 |
| DINOv2 ViT-S/14 | -- | 0.540 | 0.171 |
| Swin-T | -- | 0.603 | 0.195 |

## Not available

- recipe 896 input: no complete run for abl_896
