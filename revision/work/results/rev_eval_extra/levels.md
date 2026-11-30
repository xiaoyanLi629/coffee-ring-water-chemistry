# Calibration and residuals by design level (protocol amendment 14, section 3.2)

Secondary analysis. Single models: every statistic per seed, then the mean over seeds. Point predictions of the paper are not changed by any recalibration.

## recipe split (625 droplets, R2 / MAE fold-mean)

| model | role | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 | MAE CaCl2 | MAE MgSO4 | 2 mM bias NaHCO3 | 2 mM bias CaCl2 | 2 mM bias MgSO4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) |  | 0.914 | 0.735 | 0.645 | 0.114 | 0.197 | 0.259 | -0.102 | -0.250 | -0.508 |
| Ours, 7-run ensemble |  | 0.936 | 0.737 | 0.688 | 0.099 | 0.195 | 0.239 | -0.093 | -0.261 | -0.478 |
| Swin-T (single model) | strongest on test and on validation | 0.910 | 0.696 | 0.598 | 0.112 | 0.205 | 0.260 | -0.105 | -0.267 | -0.540 |
| Swin-T, 7-run ensemble | strongest on test and on validation | 0.935 | 0.717 | 0.631 | 0.099 | 0.198 | 0.245 | -0.091 | -0.268 | -0.515 |
| EDS reader, 8-fold augmentation |  | 0.879 | 0.784 | 0.851 | 0.152 | 0.170 | 0.155 | -0.144 | -0.235 | -0.209 |
| EDS reader, no augmentation |  | 0.875 | 0.778 | 0.849 | 0.155 | 0.173 | 0.157 | -0.138 | -0.227 | -0.206 |
| Staged pipeline, 8-fold augmentation |  | 0.890 | 0.687 | 0.512 | 0.140 | 0.206 | 0.299 | -0.040 | -0.278 | -0.631 |
| C0 (448 input) |  | 0.905 | 0.721 | 0.577 | 0.120 | 0.201 | 0.282 | -0.125 | -0.257 | -0.549 |
| C2 (448 input + substrate statistics) |  | 0.904 | 0.716 | 0.570 | 0.121 | 0.202 | 0.284 | -0.119 | -0.244 | -0.551 |

### NaHCO3: bias / MAE by true level (mM)

| model | 0.25 (n=125) | 0.5 (n=125) | 0.75 (n=125) | 1 (n=125) | 2 (n=125) |
|---|---|---|---|---|---|
| Ours (single model) | +0.046 / 0.077 | +0.029 / 0.120 | +0.077 / 0.138 | -0.005 / 0.108 | -0.102 / 0.125 |
| Ours, 7-run ensemble | +0.037 / 0.066 | +0.004 / 0.103 | +0.057 / 0.117 | -0.013 / 0.098 | -0.093 / 0.111 |
| Swin-T (single model) | +0.031 / 0.064 | +0.022 / 0.123 | +0.049 / 0.121 | +0.013 / 0.097 | -0.105 / 0.155 |
| Swin-T, 7-run ensemble | +0.030 / 0.061 | +0.006 / 0.104 | +0.045 / 0.107 | +0.010 / 0.084 | -0.091 / 0.136 |
| EDS reader, 8-fold augmentation | +0.129 / 0.130 | -0.041 / 0.129 | +0.132 / 0.152 | -0.088 / 0.145 | -0.144 / 0.205 |
| EDS reader, no augmentation | +0.134 / 0.134 | -0.041 / 0.128 | +0.140 / 0.162 | -0.092 / 0.149 | -0.138 / 0.204 |
| Staged pipeline, 8-fold augmentation | +0.108 / 0.109 | +0.043 / 0.131 | +0.058 / 0.154 | +0.032 / 0.150 | -0.040 / 0.159 |
| C0 (448 input) | +0.041 / 0.074 | +0.018 / 0.114 | +0.064 / 0.140 | -0.002 / 0.116 | -0.125 / 0.158 |
| C2 (448 input + substrate statistics) | +0.047 / 0.075 | +0.021 / 0.114 | +0.063 / 0.134 | +0.004 / 0.127 | -0.119 / 0.154 |

### NaHCO3: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.909 | 1.006 | 0.278 / 0.285 | 0.508 / 0.506 | 0.790 / 0.795 | 1.060 / 0.956 | 1.910 / 1.958 |
| Ours, 7-run ensemble | 0.925 | 1.013 | 0.273 / 0.276 | 0.496 / 0.508 | 0.774 / 0.780 | 1.037 / 0.964 | 1.912 / 1.972 |
| Swin-T (single model) | 0.917 | 0.992 | 0.269 / 0.278 | 0.490 / 0.509 | 0.794 / 0.794 | 1.049 / 0.990 | 1.909 / 1.930 |
| Swin-T, 7-run ensemble | 0.930 | 1.005 | 0.271 / 0.270 | 0.487 / 0.512 | 0.790 / 0.774 | 1.040 / 0.970 | 1.913 / 1.974 |
| EDS reader, 8-fold augmentation | 0.860 | 1.022 | 0.329 / 0.344 | 0.488 / 0.436 | 0.792 / 0.840 | 1.009 / 0.930 | 1.872 / 1.950 |
| EDS reader, no augmentation | 0.862 | 1.016 | 0.330 / 0.342 | 0.490 / 0.450 | 0.791 / 0.826 | 1.016 / 0.924 | 1.876 / 1.958 |
| Staged pipeline, 8-fold augmentation | 0.925 | 0.968 | 0.336 / 0.301 | 0.504 / 0.495 | 0.780 / 0.800 | 1.109 / 0.947 | 1.973 / 1.957 |
| C0 (448 input) | 0.901 | 1.005 | 0.274 / 0.284 | 0.496 / 0.502 | 0.782 / 0.794 | 1.056 / 0.978 | 1.887 / 1.942 |
| C2 (448 input + substrate statistics) | 0.902 | 1.003 | 0.279 / 0.284 | 0.500 / 0.503 | 0.781 / 0.793 | 1.059 / 0.982 | 1.896 / 1.938 |

### CaCl2: bias / MAE by true level (mM)

| model | 0.5 (n=125) | 0.75 (n=125) | 1 (n=125) | 1.5 (n=125) | 2 (n=125) |
|---|---|---|---|---|---|
| Ours (single model) | +0.135 / 0.148 | +0.088 / 0.158 | +0.054 / 0.208 | +0.023 / 0.196 | -0.250 / 0.273 |
| Ours, 7-run ensemble | +0.134 / 0.145 | +0.084 / 0.152 | +0.064 / 0.201 | +0.022 / 0.201 | -0.261 / 0.278 |
| Swin-T (single model) | +0.122 / 0.135 | +0.070 / 0.158 | +0.070 / 0.232 | +0.017 / 0.213 | -0.267 / 0.287 |
| Swin-T, 7-run ensemble | +0.115 / 0.126 | +0.071 / 0.149 | +0.071 / 0.229 | +0.027 / 0.203 | -0.268 / 0.284 |
| EDS reader, 8-fold augmentation | +0.081 / 0.096 | +0.046 / 0.137 | -0.016 / 0.180 | -0.041 / 0.189 | -0.235 / 0.247 |
| EDS reader, no augmentation | +0.083 / 0.100 | +0.053 / 0.143 | -0.015 / 0.188 | -0.032 / 0.190 | -0.227 / 0.246 |
| Staged pipeline, 8-fold augmentation | +0.129 / 0.138 | +0.101 / 0.165 | +0.024 / 0.215 | +0.049 / 0.222 | -0.278 / 0.288 |
| C0 (448 input) | +0.125 / 0.141 | +0.088 / 0.160 | +0.062 / 0.230 | +0.020 / 0.200 | -0.257 / 0.275 |
| C2 (448 input + substrate statistics) | +0.135 / 0.145 | +0.097 / 0.163 | +0.066 / 0.228 | +0.032 / 0.199 | -0.244 / 0.273 |

### CaCl2: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.768 | 0.980 | 0.582 / 0.588 | 0.779 / 0.763 | 1.080 / 1.050 | 1.504 / 1.558 | 1.854 / 1.792 |
| Ours, 7-run ensemble | 0.763 | 0.989 | 0.584 / 0.580 | 0.781 / 0.764 | 1.081 / 1.048 | 1.503 / 1.584 | 1.844 / 1.774 |
| Swin-T (single model) | 0.767 | 0.941 | 0.563 / 0.579 | 0.769 / 0.768 | 1.057 / 1.065 | 1.514 / 1.573 | 1.858 / 1.764 |
| Swin-T, 7-run ensemble | 0.771 | 0.961 | 0.569 / 0.574 | 0.766 / 0.756 | 1.063 / 1.068 | 1.523 / 1.594 | 1.846 / 1.758 |
| EDS reader, 8-fold augmentation | 0.805 | 0.990 | 0.550 / 0.568 | 0.737 / 0.766 | 0.997 / 1.054 | 1.451 / 1.500 | 1.850 / 1.862 |
| EDS reader, no augmentation | 0.809 | 0.976 | 0.549 / 0.572 | 0.739 / 0.772 | 1.003 / 1.052 | 1.460 / 1.504 | 1.862 / 1.850 |
| Staged pipeline, 8-fold augmentation | 0.761 | 0.936 | 0.576 / 0.599 | 0.771 / 0.768 | 1.049 / 1.053 | 1.510 / 1.574 | 1.869 / 1.757 |
| C0 (448 input) | 0.767 | 0.965 | 0.567 / 0.587 | 0.776 / 0.763 | 1.092 / 1.055 | 1.501 / 1.563 | 1.853 / 1.782 |
| C2 (448 input + substrate statistics) | 0.771 | 0.958 | 0.579 / 0.583 | 0.778 / 0.779 | 1.100 / 1.038 | 1.513 / 1.569 | 1.866 / 1.782 |

### MgSO4: bias / MAE by true level (mM)

| model | 0.25 (n=125) | 0.5 (n=125) | 0.75 (n=125) | 1 (n=125) | 2 (n=125) |
|---|---|---|---|---|---|
| Ours (single model) | +0.242 / 0.245 | +0.106 / 0.171 | +0.063 / 0.153 | -0.033 / 0.212 | -0.508 / 0.515 |
| Ours, 7-run ensemble | +0.222 / 0.225 | +0.079 / 0.147 | +0.047 / 0.138 | -0.058 / 0.202 | -0.478 / 0.482 |
| Swin-T (single model) | +0.186 / 0.206 | +0.072 / 0.171 | +0.042 / 0.176 | -0.065 / 0.201 | -0.540 / 0.547 |
| Swin-T, 7-run ensemble | +0.188 / 0.203 | +0.071 / 0.162 | +0.050 / 0.158 | -0.082 / 0.183 | -0.515 / 0.520 |
| EDS reader, 8-fold augmentation | +0.112 / 0.113 | +0.015 / 0.089 | -0.017 / 0.099 | -0.017 / 0.201 | -0.209 / 0.271 |
| EDS reader, no augmentation | +0.112 / 0.114 | +0.016 / 0.091 | -0.014 / 0.111 | -0.012 / 0.205 | -0.206 / 0.264 |
| Staged pipeline, 8-fold augmentation | +0.252 / 0.252 | +0.094 / 0.166 | +0.032 / 0.175 | -0.036 / 0.248 | -0.631 / 0.653 |
| C0 (448 input) | +0.244 / 0.245 | +0.111 / 0.196 | +0.038 / 0.169 | -0.016 / 0.243 | -0.549 / 0.557 |
| C2 (448 input + substrate statistics) | +0.234 / 0.237 | +0.118 / 0.194 | +0.044 / 0.177 | -0.025 / 0.251 | -0.551 / 0.562 |

### MgSO4: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.577 | 1.144 | 0.400 / 0.367 | 0.610 / 0.558 | 0.773 / 0.746 | 1.001 / 1.095 | 1.585 / 1.733 |
| Ours, 7-run ensemble | 0.608 | 1.162 | 0.390 / 0.358 | 0.592 / 0.526 | 0.752 / 0.764 | 0.982 / 1.064 | 1.597 / 1.788 |
| Swin-T (single model) | 0.586 | 1.047 | 0.336 / 0.367 | 0.563 / 0.556 | 0.748 / 0.826 | 0.965 / 1.085 | 1.583 / 1.666 |
| Swin-T, 7-run ensemble | 0.598 | 1.085 | 0.347 / 0.346 | 0.571 / 0.550 | 0.752 / 0.844 | 0.959 / 1.044 | 1.584 / 1.716 |
| EDS reader, 8-fold augmentation | 0.831 | 1.022 | 0.339 / 0.298 | 0.505 / 0.526 | 0.709 / 0.756 | 0.994 / 1.000 | 1.837 / 1.920 |
| EDS reader, no augmentation | 0.833 | 1.016 | 0.339 / 0.308 | 0.502 / 0.516 | 0.709 / 0.764 | 1.002 / 0.992 | 1.843 / 1.920 |
| Staged pipeline, 8-fold augmentation | 0.504 | 1.029 | 0.406 / 0.374 | 0.571 / 0.613 | 0.733 / 0.851 | 0.946 / 1.061 | 1.555 / 1.601 |
| C0 (448 input) | 0.554 | 1.051 | 0.384 / 0.382 | 0.601 / 0.580 | 0.763 / 0.812 | 0.984 / 1.064 | 1.596 / 1.663 |
| C2 (448 input + substrate statistics) | 0.554 | 1.037 | 0.384 / 0.380 | 0.596 / 0.576 | 0.759 / 0.842 | 0.979 / 1.041 | 1.600 / 1.660 |

### Split-conformal coverage (width in mM), calibrated on the other folds

| model | unit | nominal % | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|---|---|
| Ours (single model) | droplet | 90 | 0.897 (0.534) | 0.898 (0.856) | 0.899 (1.183) |
| Ours (single model) | droplet, calibrated on fold validation | 90 | 0.927 (0.660) | 0.925 (1.000) | 0.943 (1.583) |
| Ours, 7-run ensemble | droplet | 80 | 0.800 (0.297) | 0.794 (0.649) | 0.802 (0.693) |
| Ours, 7-run ensemble | droplet | 90 | 0.894 (0.439) | 0.904 (0.845) | 0.904 (1.060) |
| Ours, 7-run ensemble | droplet | 95 | 0.950 (0.703) | 0.947 (1.059) | 0.947 (1.528) |
| Ours, 7-run ensemble | recipe_mean | 80 | 0.816 (0.245) | 0.808 (0.574) | 0.808 (0.694) |
| Ours, 7-run ensemble | recipe_mean | 90 | 0.888 (0.413) | 0.904 (0.788) | 0.912 (0.992) |
| Ours, 7-run ensemble | recipe_mean | 95 | 0.952 (0.649) | 0.960 (0.962) | 0.944 (1.379) |
| Swin-T (single model) | droplet | 90 | 0.899 (0.510) | 0.902 (0.916) | 0.899 (1.282) |
| Swin-T (single model) | droplet, calibrated on fold validation | 90 | 0.929 (0.686) | 0.920 (1.057) | 0.921 (1.579) |
| Swin-T, 7-run ensemble | droplet | 80 | 0.798 (0.267) | 0.797 (0.630) | 0.805 (0.696) |
| Swin-T, 7-run ensemble | droplet | 90 | 0.907 (0.467) | 0.896 (0.868) | 0.899 (1.213) |
| Swin-T, 7-run ensemble | droplet | 95 | 0.949 (0.655) | 0.939 (1.115) | 0.947 (1.821) |
| Swin-T, 7-run ensemble | recipe_mean | 80 | 0.808 (0.256) | 0.816 (0.590) | 0.792 (0.673) |
| Swin-T, 7-run ensemble | recipe_mean | 90 | 0.912 (0.458) | 0.912 (0.741) | 0.912 (1.179) |
| Swin-T, 7-run ensemble | recipe_mean | 95 | 0.936 (0.675) | 0.952 (1.078) | 0.960 (1.731) |
| EDS reader, 8-fold augmentation | droplet | 90 | 0.902 (0.679) | 0.901 (0.752) | 0.894 (0.665) |
| EDS reader, no augmentation | droplet | 90 | 0.904 (0.709) | 0.906 (0.769) | 0.898 (0.666) |
| Staged pipeline, 8-fold augmentation | droplet | 90 | 0.890 (0.596) | 0.897 (0.894) | 0.900 (1.390) |
| C0 (448 input) | droplet | 90 | 0.897 (0.593) | 0.899 (0.873) | 0.900 (1.314) |
| C0 (448 input) | droplet, calibrated on fold validation | 90 | 0.896 (0.639) | 0.925 (1.073) | 0.934 (1.702) |
| C2 (448 input + substrate statistics) | droplet | 90 | 0.898 (0.602) | 0.897 (0.884) | 0.898 (1.336) |
| C2 (448 input + substrate statistics) | droplet, calibrated on fold validation | 90 | 0.913 (0.679) | 0.928 (1.093) | 0.929 (1.666) |

### Coverage at 90 % by true level (droplets, other-fold calibration)

NaHCO3

| model | 0.25 | 0.5 | 0.75 | 1 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 0.946 | 0.883 | 0.882 | 0.936 | 0.838 |
| Ours, 7-run ensemble | 0.944 | 0.904 | 0.872 | 0.912 | 0.840 |
| Swin-T (single model) | 0.963 | 0.870 | 0.886 | 0.938 | 0.835 |
| Swin-T, 7-run ensemble | 0.960 | 0.872 | 0.904 | 0.960 | 0.840 |
| EDS reader, 8-fold augmentation | 0.936 | 0.960 | 0.896 | 0.936 | 0.784 |
| EDS reader, no augmentation | 0.928 | 0.960 | 0.896 | 0.936 | 0.800 |
| Staged pipeline, 8-fold augmentation | 0.939 | 0.877 | 0.888 | 0.883 | 0.864 |
| C0 (448 input) | 0.958 | 0.885 | 0.896 | 0.947 | 0.797 |
| C2 (448 input + substrate statistics) | 0.957 | 0.882 | 0.901 | 0.934 | 0.814 |

CaCl2

| model | 0.5 | 0.75 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 0.958 | 0.936 | 0.910 | 0.922 | 0.762 |
| Ours, 7-run ensemble | 0.960 | 0.944 | 0.936 | 0.920 | 0.760 |
| Swin-T (single model) | 0.970 | 0.954 | 0.854 | 0.923 | 0.808 |
| Swin-T, 7-run ensemble | 0.968 | 0.952 | 0.832 | 0.936 | 0.792 |
| EDS reader, 8-fold augmentation | 0.992 | 0.920 | 0.904 | 0.904 | 0.784 |
| EDS reader, no augmentation | 0.992 | 0.920 | 0.904 | 0.920 | 0.792 |
| Staged pipeline, 8-fold augmentation | 0.963 | 0.928 | 0.915 | 0.901 | 0.776 |
| C0 (448 input) | 0.954 | 0.944 | 0.894 | 0.933 | 0.770 |
| C2 (448 input + substrate statistics) | 0.947 | 0.928 | 0.893 | 0.920 | 0.795 |

MgSO4

| model | 0.25 | 0.5 | 0.75 | 1 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 0.955 | 0.994 | 0.979 | 0.981 | 0.584 |
| Ours, 7-run ensemble | 0.952 | 0.992 | 0.992 | 0.976 | 0.608 |
| Swin-T (single model) | 0.968 | 0.987 | 0.979 | 0.982 | 0.579 |
| Swin-T, 7-run ensemble | 0.960 | 0.992 | 0.976 | 1.000 | 0.568 |
| EDS reader, 8-fold augmentation | 0.976 | 0.984 | 0.968 | 0.840 | 0.704 |
| EDS reader, no augmentation | 0.976 | 0.984 | 0.968 | 0.856 | 0.704 |
| Staged pipeline, 8-fold augmentation | 0.976 | 0.995 | 0.995 | 0.979 | 0.557 |
| C0 (448 input) | 0.974 | 0.995 | 0.987 | 0.958 | 0.584 |
| C2 (448 input + substrate statistics) | 0.976 | 0.989 | 0.987 | 0.954 | 0.586 |

### Recalibration fitted on the validation predictions of each fold: R2 / MAE / 2 mM bias

| model | method | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|---|
| Ours (single model) | none | 0.914 / 0.114 / -0.102 | 0.735 / 0.197 / -0.250 | 0.645 / 0.259 / -0.508 |
| Ours (single model) | linear | 0.912 / 0.123 / -0.065 | 0.678 / 0.230 / -0.397 | 0.590 / 0.289 / -0.380 |
| Ours (single model) | inverse | 0.875 / 0.153 / +0.090 | 0.548 / 0.283 / -0.012 | 0.384 / 0.353 / +0.014 |
| Ours (single model) | isotonic | 0.913 / 0.094 / -0.033 | 0.670 / 0.225 / -0.398 | 0.575 / 0.273 / -0.291 |
| Swin-T (single model) | none | 0.910 / 0.112 / -0.105 | 0.696 / 0.205 / -0.267 | 0.598 / 0.260 / -0.540 |
| Swin-T (single model) | linear | 0.903 / 0.128 / -0.068 | 0.620 / 0.247 / -0.461 | 0.550 / 0.291 / -0.424 |
| Swin-T (single model) | inverse | 0.865 / 0.161 / +0.076 | 0.491 / 0.292 / -0.045 | 0.367 / 0.363 / -0.076 |
| Swin-T (single model) | isotonic | 0.896 / 0.104 / -0.052 | 0.598 / 0.247 / -0.462 | 0.485 / 0.294 / -0.384 |
| C0 (448 input) | none | 0.905 / 0.120 / -0.125 | 0.721 / 0.201 / -0.257 | 0.577 / 0.282 / -0.549 |
| C0 (448 input) | linear | 0.895 / 0.137 / -0.031 | 0.660 / 0.237 / -0.417 | 0.484 / 0.325 / -0.427 |
| C0 (448 input) | inverse | 0.843 / 0.169 / +0.121 | 0.493 / 0.298 / -0.024 | 0.124 / 0.422 / +0.016 |
| C0 (448 input) | isotonic | 0.908 / 0.097 / -0.039 | 0.659 / 0.229 / -0.395 | 0.460 / 0.316 / -0.363 |
| C2 (448 input + substrate statistics) | none | 0.904 / 0.121 / -0.119 | 0.716 / 0.202 / -0.244 | 0.570 / 0.284 / -0.551 |
| C2 (448 input + substrate statistics) | linear | 0.892 / 0.137 / -0.033 | 0.649 / 0.241 / -0.423 | 0.482 / 0.325 / -0.429 |
| C2 (448 input + substrate statistics) | inverse | 0.826 / 0.175 / +0.142 | 0.479 / 0.304 / +0.001 | 0.147 / 0.417 / +0.005 |
| C2 (448 input + substrate statistics) | isotonic | 0.904 / 0.099 / -0.032 | 0.643 / 0.233 / -0.408 | 0.452 / 0.317 / -0.379 |

### Differences (a - b), MgSO4, recipe bootstrap

| a | b | R2 a | R2 b | difference [95% CI] | 2 mM bias a | 2 mM bias b | difference [95% CI] |
|---|---|---|---|---|---|---|---|
| Ours (single model) | EDS reader, 8-fold augmentation | 0.645 | 0.851 | -0.205 [-0.320, -0.131] | -0.508 | -0.209 | -0.299 [-0.399, -0.210] |
| Ours (single model) | Swin-T (single model) | 0.645 | 0.598 | +0.047 [-0.019, +0.108] | -0.508 | -0.540 | +0.031 [-0.040, +0.101] |
| Ours (single model) | EDS reader, no augmentation | 0.645 | 0.849 | -0.203 [-0.317, -0.129] | -0.508 | -0.206 | -0.303 [-0.401, -0.212] |
| Ours, 7-run ensemble | Swin-T, 7-run ensemble | 0.688 | 0.631 | +0.057 [+0.006, +0.116] | -0.478 | -0.515 | +0.037 [-0.031, +0.107] |

### MgSO4 residual structure

| a | b | r | r after removing level means |
|---|---|---|---|
| ours [7-run ensemble] | Swin-T [7-run ensemble] | 0.896 | 0.801 |
| ours [7-run ensemble] | Swin-T [single models] | 0.866 | 0.750 |
| ours [7-run ensemble] | EDS reader [augmented] | 0.579 | 0.426 |
| ours [single models] | Swin-T [7-run ensemble] | 0.861 | 0.732 |
| ours [single models] | Swin-T [single models] | 0.854 | 0.724 |
| ours [single models] | EDS reader [augmented] | 0.546 | 0.374 |
| Swin-T [7-run ensemble] | EDS reader [augmented] | 0.560 | 0.407 |
| Swin-T [single models] | EDS reader [augmented] | 0.539 | 0.375 |

| model | share of squared error common to the replicates of a recipe | value expected for independent replicate errors and zero mean |
|---|---|---|
| ours [7-run ensemble] | 0.844 | 0.200 |
| ours [single models] | 0.853 | 0.200 |
| Swin-T [7-run ensemble] | 0.854 | 0.200 |
| Swin-T [single models] | 0.856 | 0.200 |
| EDS reader [augmented] | 0.732 | 0.200 |

### Signed bias of MgSO4 by CaCl2 level (mM)

| model | 0.5 (n=125) | 0.75 (n=125) | 1 (n=125) | 1.5 (n=125) | 2 (n=125) |
|---|---|---|---|---|---|
| Ours (single model) | -0.002 | +0.025 | -0.009 | -0.066 | -0.078 |
| Ours, 7-run ensemble | -0.016 | +0.013 | -0.015 | -0.077 | -0.091 |
| Swin-T (single model) | +0.003 | -0.023 | -0.016 | -0.096 | -0.172 |
| Swin-T, 7-run ensemble | -0.013 | -0.023 | +0.000 | -0.093 | -0.160 |
| EDS reader, 8-fold augmentation | +0.015 | +0.046 | -0.020 | -0.031 | -0.126 |
| EDS reader, no augmentation | +0.013 | +0.051 | -0.022 | -0.029 | -0.118 |
| Staged pipeline, 8-fold augmentation | -0.050 | -0.021 | -0.023 | -0.094 | -0.100 |
| C0 (448 input) | -0.026 | +0.009 | +0.004 | -0.063 | -0.096 |
| C2 (448 input + substrate statistics) | -0.016 | +0.004 | +0.001 | -0.082 | -0.088 |

### Signed bias of CaCl2 by CaCl2 level (mM)

| model | 0.5 (n=125) | 0.75 (n=125) | 1 (n=125) | 1.5 (n=125) | 2 (n=125) |
|---|---|---|---|---|---|
| Ours (single model) | +0.135 | +0.088 | +0.054 | +0.023 | -0.250 |
| Ours, 7-run ensemble | +0.134 | +0.084 | +0.064 | +0.022 | -0.261 |
| Swin-T (single model) | +0.122 | +0.070 | +0.070 | +0.017 | -0.267 |
| Swin-T, 7-run ensemble | +0.115 | +0.071 | +0.071 | +0.027 | -0.268 |
| EDS reader, 8-fold augmentation | +0.081 | +0.046 | -0.016 | -0.041 | -0.235 |
| EDS reader, no augmentation | +0.083 | +0.053 | -0.015 | -0.032 | -0.227 |
| Staged pipeline, 8-fold augmentation | +0.129 | +0.101 | +0.024 | +0.049 | -0.278 |
| C0 (448 input) | +0.125 | +0.088 | +0.062 | +0.020 | -0.257 |
| C2 (448 input + substrate statistics) | +0.135 | +0.097 | +0.066 | +0.032 | -0.244 |

### Signed bias of MgSO4 by detector mode

| model | BEC (n=315) | SEI (n=310) |
|---|---|---|
| Ours (single model) | -0.034 | -0.018 |
| Ours, 7-run ensemble | -0.044 | -0.031 |
| Swin-T (single model) | -0.043 | -0.079 |
| Swin-T, 7-run ensemble | -0.037 | -0.078 |
| EDS reader, 8-fold augmentation | -0.027 | -0.019 |
| EDS reader, no augmentation | -0.022 | -0.020 |
| Staged pipeline, 8-fold augmentation | -0.033 | -0.083 |
| C0 (448 input) | -0.025 | -0.044 |
| C2 (448 input + substrate statistics) | -0.030 | -0.042 |

### Signed bias of CaCl2 by detector mode

| model | BEC (n=315) | SEI (n=310) |
|---|---|---|
| Ours (single model) | +0.010 | +0.010 |
| Ours, 7-run ensemble | +0.002 | +0.016 |
| Swin-T (single model) | +0.016 | -0.012 |
| Swin-T, 7-run ensemble | +0.007 | -0.001 |
| EDS reader, 8-fold augmentation | -0.019 | -0.048 |
| EDS reader, no augmentation | -0.011 | -0.044 |
| Staged pipeline, 8-fold augmentation | +0.008 | +0.002 |
| C0 (448 input) | +0.008 | +0.007 |
| C2 (448 input + substrate statistics) | +0.019 | +0.016 |

### Signed bias of MgSO4 by imaging day

| model | 2021-08-14 (n=86) | 2021-08-15 (n=29) | 2021-08-16 (n=65) | 2021-08-17 (n=50) | 2021-08-19 (n=52) | 2021-08-20 (n=23) | 2021-08-21 (n=70) | 2021-08-22 (n=65) | 2021-08-23 (n=75) | 2021-08-24 (n=25) | 2021-08-27 (n=77) | 2021-08-28 (n=8) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) | -0.082 | +0.076 | +0.056 | -0.144 | +0.132 | -0.180 | -0.094 | +0.126 | -0.211 | +0.232 | -0.040 | +0.110 |
| Ours, 7-run ensemble | -0.098 | +0.067 | +0.038 | -0.146 | +0.104 | -0.192 | -0.106 | +0.113 | -0.209 | +0.207 | -0.041 | +0.083 |
| Swin-T (single model) | -0.089 | +0.029 | +0.054 | -0.127 | +0.058 | -0.399 | -0.178 | +0.102 | -0.268 | +0.303 | -0.067 | +0.158 |
| Swin-T, 7-run ensemble | -0.099 | +0.038 | +0.062 | -0.120 | +0.065 | -0.443 | -0.153 | +0.110 | -0.279 | +0.284 | -0.045 | +0.135 |
| EDS reader, 8-fold augmentation | -0.100 | -0.001 | +0.096 | -0.111 | +0.067 | -0.152 | -0.031 | +0.037 | -0.117 | +0.102 | -0.011 | +0.052 |
| EDS reader, no augmentation | -0.096 | +0.000 | +0.104 | -0.106 | +0.066 | -0.162 | -0.029 | +0.033 | -0.115 | +0.108 | -0.008 | +0.042 |
| Staged pipeline, 8-fold augmentation | -0.154 | +0.144 | +0.054 | -0.181 | +0.103 | -0.353 | -0.209 | +0.132 | -0.276 | +0.147 | +0.043 | +0.124 |
| C0 (448 input) | -0.092 | +0.125 | +0.075 | -0.139 | +0.108 | -0.364 | -0.135 | +0.139 | -0.210 | +0.213 | -0.031 | +0.096 |
| C2 (448 input + substrate statistics) | -0.107 | +0.144 | +0.058 | -0.146 | +0.105 | -0.365 | -0.135 | +0.140 | -0.208 | +0.228 | -0.021 | +0.099 |

### Signed bias of CaCl2 by imaging day

| model | 2021-08-14 (n=86) | 2021-08-15 (n=29) | 2021-08-16 (n=65) | 2021-08-17 (n=50) | 2021-08-19 (n=52) | 2021-08-20 (n=23) | 2021-08-21 (n=70) | 2021-08-22 (n=65) | 2021-08-23 (n=75) | 2021-08-24 (n=25) | 2021-08-27 (n=77) | 2021-08-28 (n=8) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) | -0.011 | -0.157 | +0.082 | +0.017 | +0.006 | -0.050 | -0.051 | +0.014 | +0.052 | +0.108 | +0.038 | -0.067 |
| Ours, 7-run ensemble | -0.006 | -0.197 | +0.074 | +0.001 | +0.033 | -0.034 | -0.041 | +0.015 | +0.045 | +0.098 | +0.033 | -0.080 |
| Swin-T (single model) | -0.016 | -0.080 | +0.111 | +0.034 | -0.028 | -0.002 | -0.121 | -0.009 | +0.044 | +0.146 | +0.003 | -0.044 |
| Swin-T, 7-run ensemble | -0.014 | -0.117 | +0.107 | +0.014 | -0.001 | +0.004 | -0.096 | +0.005 | +0.033 | +0.144 | -0.002 | -0.064 |
| EDS reader, 8-fold augmentation | -0.060 | -0.101 | +0.056 | -0.098 | -0.011 | -0.055 | -0.088 | -0.027 | -0.081 | +0.039 | +0.049 | -0.043 |
| EDS reader, no augmentation | -0.055 | -0.091 | +0.067 | -0.092 | -0.009 | -0.049 | -0.083 | -0.030 | -0.071 | +0.045 | +0.055 | -0.028 |
| Staged pipeline, 8-fold augmentation | -0.017 | -0.180 | +0.078 | +0.019 | -0.039 | -0.033 | -0.040 | +0.025 | +0.060 | -0.002 | +0.030 | +0.124 |
| C0 (448 input) | -0.012 | -0.173 | +0.097 | +0.016 | -0.034 | -0.005 | -0.036 | -0.002 | +0.056 | +0.104 | +0.021 | -0.010 |
| C2 (448 input + substrate statistics) | -0.001 | -0.157 | +0.103 | +0.036 | -0.028 | +0.019 | -0.018 | -0.000 | +0.055 | +0.120 | +0.029 | +0.004 |

## session split (379 droplets, R2 / MAE pooled)

按天留出划分中，各折测试液滴来自不同拍摄日，跨折分割保形所需的可交换性不成立，覆盖率只作描述。

| model | role | R2 NaHCO3 | R2 CaCl2 | R2 MgSO4 | MAE NaHCO3 | MAE CaCl2 | MAE MgSO4 | 2 mM bias NaHCO3 | 2 mM bias CaCl2 | 2 mM bias MgSO4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (single model) |  | 0.727 | 0.677 | 0.397 | 0.244 | 0.227 | 0.337 | -0.386 | -0.338 | -0.623 |
| EfficientNetV2-S (single model) | strongest on test and on validation | 0.674 | 0.707 | 0.346 | 0.269 | 0.217 | 0.338 | -0.516 | -0.346 | -0.742 |

### NaHCO3: bias / MAE by true level (mM)

| model | 0.25 (n=86) | 0.5 (n=50) | 0.75 (n=85) | 1 (n=65) | 2 (n=93) |
|---|---|---|---|---|---|
| Ours (single model) | +0.171 / 0.172 | -0.157 / 0.162 | -0.143 / 0.248 | -0.071 / 0.153 | -0.386 / 0.414 |
| EfficientNetV2-S (single model) | +0.197 / 0.197 | -0.120 / 0.143 | -0.085 / 0.209 | -0.023 / 0.171 | -0.516 / 0.524 |

### NaHCO3: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.734 | 1.039 | 0.328 / 0.430 | 0.444 / 0.438 | 0.619 / 0.715 | 1.008 / 1.292 | 1.777 / 1.903 |
| EfficientNetV2-S (single model) | 0.634 | 1.136 | 0.352 / 0.386 | 0.485 / 0.466 | 0.667 / 0.761 | 1.033 / 1.334 | 1.636 / 1.831 |

### CaCl2: bias / MAE by true level (mM)

| model | 0.5 (n=70) | 0.75 (n=78) | 1 (n=80) | 1.5 (n=80) | 2 (n=71) |
|---|---|---|---|---|---|
| Ours (single model) | +0.133 / 0.158 | +0.081 / 0.198 | -0.006 / 0.182 | -0.191 / 0.249 | -0.338 / 0.352 |
| EfficientNetV2-S (single model) | +0.166 / 0.190 | +0.131 / 0.196 | +0.056 / 0.151 | -0.185 / 0.211 | -0.346 / 0.349 |

### CaCl2: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.674 | 1.031 | 0.551 / 0.612 | 0.795 / 0.834 | 1.035 / 1.070 | 1.314 / 1.399 | 1.739 / 1.839 |
| EfficientNetV2-S (single model) | 0.634 | 1.140 | 0.577 / 0.580 | 0.872 / 0.872 | 1.097 / 1.033 | 1.353 / 1.411 | 1.683 / 1.859 |

### MgSO4: bias / MAE by true level (mM)

| model | 0.25 (n=35) | 0.5 (n=68) | 0.75 (n=101) | 1 (n=85) | 2 (n=90) |
|---|---|---|---|---|---|
| Ours (single model) | +0.271 / 0.271 | +0.111 / 0.211 | -0.013 / 0.214 | -0.223 / 0.306 | -0.623 / 0.625 |
| EfficientNetV2-S (single model) | +0.245 / 0.245 | +0.146 / 0.192 | -0.015 / 0.195 | -0.191 / 0.236 | -0.742 / 0.742 |

### MgSO4: slopes and quintiles of the prediction

| model | slope pred on true | slope true on pred | quintile 1: pred / true | quintile 2: pred / true | quintile 3: pred / true | quintile 4: pred / true | quintile 5: pred / true |
|---|---|---|---|---|---|---|---|
| Ours (single model) | 0.504 | 0.940 | 0.387 / 0.603 | 0.574 / 0.797 | 0.765 / 0.898 | 0.971 / 1.030 | 1.588 / 1.742 |
| EfficientNetV2-S (single model) | 0.421 | 1.031 | 0.436 / 0.607 | 0.600 / 0.783 | 0.758 / 0.978 | 0.931 / 0.997 | 1.472 / 1.704 |

### Split-conformal coverage (width in mM), calibrated on the other folds

| model | unit | nominal % | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|---|---|
| Ours (single model) | droplet | 90 | 0.859 (1.198) | 0.899 (1.028) | 0.897 (1.590) |
| Ours (single model) | droplet, calibrated on fold validation | 90 | 0.562 (0.424) | 0.889 (1.179) | 0.767 (1.087) |
| EfficientNetV2-S (single model) | droplet | 90 | 0.851 (1.364) | 0.896 (0.976) | 0.908 (1.793) |
| EfficientNetV2-S (single model) | droplet, calibrated on fold validation | 90 | 0.619 (0.463) | 0.907 (1.230) | 0.747 (1.108) |

### Coverage at 90 % by true level (droplets, other-fold calibration)

NaHCO3

| model | 0.25 | 0.5 | 0.75 | 1 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 1.000 | 1.000 | 0.981 | 0.997 | 0.486 |
| EfficientNetV2-S (single model) | 1.000 | 1.000 | 0.991 | 1.000 | 0.445 |

CaCl2

| model | 0.5 | 0.75 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 0.966 | 0.933 | 0.978 | 0.870 | 0.718 |
| EfficientNetV2-S (single model) | 0.894 | 0.938 | 0.993 | 0.905 | 0.718 |

MgSO4

| model | 0.25 | 0.5 | 0.75 | 1 | 2 |
|---|---|---|---|---|---|
| Ours (single model) | 0.994 | 0.994 | 0.994 | 0.974 | 0.618 |
| EfficientNetV2-S (single model) | 1.000 | 1.000 | 1.000 | 1.000 | 0.622 |

### Recalibration fitted on the validation predictions of each fold: R2 / MAE / 2 mM bias

| model | method | NaHCO3 | CaCl2 | MgSO4 |
|---|---|---|---|---|
| Ours (single model) | none | 0.727 / 0.244 / -0.386 | 0.677 / 0.227 / -0.338 | 0.397 / 0.337 / -0.623 |
| Ours (single model) | linear | 0.727 / 0.255 / -0.321 | 0.666 / 0.243 / -0.323 | 0.367 / 0.357 / -0.584 |
| Ours (single model) | inverse | 0.734 / 0.251 / -0.192 | 0.442 / 0.314 / -0.079 | 0.305 / 0.373 / -0.475 |
| Ours (single model) | isotonic | 0.435 / 0.347 / -0.761 | 0.605 / 0.241 / -0.309 | 0.293 / 0.353 / -0.580 |
| EfficientNetV2-S (single model) | none | 0.674 / 0.269 / -0.516 | 0.707 / 0.217 / -0.346 | 0.346 / 0.338 / -0.742 |
| EfficientNetV2-S (single model) | linear | 0.649 / 0.278 / -0.533 | 0.674 / 0.236 / -0.345 | 0.277 / 0.366 / -0.693 |
| EfficientNetV2-S (single model) | inverse | 0.695 / 0.258 / -0.429 | 0.482 / 0.299 / -0.087 | 0.215 / 0.383 / -0.616 |
| EfficientNetV2-S (single model) | isotonic | 0.355 / 0.361 / -0.847 | 0.583 / 0.248 / -0.302 | 0.172 / 0.371 / -0.755 |

### Differences (a - b), MgSO4, recipe bootstrap

| a | b | R2 a | R2 b | difference [95% CI] | 2 mM bias a | 2 mM bias b | difference [95% CI] |
|---|---|---|---|---|---|---|---|
| Ours (single model) | EfficientNetV2-S (single model) | 0.397 | 0.346 | +0.051 [-0.048, +0.138] | -0.623 | -0.742 | +0.119 [+0.025, +0.215] |

### Signed bias of MgSO4 by CaCl2 level (mM)

| model | 0.5 (n=70) | 0.75 (n=78) | 1 (n=80) | 1.5 (n=80) | 2 (n=71) |
|---|---|---|---|---|---|
| Ours (single model) | -0.004 | -0.112 | -0.201 | -0.294 | -0.151 |
| EfficientNetV2-S (single model) | -0.065 | -0.146 | -0.152 | -0.293 | -0.204 |

### Signed bias of CaCl2 by CaCl2 level (mM)

| model | 0.5 (n=70) | 0.75 (n=78) | 1 (n=80) | 1.5 (n=80) | 2 (n=71) |
|---|---|---|---|---|---|
| Ours (single model) | +0.133 | +0.081 | -0.006 | -0.191 | -0.338 |
| EfficientNetV2-S (single model) | +0.166 | +0.131 | +0.056 | -0.185 | -0.346 |

### Signed bias of MgSO4 by detector mode

| model | BEC (n=221) | SEI (n=158) |
|---|---|---|
| Ours (single model) | -0.165 | -0.146 |
| EfficientNetV2-S (single model) | -0.188 | -0.155 |

### Signed bias of CaCl2 by detector mode

| model | BEC (n=221) | SEI (n=158) |
|---|---|---|
| Ours (single model) | -0.071 | -0.054 |
| EfficientNetV2-S (single model) | -0.078 | +0.027 |

### Signed bias of MgSO4 by imaging day

| model | 2021-08-14 (n=86) | 2021-08-17 (n=50) | 2021-08-20 (n=23) | 2021-08-21 (n=70) | 2021-08-22 (n=65) | 2021-08-27 (n=77) | 2021-08-28 (n=8) |
|---|---|---|---|---|---|---|---|
| Ours (single model) | -0.180 | -0.356 | -0.652 | -0.352 | +0.256 | -0.048 | +0.082 |
| EfficientNetV2-S (single model) | -0.120 | -0.331 | -0.677 | -0.352 | +0.242 | -0.169 | -0.204 |

### Signed bias of CaCl2 by imaging day

| model | 2021-08-14 (n=86) | 2021-08-17 (n=50) | 2021-08-20 (n=23) | 2021-08-21 (n=70) | 2021-08-22 (n=65) | 2021-08-27 (n=77) | 2021-08-28 (n=8) |
|---|---|---|---|---|---|---|---|
| Ours (single model) | +0.010 | -0.175 | +0.060 | -0.141 | -0.000 | -0.076 | -0.240 |
| EfficientNetV2-S (single model) | +0.026 | -0.182 | +0.091 | -0.001 | +0.034 | -0.106 | -0.275 |

## MgSO4 residual on 2021-08-22, levels 0.5 and 0.75 mM

| model | day held out | other held-out days, same levels | same droplets, recipe split |
|---|---|---|---|
| Ours (single model) | +0.209 | -0.020 | +0.091 |
| Swin-T (single model) | +0.265 | +0.025 | +0.117 |
| EfficientNetV2-S (single model) | +0.231 | -0.008 | +0.097 |

