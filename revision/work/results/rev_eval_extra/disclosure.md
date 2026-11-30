# 数据与预处理披露（协议第 14 次修订 4.7 节）

## 逐字节相同的文件

### 模型实际读取的文件（data/）

| 文件数 | 相同组数 | 组内文件数 | 跨液滴的组 | 同一液滴内的组 | 含 SEM 的组 | 跨按配方测试折的组 | 跨按天测试折的组 | 训练/验证与测试都出现（按配方） | 训练/验证与测试都出现（按天） |
|---|---|---|---|---|---|---|---|---|---|
| 5000 | 10 | 20 | 8 | 2 | 1 | 7 | 0 | 7 | 0 |

| 文件数 | 液滴数 | 文件名 | 灰度范围 | 按配方测试折 | 按天测试折 | 成员（最多列 6 个） | 发布数据集的质量标记 |
|---|---|---|---|---|---|---|---|
| 2 | 2 | C.jpeg | 0–93 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:C.jpeg; T1_S4_1_rep:C.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Ca.jpeg | 0–167 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Ca.jpeg; T1_S4_1_rep:Ca.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Cl.jpeg | 0–120 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Cl.jpeg; T1_S4_1_rep:Cl.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Mg.jpeg | 0–93 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Mg.jpeg; T1_S4_1_rep:Mg.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Na.jpeg | 0–241 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Na.jpeg; T1_S4_1_rep:Na.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | O.jpeg | 0–194 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:O.jpeg; T1_S4_1_rep:O.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | S.jpeg | 0–166 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:S.jpeg; T1_S4_1_rep:S.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 1 | C.jpeg, Ca.jpeg | 0–91 | [3] | [1] | T2_S16_2_rep:C.jpeg; T2_S16_2_rep:Ca.jpeg | eds_element_duplicated: C.jpeg identical to Ca.jpeg |
| 2 | 2 | sem.jpg | 0–255 | [3] | 不在按天测试集 | T4_S20_3_rep:sem.jpg; T4_S20_4_rep:sem.jpg | sem_duplicated: sem.jpg and sem.txt byte-identical between replicates 3 and 4 |
| 2 | 1 | Mg.jpeg, O.jpeg | 0–196 | [3] | [1] | T5_S22_2_rep:Mg.jpeg; T5_S22_2_rep:O.jpeg | eds_element_duplicated: Mg.jpeg identical to O.jpeg |

### 原始发布文件（release/raw）

| 文件数 | 相同组数 | 组内文件数 | 跨液滴的组 | 同一液滴内的组 | 含 SEM 的组 | 跨按配方测试折的组 | 跨按天测试折的组 | 训练/验证与测试都出现（按配方） | 训练/验证与测试都出现（按天） |
|---|---|---|---|---|---|---|---|---|---|
| 5000 | 10 | 20 | 8 | 2 | 1 | 7 | 0 | 7 | 0 |

| 文件数 | 液滴数 | 文件名 | 灰度范围 | 按配方测试折 | 按天测试折 | 成员（最多列 6 个） | 发布数据集的质量标记 |
|---|---|---|---|---|---|---|---|
| 2 | 2 | C.jpeg | 0–93 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:C.jpeg; T1_S4_1_rep:C.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Ca.jpeg | 0–167 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Ca.jpeg; T1_S4_1_rep:Ca.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Cl.jpeg | 0–120 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Cl.jpeg; T1_S4_1_rep:Cl.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Mg.jpeg | 0–93 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Mg.jpeg; T1_S4_1_rep:Mg.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | Na.jpeg | 0–241 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:Na.jpeg; T1_S4_1_rep:Na.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | O.jpeg | 0–194 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:O.jpeg; T1_S4_1_rep:O.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 2 | S.jpeg | 0–166 | [1, 4] | 不在按天测试集 | T1_S3_5_rep:S.jpeg; T1_S4_1_rep:S.jpeg | eds_set_duplicated: all 7 EDS maps byte-identical between these two droplets; true maps of one droplet missing |
| 2 | 1 | C.jpeg, Ca.jpeg | 0–91 | [3] | [1] | T2_S16_2_rep:C.jpeg; T2_S16_2_rep:Ca.jpeg | eds_element_duplicated: C.jpeg identical to Ca.jpeg |
| 2 | 2 | sem.jpg | 0–255 | [3] | 不在按天测试集 | T4_S20_3_rep:sem.jpg; T4_S20_4_rep:sem.jpg | sem_duplicated: sem.jpg and sem.txt byte-identical between replicates 3 and 4 |
| 2 | 1 | Mg.jpeg, O.jpeg | 0–196 | [3] | [1] | T5_S22_2_rep:Mg.jpeg; T5_S22_2_rep:O.jpeg | eds_element_duplicated: Mg.jpeg identical to O.jpeg |

原始发布文件与 MD5SUMS 对照 5000 个，不一致 0 个，清单中没有 0 个。

data/ 与原始发布逐字节相同的文件数（每类 625 个）：sem.jpg 0，C.jpeg 625，Ca.jpeg 625，Cl.jpeg 625，Mg.jpeg 625，Na.jpeg 625，O.jpeg 625，S.jpeg 625。

## 放大倍数与原始尺寸

| 分组 | 40x | 43x | 45x | 50x | 55x |
|---|---|---|---|---|---|
| 全部 | 13 | 19 | 97 | 494 | 2 |
| 配方表 1 | 1 | 0 | 0 | 124 | 0 |
| 配方表 2 | 0 | 3 | 23 | 99 | 0 |
| 配方表 3 | 0 | 0 | 37 | 88 | 0 |
| 配方表 4 | 12 | 16 | 23 | 72 | 2 |
| 配方表 5 | 0 | 0 | 14 | 111 | 0 |
| 拍摄日 2021-08-14 | 0 | 0 | 0 | 86 | 0 |
| 拍摄日 2021-08-15 | 1 | 0 | 0 | 28 | 0 |
| 拍摄日 2021-08-16 | 0 | 0 | 8 | 57 | 0 |
| 拍摄日 2021-08-17 | 0 | 0 | 15 | 35 | 0 |
| 拍摄日 2021-08-19 | 0 | 3 | 0 | 49 | 0 |
| 拍摄日 2021-08-20 | 0 | 0 | 0 | 23 | 0 |
| 拍摄日 2021-08-21 | 0 | 0 | 14 | 56 | 0 |
| 拍摄日 2021-08-22 | 12 | 10 | 11 | 32 | 0 |
| 拍摄日 2021-08-23 | 0 | 6 | 12 | 55 | 2 |
| 拍摄日 2021-08-24 | 0 | 0 | 11 | 14 | 0 |
| 拍摄日 2021-08-27 | 0 | 0 | 24 | 53 | 0 |
| 拍摄日 2021-08-28 | 0 | 0 | 2 | 6 | 0 |

data 文件尺寸（宽x高：个数）：sem.jpg 2560x1920: 625；C.jpeg 1010x756: 3, 1010x757: 305, 1010x758: 246, 1048x786: 70, 909x682: 1；Ca.jpeg 1010x751: 1, 1010x757: 303, 1010x758: 250, 1048x786: 70, 909x682: 1；Cl.jpeg 1010x757: 305, 1010x758: 249, 1048x786: 70, 818x613: 1；Mg.jpeg 1010x757: 305, 1010x758: 250, 1048x786: 69, 943x707: 1；Na.jpeg 1010x756: 1, 1010x757: 303, 1010x758: 246, 1048x786: 70, 736x552: 1, 818x613: 3, 909x682: 1；O.jpeg 1010x753: 1, 1010x755: 1, 1010x757: 305, 1010x758: 248, 1048x786: 70；S.jpeg 1010x757: 305, 1010x758: 250, 1048x786: 70。

raw_release 文件尺寸（宽x高：个数）：sem.jpg 2560x1920: 625；C.jpeg 1010x756: 3, 1010x757: 305, 1010x758: 246, 1048x786: 70, 909x682: 1；Ca.jpeg 1010x751: 1, 1010x757: 303, 1010x758: 250, 1048x786: 70, 909x682: 1；Cl.jpeg 1010x757: 305, 1010x758: 249, 1048x786: 70, 818x613: 1；Mg.jpeg 1010x757: 305, 1010x758: 250, 1048x786: 69, 943x707: 1；Na.jpeg 1010x756: 1, 1010x757: 303, 1010x758: 246, 1048x786: 70, 736x552: 1, 818x613: 3, 909x682: 1；O.jpeg 1010x753: 1, 1010x755: 1, 1010x757: 305, 1010x758: 248, 1048x786: 70；S.jpeg 1010x757: 305, 1010x758: 250, 1048x786: 70。

data/ 中与元数据记录尺寸不同的 EDS 文件数：C 0，Ca 0，Cl 0，Mg 0，Na 0，O 0，S 0。

## SEM 与 EDS 配准的中位数回退

配准规则：per-droplet fit used if 0.995 <= s <= 1.03 and |tx|, |ty| <= 20, else the median of such fits。625 滴中有 119 滴使用中位数回退。全体液滴的中位数为 s=1.008，tx=-3.0，ty=4.0（EDS 栅格像素）。

### 中位数改用训练液滴（recipe）

| 折 | 训练滴数 | 其中典型拟合 | s | tx | ty | Δs | Δtx | Δty | 测试折中回退滴数 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 425 | 340 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 25 |
| 1 | 425 | 356 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 26 |
| 2 | 425 | 347 | 1.0060 | -3.0 | 4.0 | -0.0020 | +0 | +0 | 23 |
| 3 | 425 | 347 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 20 |
| 4 | 425 | 338 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 25 |

最大绝对变化：s 0.0020，tx 0，ty 0。

### 中位数改用训练液滴（session）

| 折 | 训练滴数 | 其中典型拟合 | s | tx | ty | Δs | Δtx | Δty | 测试折中回退滴数 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 485 | 373 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 4 |
| 1 | 495 | 412 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 13 |
| 2 | 500 | 403 | 1.0060 | -3.0 | 4.0 | -0.0020 | +0 | +0 | 13 |
| 3 | 505 | 413 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 23 |
| 4 | 490 | 402 | 1.0060 | -3.0 | 4.0 | -0.0020 | +0 | +0 | 24 |

最大绝对变化：s 0.0020，tx 0，ty 0。

### 中位数改用训练液滴（sessiondev）

| 折 | 训练滴数 | 其中典型拟合 | s | tx | ty | Δs | Δtx | Δty | 测试折中回退滴数 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 540 | 435 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 7 |
| 1 | 505 | 400 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 2 |
| 2 | 515 | 414 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 0 |
| 3 | 495 | 412 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 27 |
| 4 | 540 | 441 | 1.0080 | -3.0 | 4.0 | +0.0000 | +0 | +0 | 6 |

最大绝对变化：s 0.0000，tx 0，ty 0。

## 预训练与测试液滴的重叠

### 第一次投稿的按天实验（预训练按配方划分）

| 按天折 | 拍摄日 | 测试滴数 | 在预训练训练集 | 在预训练验证集 | 从未见过 |
|---|---|---|---|---|---|
| 0 | 2021-08-14 | 86 | 56 | 20 | 10 |
| 1 | 2021-08-17, 2021-08-20 | 73 | 58 | 0 | 15 |
| 2 | 2021-08-21 | 70 | 45 | 10 | 15 |
| 3 | 2021-08-22 | 65 | 45 | 5 | 15 |
| 4 | 2021-08-27, 2021-08-28 | 85 | 55 | 10 | 20 |
| 合计 |  | 379 | 259 | 45 | 75 |

以上重叠适用于使用该预训练的旧运行（sess10_conconly_init_s0, sess10_conconly_init_s1, sess10_conconly_init_s2, sess10_conconly_init_s3, sess10_conconly_init_s4, sess10_nocrystal_s0, sess10_nocrystal_s1, sess10_nocrystal_s2, sess10_nosem_s0, sess10_nosem_s1, sess10_nosem_s2, sess_v10_s0, sess_v10_s1, sess_v10_s2, sess_v10_s3, sess_v10_s4）；不使用预训练的旧运行是 sess10_conconly_s0, sess10_conconly_s1, sess10_conconly_s2, sess10_noinit_s0, sess10_noinit_s1, sess10_noinit_s2。检查点记录核对通过：所用预训练确为按配方划分的同一折。

### 本次的运行（读检查点记录的 init 与 split）

检查了 165 个端到端运行目录（其中正式运行 105 个、505 个折检查点，90 个使用预训练初始化）。测试液滴落在所用预训练训练集或验证集中的总数为 0；全部为零且划分、折号、分辨率一致：是。

| 运行 | 划分 | 折数 | train+val | 初始化 | 测试滴数 | 测试∩预训练训练 | 测试∩预训练验证 | 划分或折不一致 |
|---|---|---|---|---|---|---|---|---|
| abl_cellpose_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_cellpose_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_cellpose_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_conconly_init_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_conconly_init_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_conconly_init_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_conconly_s0 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_conconly_s1 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_conconly_s2 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_fixeddisk_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_fixeddisk_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_fixeddisk_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_iters1_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_iters1_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_iters1_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_meanpool_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_meanpool_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_meanpool_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noconcept_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noconcept_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noconcept_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nocrystal_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nocrystal_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nocrystal_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_detach_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_detach_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_detach_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noglobal_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noinit_s0 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_noinit_s1 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_noinit_s2 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_nomap_init_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nomap_init_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nomap_init_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nomap_s0 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_nomap_s1 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_nomap_s2 | data/splits/cv5_seed2026.json | 5 | 0 | none | 625 | 0 | 0 | 0 |
| abl_noradial_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noradial_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_noradial_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nosem_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nosem_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nosem_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nostats_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nostats_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_nostats_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r15_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r15_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r15_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r20_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r20_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r20_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r6_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r6_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_r6_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z3_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z3_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z3_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z5_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z5_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| abl_z5_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_s0 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_s1 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_s2 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_s3 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_s4 | data/splits/cv5_seed2026.json | 5 | 0 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_tv_s0 | data/splits/cv5_seed2026.json | 5 | 1 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_tv_s1 | data/splits/cv5_seed2026.json | 5 | 1 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_tv_s2 | data/splits/cv5_seed2026.json | 5 | 1 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_recipe_tv_s3 | data/splits/cv5_seed2026.json | 5 | 1 | results/cv5/unet_pc896_recipe/fold{fold}/best.pt | 625 | 0 | 0 | 0 |
| main_session_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| main_session_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| main_session_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| main_session_s3 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| main_session_s4 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| nested_ours_C0_s0 | data/splits/cv5_seed2026.json | 1 | 0 | results/cv5/unet_pc448_reg/fold{fold}/best.pt | 125 | 0 | 0 | 0 |
| nested_ours_C0_s1 | data/splits/cv5_seed2026.json | 1 | 0 | results/cv5/unet_pc448_reg/fold{fold}/best.pt | 125 | 0 | 0 | 0 |
| nested_ours_C0_s2 | data/splits/cv5_seed2026.json | 1 | 0 | results/cv5/unet_pc448_reg/fold{fold}/best.pt | 125 | 0 | 0 | 0 |
| nested_ours_C0_s3 | data/splits/cv5_seed2026.json | 1 | 0 | results/cv5/unet_pc448_reg/fold{fold}/best.pt | 125 | 0 | 0 | 0 |
| nested_ours_C0_s4 | data/splits/cv5_seed2026.json | 1 | 0 | results/cv5/unet_pc448_reg/fold{fold}/best.pt | 125 | 0 | 0 | 0 |
| sess_conconly_init_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_conconly_init_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_conconly_init_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_conconly_init_s3 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_conconly_init_s4 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_conconly_s0 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_conconly_s1 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_conconly_s2 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_nocrystal_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_nocrystal_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_nocrystal_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_detach_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_detach_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_detach_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noglobal_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_noinit_s0 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_noinit_s1 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_noinit_s2 | data/splits/session5.json | 5 | 0 | none | 379 | 0 | 0 | 0 |
| sess_nosem_s0 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_nosem_s1 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |
| sess_nosem_s2 | data/splits/session5.json | 5 | 0 | results/cv5/unet_pc896_session/fold{fold}/best.pt | 379 | 0 | 0 | 0 |

开发阶段运行（dev_）60 个，同样纳入上面的总数核对。SEM-only baselines (src/baselines/cv5_sem_regress.py) start from ImageNet weights; one checkpoint per run group was read。

## 每折物相中心与晶体标签改变比例

中心为晶体平均组成相对液滴平均的富集倍数，元素顺序 C, Ca, Cl, Mg, Na, O, S。

| 拟合 | 物相 | C | Ca | Cl | Mg | Na | O | S |
|---|---|---|---|---|---|---|---|---|
| all_data_new_masks | gypsum | 0.847 | 4.729 | 1.533 | 0.712 | 0.763 | 2.450 | 5.171 |
| all_data_new_masks | halite | 1.280 | 1.260 | 3.040 | 1.045 | 2.129 | 1.408 | 1.109 |
| all_data_new_masks | other | 0.615 | 0.545 | 0.692 | 0.921 | 0.710 | 0.864 | 0.662 |
| all_data_first_submission | gypsum | 0.822 | 3.088 | 1.262 | 0.802 | 0.752 | 1.881 | 3.144 |
| all_data_first_submission | halite | 1.262 | 1.037 | 3.887 | 1.035 | 2.761 | 1.327 | 0.978 |
| all_data_first_submission | other | 0.648 | 0.529 | 0.729 | 0.926 | 0.737 | 0.873 | 0.664 |
| recipe_fold0 | gypsum | 0.841 | 4.752 | 1.503 | 0.696 | 0.738 | 2.407 | 5.113 |
| recipe_fold0 | halite | 1.212 | 1.293 | 2.567 | 1.048 | 1.880 | 1.366 | 1.166 |
| recipe_fold0 | other | 0.590 | 0.497 | 0.700 | 0.929 | 0.695 | 0.887 | 0.665 |
| recipe_fold1 | gypsum | 0.850 | 4.854 | 1.528 | 0.698 | 0.770 | 2.498 | 5.383 |
| recipe_fold1 | halite | 1.270 | 1.204 | 3.162 | 1.043 | 2.216 | 1.389 | 1.094 |
| recipe_fold1 | other | 0.621 | 0.585 | 0.695 | 0.922 | 0.696 | 0.876 | 0.702 |
| recipe_fold2 | gypsum | 0.875 | 4.616 | 1.587 | 0.732 | 0.786 | 2.451 | 5.067 |
| recipe_fold2 | halite | 1.351 | 1.230 | 3.851 | 1.038 | 2.602 | 1.415 | 0.993 |
| recipe_fold2 | other | 0.645 | 0.601 | 0.729 | 0.927 | 0.706 | 0.884 | 0.688 |
| recipe_fold3 | gypsum | 0.855 | 4.646 | 1.555 | 0.725 | 0.770 | 2.444 | 5.035 |
| recipe_fold3 | halite | 1.368 | 1.195 | 3.562 | 1.071 | 2.424 | 1.485 | 1.106 |
| recipe_fold3 | other | 0.634 | 0.575 | 0.742 | 0.947 | 0.720 | 0.905 | 0.679 |
| recipe_fold4 | gypsum | 0.861 | 4.520 | 1.571 | 0.725 | 0.815 | 2.362 | 4.945 |
| recipe_fold4 | halite | 1.314 | 1.252 | 3.489 | 1.039 | 2.357 | 1.436 | 1.085 |
| recipe_fold4 | other | 0.654 | 0.539 | 0.682 | 0.915 | 0.744 | 0.838 | 0.634 |
| session_fold0 | gypsum | 0.875 | 4.934 | 1.579 | 0.685 | 0.842 | 2.509 | 5.554 |
| session_fold0 | halite | 1.300 | 1.275 | 3.190 | 1.062 | 2.217 | 1.450 | 1.102 |
| session_fold0 | other | 0.643 | 0.543 | 0.697 | 0.922 | 0.759 | 0.856 | 0.658 |
| session_fold1 | gypsum | 0.869 | 4.579 | 1.521 | 0.716 | 0.755 | 2.401 | 4.983 |
| session_fold1 | halite | 1.334 | 1.267 | 3.876 | 1.004 | 2.541 | 1.417 | 1.005 |
| session_fold1 | other | 0.654 | 0.598 | 0.721 | 0.928 | 0.717 | 0.880 | 0.693 |
| session_fold2 | gypsum | 0.834 | 5.172 | 1.579 | 0.692 | 0.744 | 2.622 | 5.736 |
| session_fold2 | halite | 1.192 | 1.344 | 2.186 | 1.058 | 1.600 | 1.386 | 1.171 |
| session_fold2 | other | 0.564 | 0.462 | 0.662 | 0.912 | 0.682 | 0.839 | 0.606 |
| session_fold3 | gypsum | 0.847 | 4.606 | 1.492 | 0.722 | 0.755 | 2.429 | 5.011 |
| session_fold3 | halite | 1.306 | 1.265 | 3.289 | 1.030 | 2.255 | 1.413 | 1.081 |
| session_fold3 | other | 0.622 | 0.565 | 0.699 | 0.918 | 0.705 | 0.869 | 0.673 |
| session_fold4 | gypsum | 0.854 | 4.639 | 1.602 | 0.732 | 0.783 | 2.428 | 5.040 |
| session_fold4 | halite | 1.333 | 1.272 | 3.227 | 1.039 | 2.255 | 1.429 | 1.090 |
| session_fold4 | other | 0.613 | 0.552 | 0.705 | 0.933 | 0.695 | 0.877 | 0.666 |
| sessiondev_fold0 | gypsum | 0.829 | 4.850 | 1.521 | 0.707 | 0.767 | 2.480 | 5.273 |
| sessiondev_fold0 | halite | 1.263 | 1.251 | 2.937 | 1.061 | 2.077 | 1.402 | 1.130 |
| sessiondev_fold0 | other | 0.609 | 0.537 | 0.689 | 0.922 | 0.711 | 0.859 | 0.663 |
| sessiondev_fold1 | gypsum | 0.855 | 4.798 | 1.574 | 0.698 | 0.786 | 2.513 | 5.370 |
| sessiondev_fold1 | halite | 1.301 | 1.271 | 3.204 | 1.055 | 2.236 | 1.436 | 1.116 |
| sessiondev_fold1 | other | 0.626 | 0.556 | 0.703 | 0.922 | 0.718 | 0.866 | 0.665 |
| sessiondev_fold2 | gypsum | 0.857 | 5.069 | 1.589 | 0.707 | 0.754 | 2.533 | 5.518 |
| sessiondev_fold2 | halite | 1.115 | 1.275 | 2.179 | 1.031 | 1.611 | 1.292 | 1.185 |
| sessiondev_fold2 | other | 0.582 | 0.484 | 0.659 | 0.910 | 0.683 | 0.840 | 0.627 |
| sessiondev_fold3 | gypsum | 0.832 | 4.480 | 1.521 | 0.710 | 0.723 | 2.402 | 4.950 |
| sessiondev_fold3 | halite | 1.347 | 1.282 | 3.258 | 1.043 | 2.266 | 1.461 | 1.103 |
| sessiondev_fold3 | other | 0.617 | 0.556 | 0.712 | 0.927 | 0.715 | 0.880 | 0.671 |
| sessiondev_fold4 | gypsum | 0.857 | 4.691 | 1.566 | 0.726 | 0.764 | 2.419 | 5.073 |
| sessiondev_fold4 | halite | 1.276 | 1.270 | 3.272 | 1.033 | 2.210 | 1.398 | 1.070 |
| sessiondev_fold4 | other | 0.628 | 0.559 | 0.708 | 0.929 | 0.707 | 0.873 | 0.661 |

改变比例的对照有两个：同一套新掩膜上用全部液滴拟合的中心（只反映“只用训练液滴”带来的变化）和第一次投稿使用的全数据中心（同时包含掩膜的变化）。

### 训练用参考晶体（88617 个有物相标签）

| 折 | 晶体数（全部液滴） | 相对全数据新掩膜：全部 | 训练液滴 | 测试液滴 | 相对第一次投稿中心：全部 | 训练液滴 | 测试液滴 |
|---|---|---|---|---|---|---|---|
| recipe_fold0 | 88617 | 3.54% | 3.66% | 3.27% | 12.42% | 12.49% | 12.94% |
| recipe_fold1 | 88617 | 1.94% | 1.96% | 1.92% | 10.57% | 10.68% | 10.17% |
| recipe_fold2 | 88617 | 4.30% | 4.27% | 4.48% | 8.63% | 8.71% | 7.75% |
| recipe_fold3 | 88617 | 3.05% | 3.04% | 2.94% | 9.15% | 9.08% | 8.90% |
| recipe_fold4 | 88617 | 2.57% | 2.59% | 2.48% | 8.45% | 8.47% | 8.51% |
| session_fold0 | 88617 | 1.38% | 1.38% | 1.46% | 10.92% | 11.05% | 11.03% |
| session_fold1 | 88617 | 3.75% | 3.34% | 5.20% | 8.64% | 8.05% | 10.79% |
| session_fold2 | 88617 | 7.90% | 8.20% | 6.85% | 16.51% | 17.05% | 14.38% |
| session_fold3 | 88617 | 1.42% | 1.46% | 0.87% | 9.42% | 9.78% | 6.14% |
| session_fold4 | 88617 | 1.41% | 1.47% | 0.88% | 9.77% | 10.20% | 3.86% |
| sessiondev_fold0 | 88617 | 0.80% | 0.80% | 0.87% | 11.08% | 10.86% | 12.69% |
| sessiondev_fold1 | 88617 | 1.14% | 1.11% | 1.56% | 10.66% | 10.36% | 13.57% |
| sessiondev_fold2 | 88617 | 6.97% | 6.75% | 7.34% | 15.66% | 14.54% | 18.21% |
| sessiondev_fold3 | 88617 | 1.81% | 1.82% | 1.40% | 9.53% | 9.65% | 6.00% |
| sessiondev_fold4 | 88617 | 1.17% | 1.15% | 0.70% | 9.70% | 9.71% | 4.62% |

### 拟合中心所用的晶体

| 折 | 晶体数（全部液滴） | 相对全数据新掩膜：全部 | 训练液滴 | 测试液滴 | 相对第一次投稿中心：全部 | 训练液滴 | 测试液滴 |
|---|---|---|---|---|---|---|---|
| recipe_fold0 | 62150 | 4.16% | 4.55% | 3.94% | 13.77% | 15.22% | 12.18% |
| recipe_fold1 | 62150 | 1.63% | 1.73% | 1.46% | 10.79% | 11.23% | 9.99% |
| recipe_fold2 | 62150 | 5.42% | 5.49% | 4.47% | 8.17% | 8.49% | 6.56% |
| recipe_fold3 | 62150 | 3.80% | 3.89% | 3.30% | 8.67% | 8.87% | 7.74% |
| recipe_fold4 | 62150 | 2.95% | 2.68% | 3.87% | 8.49% | 7.38% | 12.16% |
| session_fold0 | 62150 | 1.45% | 1.32% | 2.16% | 10.74% | 9.63% | 16.86% |
| session_fold1 | 62150 | 5.05% | 4.88% | 7.25% | 8.12% | 8.03% | 10.22% |
| session_fold2 | 62150 | 9.57% | 9.42% | 9.66% | 18.49% | 18.56% | 18.19% |
| session_fold3 | 62150 | 1.76% | 1.76% | 1.33% | 9.62% | 9.89% | 6.36% |
| session_fold4 | 62150 | 1.58% | 1.59% | 1.39% | 9.87% | 10.03% | 8.78% |
| sessiondev_fold0 | 62150 | 0.98% | 0.97% | 1.29% | 11.70% | 11.71% | 13.67% |
| sessiondev_fold1 | 62150 | 1.27% | 1.30% | 1.13% | 10.54% | 10.36% | 11.59% |
| sessiondev_fold2 | 62150 | 9.09% | 9.39% | 4.41% | 18.03% | 18.57% | 9.73% |
| sessiondev_fold3 | 62150 | 2.03% | 2.09% | 1.80% | 9.51% | 9.79% | 6.97% |
| sessiondev_fold4 | 62150 | 1.46% | 1.45% | 1.00% | 9.88% | 9.94% | 4.53% |

