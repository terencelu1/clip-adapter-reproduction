# 新一代 CLIP 類模型與原版 CLIP 的比較

本文件比較原版 OpenAI CLIP（論文使用的骨幹）與 2022–2025 年發表的 CLIP 類模型，
在 zero-shot 與加上 CLIP-Adapter 之後的表現。所有數字來自 `results/results.csv`，
可用 `python scripts/summarize.py` 重新產生（完整表格見 [results/summary.md](../results/summary.md)）。

## 比較的模型

為了和論文的 ViT-B/16 公平比較，新模型一律選 ViT-B/16、224 px 輸入的版本，透過 `open_clip` 載入。

| 名稱 | open_clip 架構 / 權重 | 來源 | 訓練資料 | 特徵維度 |
|---|---|---|---|---|
| RN50 | `RN50` / `openai` | OpenAI, 2021 | WIT-400M | 1024 |
| RN101 | `RN101` / `openai` | OpenAI, 2021 | WIT-400M | 512 |
| ViT-B/32 | `ViT-B-32` / `openai` | OpenAI, 2021 | WIT-400M | 512 |
| ViT-B/16 | `ViT-B-16` / `openai` | OpenAI, 2021 | WIT-400M | 512 |
| OpenCLIP-B/16 | `ViT-B-16` / `laion2b_s34b_b88k` | LAION, 2022 | LAION-2B | 512 |
| EVA02-CLIP-B/16 | `EVA02-B-16` / `merged2b_s8b_b131k` | BAAI, 2023 | Merged-2B | 512 |
| MetaCLIP-B/16 | `ViT-B-16-quickgelu` / `metaclip_fullcc` | Meta, 2023 | MetaCLIP 2.5B | 512 |
| DFN-B/16 | `ViT-B-16-quickgelu` / `dfn2b` | Apple, 2023 | DFN-2B | 512 |
| SigLIP-B/16 | `ViT-B-16-SigLIP` / `webli` | Google, 2023 | WebLI | 768 |
| SigLIP2-B/16 | `ViT-B-16-SigLIP2` / `webli` | Google, 2025 | WebLI | 768 |

## 實驗設定

與原版 CLIP 完全相同，只換骨幹：

- 資料集：EuroSAT、DTD、Caltech101，CoOp 切分。
- 每類 16 張訓練圖，seed 1、2、3 取平均。
- 提示句沿用官方 `clip_adapter.py` 的模板。
- 只加影像端轉接器（D → D/4 → D），α 掃 0.2、0.4、0.6、0.8、1.0。
- 訓練設定：SGD、lr 2e-3、200 epoch、cosine。
- logit scale 一律固定為 100（官方做法）。
- 主要數字用「val-picked α」，也就是用少樣本驗證集挑 α，不看測試集。

## 結果（16-shot，測試準確率 %）

### Zero-shot

| 骨幹 | EuroSAT | DTD | Caltech101 | 平均 |
|---|---|---|---|---|
| RN50 | 43.40 | 41.55 | 84.38 | 56.44 |
| RN101 | 30.72 | 37.88 | 89.86 | 52.82 |
| ViT-B/32 | 43.11 | 42.14 | 89.53 | 58.26 |
| ViT-B/16 | 32.47 | 41.25 | 91.56 | 55.09 |
| OpenCLIP-B/16 | 48.26 | 53.01 | 95.82 | 65.70 |
| EVA02-CLIP-B/16 | **58.15** | 50.18 | 97.20 | 68.51 |
| MetaCLIP-B/16 | 49.85 | 60.87 | 96.43 | **69.05** |
| DFN-B/16 | 50.19 | 54.20 | 96.63 | 67.01 |
| SigLIP-B/16 | 44.23 | 62.12 | 97.48 | 67.94 |
| SigLIP2-B/16 | 46.90 | **62.35** | **97.61** | 68.95 |

### CLIP-Adapter（val-picked α）與 Linear probe

| 骨幹 | EuroSAT | DTD | Caltech101 | 平均 | Linear probe 平均 |
|---|---|---|---|---|---|
| RN50 | 83.31 | 66.10 | 92.60 | 80.67 | 79.22 |
| RN101 | 80.94 | 67.30 | 94.31 | 80.85 | 81.51 |
| ViT-B/32 | 81.27 | 66.02 | 93.96 | 80.42 | 79.88 |
| ViT-B/16 | 83.32 | 68.40 | 94.89 | 82.20 | 80.99 |
| OpenCLIP-B/16 | 87.63 | 76.75 | 96.86 | 87.08 | 87.45 |
| EVA02-CLIP-B/16 | **89.25** | 75.51 | 97.82 | 87.53 | 86.94 |
| MetaCLIP-B/16 | 87.85 | 76.95 | 97.54 | 87.45 | 86.84 |
| DFN-B/16 | 88.33 | 77.52 | 97.54 | **87.80** | 87.68 |
| SigLIP-B/16 | 85.88 | 79.06 | 97.82 | 87.59 | 88.20 |
| SigLIP2-B/16 | 81.83 | **79.79** | **98.35** | 86.66 | 87.98 |

### CLIP-Adapter 相對 zero-shot 與 Linear probe 的增益（百分點）

| 骨幹 | 對 zero-shot：EuroSAT | DTD | Caltech101 | 對 linear probe：EuroSAT | DTD | Caltech101 |
|---|---|---|---|---|---|---|
| RN50 | +39.91 | +24.55 | +8.22 | +1.57 | +1.64 | +1.15 |
| RN101 | +50.22 | +29.42 | +4.45 | -3.82 | +0.83 | +1.02 |
| ViT-B/32 | +38.16 | +23.88 | +4.43 | +0.24 | +0.79 | +0.59 |
| ViT-B/16 | +50.85 | +27.15 | +3.33 | -0.32 | +3.11 | +0.84 |
| OpenCLIP-B/16 | +39.37 | +23.74 | +1.04 | -2.42 | +0.69 | +0.61 |
| EVA02-CLIP-B/16 | +31.10 | +25.33 | +0.62 | -0.12 | +1.28 | +0.61 |
| MetaCLIP-B/16 | +38.00 | +16.08 | +1.11 | -1.38 | +2.50 | +0.69 |
| DFN-B/16 | +38.14 | +23.32 | +0.91 | -0.44 | +0.75 | +0.05 |
| SigLIP-B/16 | +41.65 | +16.94 | +0.34 | -2.87 | +1.42 | -0.38 |
| SigLIP2-B/16 | +34.93 | +17.44 | +0.74 | -6.29 | +2.39 | -0.08 |

### 測試集最佳 α

| 骨幹 | EuroSAT | DTD | Caltech101 |
|---|---|---|---|
| RN50 | 0.8 | 0.8 | 0.6 |
| RN101 | 0.8 | 0.6 | 0.4 |
| ViT-B/32 | 0.8 | 0.6 | 0.4 |
| ViT-B/16 | 0.8 | 0.6 | 0.6 |
| OpenCLIP-B/16 | 0.8 | 0.4 | 0.4 |
| EVA02-CLIP-B/16 | 0.8 | 0.4 | 0.4 |
| MetaCLIP-B/16 | 0.8 | 0.4 | 0.6 |
| DFN-B/16 | 0.8 | 0.6 | 0.6 |
| SigLIP-B/16 | 0.8 | 0.6 | 0.6 |
| SigLIP2-B/16 | 0.8 | 0.4 | 0.4 |

![各骨幹 16-shot 的 zero-shot 與 CLIP-Adapter](../results/figures/backbones_16shot.png)

## 觀察

1. **新模型的 zero-shot 明顯較強。** 三個資料集平均約高 10–14 個百分點（53–58% 提升到 66–69%）。
   差距主要來自 DTD（紋理）與 Caltech101；EuroSAT 衛星影像對所有模型仍然困難（zero-shot 不到 60%）。
   以同樣的 ViT-B/16 架構來看，差異只在訓練資料與訓練方式，可見資料品質（LAION、DFN、MetaCLIP 的資料篩選）影響很大。
2. **CLIP-Adapter 在新模型上仍然有效，但增益跟著 zero-shot 的強弱變化。**
   - EuroSAT 這種和網路圖片差異大的領域，所有模型都進步 30 個百分點以上。
   - Caltech101 本來就接近飽和，新模型只剩 0.3–1.1 個百分點的空間。
   - 換句話說，轉接器補的是「預訓練沒涵蓋到的領域知識」。預訓練越好，能補的越少。
3. **和 linear probe 的差距在新模型上消失。**
   - 原版 CLIP 上，CLIP-Adapter 在 DTD、Caltech101 都贏 linear probe，和論文結論一致；EuroSAT 上 RN50、ViT-B/32 贏，ViT-B/16 略輸 0.3，RN101 輸 3.8（三個 seed 的標準差 3.0，驗證集挑 α 不穩定）。
   - 新模型上，EuroSAT 幾乎都輸 linear probe（SigLIP2 差 6.3 個百分點）。
   - DTD 仍贏 0.7–2.5 個百分點，Caltech101 大致打平。
   - 新模型的影像特徵本身就夠好分；保留 zero-shot 文字分類器的殘差設計，在領域差異大時反而會拖累。
4. **最佳 α 隨模型變強而變小。**
   - EuroSAT 一律是 0.8：領域差異大，需要轉接器多改一點。
   - DTD、Caltech101 上，原版 CLIP 多是 0.6–0.8，新模型多落在 0.4。
   - 這和論文對 α 的解釋一致：預訓練特徵越可靠，殘差應該保留越多原始特徵。
5. **SigLIP 系列在 EuroSAT 上不穩定。**
   - 三個 seed 的標準差約 4.5 個百分點，其他模型約 0.2–2。
   - 可能的原因是 SigLIP 以 sigmoid loss 和自己學到的 logit scale／bias 訓練，這裡為了一致都固定用 softmax 和 scale 100。
   - 為 SigLIP 調整 logit scale 或學習率可能會更好，但不在本次重現範圍內。

## 結論

- 在原版 CLIP 上，重現結果與論文相符：CLIP-Adapter 大幅勝過 zero-shot，在多數設定下也勝過 linear probe。
- 換成 2023–2025 年的 CLIP 類模型後，同樣的轉接器加上 16 張樣本，平均準確率從約 81% 提升到約 87–88%。
- 但這個提升大部分來自骨幹本身，而不是轉接器：
  - 新模型的 zero-shot 已比原版 CLIP 高 10 個百分點以上；
  - 轉接器相對 linear probe 的優勢縮小到接近零，在 EuroSAT 上甚至變成劣勢。
- 實務上，換一個更好的預訓練模型，效果比在舊模型上加轉接器更大。
- CLIP-Adapter 較適合用在「與預訓練資料差異中等」的領域（例如 DTD 紋理），此時它仍能穩定贏 linear probe 1–2.5 個百分點。
