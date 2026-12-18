# CLIP-Adapter 重現實驗

影像分析（115-1）期末實作報告：重現 CLIP-Adapter 的少樣本影像分類實驗，並比較 2022–2025 年的新一代 CLIP 類模型。

參考論文：

> P. Gao, S. Geng, R. Zhang, T. Ma, R. Fang, Y. Zhang, H. Li, and Y. Qiao,
> "CLIP-Adapter: Better Vision-Language Models with Feature Adapters,"
> *International Journal of Computer Vision*, vol. 132, pp. 581–595, 2024. arXiv:2110.04544

## 方法簡介

CLIP-Adapter 凍結 CLIP 的影像與文字編碼器，只在影像特徵後面接一個小型瓶頸轉接器（D → D/4 → D 的兩層全連接層），
再用殘差比例 α 把轉接器的輸出和原始特徵混合：

```
f' = α · Adapter(f) + (1 − α) · f
```

分類器是 CLIP 由提示句（例如 `"{} texture."`）產生的文字特徵。α = 0 就是 zero-shot CLIP；α = 1 則完全不用殘差。

## 主要結果

完整表格見 [results/summary.md](results/summary.md)，新模型比較見 [docs/model_comparison.md](docs/model_comparison.md)。

### 與論文對照（RN50，16-shot，3 個 seed 平均，測試準確率 %）

| 資料集 | Zero-shot CLIP | Linear probe | CLIP-Adapter（本實作，val-picked α） | 論文 |
|---|---|---|---|---|
| EuroSAT | 43.40 | 81.74 | 83.31 | 82.85 |
| DTD | 41.55 | 64.46 | 66.10 | 66.06 |
| Caltech101 | 84.38 | 91.45 | 92.60 | 93.43 |

| 實驗 | 對應論文 | 結果 |
|---|---|---|
| 少樣本曲線（1–16 shot） | Fig. 3 | 重現「CLIP-Adapter 在少樣本時明顯勝過 linear probe，樣本越少差距越大」；16-shot 時兩者接近 |
| 殘差比例 α | Table 6 | DTD 上先升後降，0.6–0.8 最好（論文 0.6），α = 1 明顯下降 |
| 骨幹（DTD） | Table 8 | RN50 66.33 / RN101 67.65 / ViT-B/32 66.31 / ViT-B/16 69.11（論文 66.06 / 67.02 / 66.37 / 70.86） |
| 轉接器位置 | Fig. 5 | 三個資料集都是只加在影像端最好，與論文一致 |
| 中間層大小 | Table 5 | D/2–D/8 幾乎相同，D/16 以下開始下降 |
| t-SNE | Fig. 6 | 見 `results/figures/tsne_eurosat_RN50.png` |

![RN50 少樣本曲線](results/figures/fewshot_RN50.png)

### 新一代 CLIP 類模型（16-shot，三個資料集平均）

| 骨幹 | Zero-shot | CLIP-Adapter | Linear probe |
|---|---|---|---|
| OpenAI CLIP RN50 | 56.44 | 80.67 | 79.22 |
| OpenAI CLIP RN101 | 52.82 | 80.85 | 81.51 |
| OpenAI CLIP ViT-B/32 | 58.26 | 80.42 | 79.88 |
| OpenAI CLIP ViT-B/16 | 55.09 | 82.20 | 80.99 |
| OpenCLIP ViT-B/16（LAION-2B） | 65.70 | 87.08 | 87.45 |
| EVA02-CLIP ViT-B/16 | 68.51 | 87.53 | 86.94 |
| MetaCLIP ViT-B/16 | 69.05 | 87.45 | 86.84 |
| DFN ViT-B/16 | 67.01 | 87.80 | 87.68 |
| SigLIP ViT-B/16 | 67.94 | 87.59 | 88.20 |
| SigLIP2 ViT-B/16 | 68.95 | 86.66 | 87.98 |

新模型的 zero-shot 高出 10–14 個百分點。CLIP-Adapter 在新模型上仍然有效，但相對 linear probe 的優勢縮小到接近零。
詳細分析見 [docs/model_comparison.md](docs/model_comparison.md)。

## 和論文做法的差異

- **特徵預先抽好**：兩個 CLIP 編碼器在 CLIP-Adapter 中完全凍結，所以先把特徵存起來，訓練時只跑轉接器，每次訓練約 1–2 秒。
  論文每個 epoch 重新做隨機裁切與翻轉；這裡改成每張訓練圖預先抽 10 個隨機增強版本（RandomResizedCrop + 水平翻轉），訓練時每一步隨機挑一個。
- **α 的選法**：論文在測試集上挑最好的 α。本實作同時報告兩種：
  - test-best：與論文相同，取測試集最好的 α；
  - val-picked：用少樣本驗證集（每類 min(K, 4) 張）挑 α，不使用測試集。
- **學習率**：論文寫 1e-5，但那是 CoOp 的暖身學習率。本實作沿用 CoOp 的設定：
  - SGD，lr 2e-3，momentum 0.9，weight decay 5e-4，batch 32；
  - cosine 排程，第一個 epoch 用 1e-5 暖身。
- **epoch 數**：1-shot 50、2／4-shot 100、8／16-shot 200。
- **照官方做法的部分**：轉接器結構、α 的定義、各資料集的提示句，都照官方 `clip_adapter.py`。
- **資料切分**：使用 CoOp 公開的 `split_zhou_*.json`，few-shot 抽樣用 seed 1、2、3。
- **未重跑 CoOp**：CoOp 的數字只引用論文，沒有重跑。

## 環境

測試環境：Windows 11、NVIDIA RTX 4050 Laptop（6 GB）、Python 3.11、PyTorch 2.5.1 + CUDA 12.1。

```powershell
conda create -p D:\Anaconda\envs\clip_adapter python=3.11
conda activate D:\Anaconda\envs\clip_adapter
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e . --no-deps
```

`open_clip_torch` 固定在 2.32.0，因為較新的版本需要 torch 2.6 以上，直接安裝會把 CUDA 版的 torch 換成 CPU 版。

資料、模型權重、特徵快取與結果的位置都可以用環境變數修改：

| 變數 | 預設值 | 內容 |
|---|---|---|
| `CLIP_ADAPTER_DATA` | `D:\datasets\clip_adapter` | 三個資料集與 CoOp 切分檔 |
| `CLIP_ADAPTER_MODELS` | `D:\models\clip` | open_clip 權重（Hugging Face 快取放在同層的 `hf\`） |
| `CLIP_ADAPTER_FEATURES` | `<DATA>\features` | 特徵快取 |
| `CLIP_ADAPTER_RESULTS` | `<repo>\results` | 實驗結果 |

## 執行

```powershell
python scripts/prepare_data.py                                  # 下載資料集與 CoOp 切分檔（約 800 MB）
python scripts/extract_features.py --backbones RN50 RN101 ViT-B/32 ViT-B/16
python scripts/run_experiments.py fewshot --backbones RN50 RN101 ViT-B/32 ViT-B/16   # 少樣本曲線、α 掃描、骨幹比較
python scripts/run_experiments.py variants --backbones RN50     # 轉接器位置
python scripts/run_experiments.py reduction --backbones RN50    # 中間層大小
python scripts/tsne.py                                          # EuroSAT t-SNE
python scripts/summarize.py                                     # 產生 results/summary.md 與 results/figures/
```

新一代模型：

```powershell
$new = "OpenCLIP-B/16", "EVA02-CLIP-B/16", "MetaCLIP-B/16", "DFN-B/16", "SigLIP-B/16", "SigLIP2-B/16"
python scripts/extract_features.py --backbones $new
python scripts/run_experiments.py fewshot --backbones $new
```

- `run_experiments.py` 會跳過 `results/results.csv` 裡已有的結果，中斷後重跑即可接續。
- `--deadline HH:MM` 可以在指定時間自動停止。

執行時間（RTX 4050 Laptop）：

- 每個骨幹抽特徵約 6–7 分鐘；
- 一個骨幹三個資料集、全部 shot 數的少樣本實驗約 6 分鐘；
- 10 個骨幹全部跑完約 2 小時（含抽特徵）。

## 專案結構

```
clip-adapter-repro/
├── clip_adapter/            套件
│   ├── config.py            路徑與實驗常數（shot 數、seed）
│   ├── data.py              資料集、CoOp 切分、少樣本抽樣
│   ├── models.py            骨幹清單、CLIP 載入、Adapter、CLIP-Adapter 分類頭
│   └── train.py             zero-shot、linear probe、轉接器訓練
├── scripts/
│   ├── prepare_data.py      下載與整理資料
│   ├── extract_features.py  抽取並快取 CLIP 特徵
│   ├── run_experiments.py   少樣本、轉接器位置、中間層大小實驗
│   ├── tsne.py              t-SNE 圖
│   └── summarize.py         產生表格與圖
├── results/
│   ├── results.csv          每一次訓練的原始結果
│   ├── summary.md           彙整表格
│   └── figures/             圖
├── docs/
│   ├── model_comparison.md  新一代 CLIP 類模型與原版 CLIP 的比較
│   └── slides/              期末報告簡報與講稿
├── pyproject.toml
└── requirements.txt
```

## 實驗範圍

- 10 個骨幹：OpenAI CLIP 的 RN50、RN101、ViT-B/32、ViT-B/16，以及 6 個新一代模型。
- 每個骨幹、每個資料集都跑完 1／2／4／8／16 shot × 3 個 seed × 5 個 α，加上 zero-shot 與 linear probe。
- RN50 另外跑轉接器位置（影像端／文字端／兩端）與中間層大小（D/2–D/32）。
- `results/results.csv` 共 3,150 筆結果。

## 期末報告簡報

- [docs/slides/115IA期末報告-盧亭潤-王重棛.pptx](docs/slides/115IA期末報告-盧亭潤-王重棛.pptx)：5 頁簡報，數字皆由 `results/results.csv` 計算。
- [docs/slides/115IA期末報告-盧亭潤-王重棛_講稿.pdf](docs/slides/115IA期末報告-盧亭潤-王重棛_講稿.pdf)：每頁講稿。

## 參考資料

- 官方程式碼：<https://github.com/gaopengcuhk/CLIP-Adapter>
- CoOp（資料切分與訓練設定）：<https://github.com/KaiyangZhou/CoOp>
- OpenCLIP：<https://github.com/mlfoundations/open_clip>
