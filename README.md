# CLIP-Adapter 重現實驗

影像分析 115-1 期末實作報告：重現 CLIP-Adapter 的少樣本分類實驗。

> P. Gao, S. Geng, R. Zhang, T. Ma, R. Fang, Y. Zhang, H. Li, and Y. Qiao,
> "CLIP-Adapter: Better Vision-Language Models with Feature Adapters,"
> *Int. J. Comput. Vis.*, vol. 132, pp. 581–595, 2024. (arXiv:2110.04544)

## 重現範圍

| 項目 | 內容 | 對應論文 |
|---|---|---|
| 資料集 | EuroSAT（衛星）、DTD（紋理）、Caltech101（一般物體） | 11 個資料集中的 3 個 |
| 骨幹網路 | RN50、ViT-B/32、ViT-B/16（OpenAI CLIP 權重） | Table 8 |
| 少樣本曲線 | 每類 1／2／4／8／16 張，seed 1、2、3 取平均 | Fig. 3 |
| 對照組 | Zero-shot CLIP、Linear probe CLIP | Fig. 3、Table 1 |
| 殘差比例 α | 0、0.2、…、1.0 | Table 6 |
| 轉接器變體 | 影像端／文字端／兩端 | Fig. 5 |
| 中間層大小 | D/2 … D/32 | Table 5 |
| t-SNE | EuroSAT 測試集特徵 | Fig. 6 |

CoOp 只引用論文的數字，沒有重跑。

## 和論文做法的差異

- **特徵預先抽好**：CLIP 兩個編碼器在 CLIP-Adapter 裡完全凍結，所以先把特徵存起來，訓練時只跑轉接器。
  論文每個 epoch 重新做隨機裁切和翻轉；這裡改成每張訓練圖預先抽 10 個隨機增強版本，訓練時每次隨機挑一個。
- **α 的選法**：論文對每個資料集在測試集上挑最好的 α。我們同時報告兩種：
  - test-best：和論文一樣，挑測試集最好的 α
  - val-picked：用少樣本驗證集（每類 min(K, 4) 張）挑 α，不偷看測試集
- **學習率**：論文寫 1e-5，但那是 CoOp 的暖身學習率；這裡用 CoOp 的設定：SGD、lr 2e-3、cosine、第一個 epoch 1e-5 暖身、batch 32。
- 轉接器結構、α 的定義（`α·adapter(x) + (1−α)·x`）、各資料集的提示句都照官方 `clip_adapter.py`。
- 資料切分用 CoOp 公開的 `split_zhou_*.json`，和論文相同。

## 環境

```powershell
conda create -p D:\Anaconda\envs\clip_adapter python=3.11
conda activate D:\Anaconda\envs\clip_adapter
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

測試環境：Windows 11、RTX 4050 Laptop（6 GB）、torch 2.5.1+cu121。

資料、模型權重、特徵快取的位置可用環境變數改：

| 變數 | 預設 |
|---|---|
| `CLIP_ADAPTER_DATA` | `D:\datasets\clip_adapter` |
| `CLIP_ADAPTER_MODELS` | `D:\models\clip` |
| `CLIP_ADAPTER_FEATURES` | `<DATA>\features` |

## 執行

```powershell
python prepare_data.py                 # 下載三個資料集和 CoOp 切分檔（約 800 MB）
python extract_features.py             # 抽 CLIP 特徵（三個骨幹）
python run_experiments.py fewshot      # 少樣本曲線 + α 掃描 + 骨幹比較
python run_experiments.py variants --backbones RN50
python run_experiments.py reduction --backbones RN50
python tsne.py                         # EuroSAT t-SNE
python summarize.py                    # 產生 results/summary.md 和 results/figs/
```

`run_experiments.py` 會跳過 `results/results.csv` 裡已經有的結果，中斷後可以接著跑。

## 檔案

```
clip_adapter/
  data.py       資料集、CoOp 切分、少樣本抽樣
  models.py     CLIP 載入、Adapter、CLIP-Adapter 分類頭
  train.py      zero-shot、linear probe、轉接器訓練
prepare_data.py     下載與整理資料
extract_features.py 抽取並快取 CLIP 特徵
run_experiments.py  所有實驗
tsne.py             t-SNE 圖
summarize.py        表格與圖
results/            實驗結果（results.csv、summary.md、figs/）
```

## 結果

見 [results/summary.md](results/summary.md)。
