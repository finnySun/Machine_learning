# 單元二十一：K-means 分群與 PCA 降維

## 1. K-means：指定群數的分群方法

K-means 是一種非監督式分群方法。使用者先指定群數 K，演算法反覆把資料分配給最近的群中心，再更新群中心，直到分群逐漸穩定。

它需要數值特徵，且依距離分群，因此特徵縮放通常很重要。K-means 的結果會受到 K、初始中心和資料形狀影響；它不會自動知道「正確群數」。

## 2. scikit-learn K-means 範例

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# X 是沒有標籤的數值特徵資料
model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=3, n_init=10, random_state=0)
)

cluster_ids = model.fit_predict(X)
print(cluster_ids)
```

`n_clusters=3` 指定要分成 3 群；`fit_predict` 會學習分群並回傳每筆資料所屬群的編號。群編號只是代碼，例如群 0 不代表比群 1「低級」或「更重要」。

## 3. 如何判斷分群結果？

可用領域知識檢查各群特徵、觀察不同 K 的結果，也可使用 silhouette score 等指標作參考。指標不能取代實際判斷：群組是否有用，仍取決於問題目的和資料品質。

## 4. PCA：用較少欄位概括資料

主成分分析（Principal Component Analysis，PCA）是一種常見的線性降維方法。它把原本相關的數值特徵轉換成較少個新的方向（主成分），盡量保留資料中的變異資訊。

可能用途：

- 把很多數值欄位濃縮成較少欄位。
- 將資料投影到二維，方便視覺化探索。
- 降低特徵數，可能減少部分模型成本。

PCA 的新主成分是原始特徵的組合，解讀通常不如原始欄位直觀。保留更多主成分通常能保留更多變異，但不保證保留對預測任務最有用的資訊。

## 5. scikit-learn PCA 範例

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

transformer = make_pipeline(
    StandardScaler(),
    PCA(n_components=2)
)

X_2d = transformer.fit_transform(X_train)
```

`n_components=2` 表示將資料轉成兩個主成分。做監督式預測時，PCA 應放在 Pipeline 中，並只從訓練資料學習轉換，再套用到驗證和測試資料，避免資料洩漏。

## 6. K-means 和 PCA 的差別

- K-means 是分群演算法：輸出每筆資料的群組編號。
- PCA 是降維轉換：輸出較少的新特徵，不會直接輸出群組或類別。

有時先用 PCA 把資料投影到兩維，再畫圖觀察分布；也可以把 PCA 作為後續模型的前處理，但要透過驗證判斷是否有幫助。

## 7. 練習題與答案

1. K-means 的 K 代表什麼？
2. 為什麼 K-means 常需考慮特徵縮放？
3. PCA 會直接替每筆資料指定群組嗎？
4. 為什麼監督式任務中，PCA 要只用訓練資料 fit？

**答案：**

1. 要分出的群數。
2. 它依據距離分群，不同量尺可能讓大範圍特徵主導距離。
3. 不會。PCA 轉換出較少的新特徵；分群是 K-means 等方法的工作。
4. 若用測試資料學轉換方向，測試資訊便進入訓練流程，造成資料洩漏。
