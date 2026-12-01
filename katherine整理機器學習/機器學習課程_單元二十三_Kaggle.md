# 單元二十三：參加 Kaggle 競賽的入門流程

## 1. Kaggle 是什麼？

Kaggle 是資料科學與機器學習競賽平台。競賽通常提供訓練資料、需要預測的測試資料、提交格式和評分規則。參賽者建立模型，對測試資料產生預測，輸出指定格式的檔案並提交。

競賽分數是學習和比較的一種方式；它不一定代表模型能直接用於真實世界。開始前要閱讀競賽說明、資料欄位、評分指標和競賽規則。

## 2. 典型工作流程

1. **閱讀規則與目標**：確認要預測的欄位、評分指標、提交格式與限制。
2. **檢查資料**：了解列數、欄位、缺失值、標籤分布和可能的資料洩漏。
3. **建立驗證方式**：切出本地驗證資料，或使用適合資料型態的交叉驗證。
4. **建立基準模型**：先用簡單模型建立可比較的起點。
5. **前處理和調參**：使用 Pipeline、交叉驗證和適當搜尋方法。
6. **產生提交檔**：對競賽測試資料預測，按規定欄位與順序輸出。
7. **提交並記錄**：記錄模型、驗證方式和分數，避免只憑排行榜反覆猜測。

## 3. Kaggle 常見資料分工

競賽常提供：

- `train.csv`：含特徵和目標標籤，用於訓練和本地驗證。
- `test.csv`：含特徵但不含目標標籤，用來產生競賽提交預測。
- `sample_submission.csv`：提交格式範例，通常包含識別欄位和預測欄位。

不要把競賽的 `test.csv` 當作有標籤的測試集來計算本地 Accuracy；它的正確答案通常不公開。應從 `train.csv` 另外切分驗證資料或做交叉驗證。

## 4. 產生預測與提交檔的示意

以下程式假設已經讀入 pandas DataFrame `train`、`test`，目標欄為 `target`，識別欄為 `id`。真實競賽的欄位名稱和處理方法要按競賽說明修改。

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

target = "target"
id_column = "id"

feature_columns = [
    column for column in train.columns
    if column not in [target, id_column]
]

X = train[feature_columns]
y = train[target]
X_test = test[feature_columns]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)

# 此簡化例子只適用於數值特徵；類別欄位需要另外編碼。
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(n_estimators=200, random_state=0)
)
model.fit(X_train, y_train)

validation_predictions = model.predict(X_val)
# 在此依競賽指定指標評估 validation_predictions

# 選定流程後可用全部有標籤的訓練資料重新訓練，再預測競賽 test。
model.fit(X, y)
test_predictions = model.predict(X_test)

submission = pd.DataFrame({
    id_column: test[id_column],
    target: test_predictions
})
submission.to_csv("submission.csv", index=False)
```

這段是格式示意，不是任何特定競賽的完整解答。實際資料若有文字類別、日期、群組或時間順序，需要設計適合的前處理和驗證方式；不要直接把所有欄位當數字處理。

## 5. Pipeline 和交叉驗證在競賽中的作用

- Pipeline 把缺失值處理、縮放或編碼和模型接起來，避免訓練與預測處理不一致。
- K-fold CV 可用訓練標籤評估模型對未見資料的表現。
- Grid Search 可比較指定的超參數組合；搜尋範圍越大，計算成本越高。
- 若調參很多、需要較穩健地估計調參流程，可用 Nested CV；它通常比一般 CV 更耗時。
- Kaggle 公開排行榜分數不能取代本地驗證；反覆依排行榜調整可能造成對公開測試資料過度適配。

## 6. 提交前檢查

- 提交列數是否和 `test.csv` 相同？
- 識別欄是否正確且順序相符？
- 預測欄名稱是否符合範例檔？
- 有沒有缺失預測或不合法值？
- 評分指標和提交格式是否符合規則？
- 本地驗證方式是否模擬了競賽資料的實際切分方式？

## 7. 練習題與答案

1. Kaggle 的 `test.csv` 通常沒有標籤時，為什麼不能直接用它計算本地 Accuracy？
2. 為什麼要從有標籤的 `train.csv` 切出驗證資料？
3. `submission.csv` 通常要包含什麼？
4. 為什麼排行榜分數不應取代本地交叉驗證？
5. 若資料有時間順序，如何設計較合理的驗證方式？

**答案：**

1. 沒有正確標籤就無法比較預測與答案，因而不能計算 Accuracy。
2. 用來在保留答案的情況下評估模型、比較流程和設定，避免只看訓練表現。
3. 依競賽格式包含識別欄位和目標預測欄位，欄名、順序和列數都要符合要求。
4. 排行榜可能只反映部分測試資料，反覆依它調整會造成對該資料過度適配；本地驗證能提供更可控的比較。
5. 依時間先後用較早資料訓練、較晚資料驗證，模擬實際以過去預測未來。
