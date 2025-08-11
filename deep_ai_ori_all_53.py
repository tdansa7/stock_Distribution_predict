from sklearn.preprocessing import StandardScaler

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from datetime import datetime

from functools import reduce

path="stock_list_m_2\\"
path2="output_m\\list_"
path3="modelsaa\\list_20250811"
df_code = pd.read_csv(path+'codelist_csv_test.csv', encoding='shift-jis')
listcode_stock = df_code['code'].astype(str).tolist()


range_in = 20
range_out = 20


# ニューラルネットワークの定義
class DynamicNN(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size):
        super(DynamicNN, self).__init__()
        layers = []
        # 入力層
        layers.append(nn.Linear(input_size, hidden_layers[0]))
        layers.append(nn.ReLU())

        # 隠れ層
        for i in range(1, len(hidden_layers)):
            layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            layers.append(nn.ReLU())

        # 出力層
        layers.append(nn.Linear(hidden_layers[-1], output_size))
        #layers.append(nn.Softmax(dim=1))

        # モデルの層を設定
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


ind = 0
sum_value = 0
skip = 1

# 結果を格納するリスト
results2 = []
for codem in listcode_stock:
    if skip == 1:
        continue

    print(codem)

    df = pd.read_csv(path+codem+'_input.csv')#, encoding='shift-jis'
    
    # 日付列をdatetime型に変換（必要に応じて）
    df["datetime"] = df['date'] + df['time']
    df['date'] = pd.to_datetime(df['date'])
    df['time'] = pd.to_datetime(df['time'], format="%H:%M").dt.time

    #df = df.drop(columns=['high',"low"])
    df = df.replace("", np.nan).dropna().reset_index(drop=True)
    
    # 不要な列を削除 & NaN を削除
    #df.drop(columns=['high', "low"], inplace=True)
    df.replace("", np.nan, inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 日付ごとにグループ化する
    grouped = df.groupby('date')

    results = []

    
    
    # 各日付ごとに処理する
    for _, group in grouped:
        group = group.copy()

        # 新しく追加する div_point 列を作成
        div_point_cols = pd.DataFrame(
            {f'div_point{i}': np.zeros(len(group)) for i in range(-range_in, range_in+1)},
            index=group.index
        )

        # 一括で追加して、copy() で断片化を解消
        group = pd.concat([group, div_point_cols], axis=1).copy()
        # 新しい列をまとめて作成する
        new_cols = {f"close_div{i}": (group["Close"]-group["Close"].shift(i) ) / group["Close"] for i in range(1, 331)}
        group = pd.concat([group, pd.DataFrame(new_cols)], axis=1)

        for i in range(1, 331):
            col_name = f'close_div{i}'
            valid_mask = group[col_name].notna()
            point = np.round(group.loc[valid_mask, col_name] / 0.001).clip(-range_in, range_in).astype(int)
            # `point` を `valid_mask` のインデックスと紐付ける
            for idx, p in zip(group.index[valid_mask], point):
                div_point_col = f"div_point{p}"  # カラム名を生成
                
                # 特定の行 (`idx`) の `div_point{p}` カラムに値を加算
                group.at[idx, div_point_col] += 1 / (1+i)
        
        # 新しく追加する div_point_out 列を作成
        div_point_cols = pd.DataFrame(
            {f'div_point{i}_out': np.zeros(len(group)) for i in range(-range_out, range_out+1)},
            index=group.index
        )

        # 一括で追加して、copy() で断片化を解消
        group = pd.concat([group, div_point_cols], axis=1).copy()
        # 新しい列をまとめて作成する
        new_cols = {f"close_div{i}_out": (group["Close"]-group["Close"].shift(-i) ) / group["Close"] for i in range(1, 331)}
        group = pd.concat([group, pd.DataFrame(new_cols)], axis=1)

        for i in range(1, 331):
            col_name = f'close_div{i}_out'
            valid_mask = group[col_name].notna()
            point = np.round(group.loc[valid_mask, col_name] / 0.001).clip(-range_out, range_out).astype(int)
            # `point` を `valid_mask` のインデックスと紐付ける
            for idx, p in zip(group.index[valid_mask], point):
                div_point_col = f"div_point{p}_out"  # カラム名を生成
                
                # 特定の行 (`idx`) の `div_point{p}` カラムに値を加算
                group.at[idx, div_point_col] += 1 / (1+i)
        
        for i in range(1, 331):
            col_name = f'close_div{i}'
            group = group.drop(col_name, axis=1)
            col_name = f'close_div{i}_out'
            group = group.drop(col_name, axis=1)
        

        
        
        # 時間の条件でフィルタリング
        group_filtered = group[
            ((group["time"] >= pd.to_datetime("09:30").time()) & (group["time"] <= pd.to_datetime("11:00").time())) |
            ((group["time"] >= pd.to_datetime("13:00").time()) & (group["time"] <= pd.to_datetime("14:30").time()))
        ]
        results.append(group_filtered)


    # 縦方向に結合
    # datetimeをキーにマージ
    merged_df = pd.concat(results, axis=0).reset_index(drop=True)
    merged_df = merged_df.rename(columns={col: f"{col}_{codem}" for col in merged_df.columns if col != 'datetime'})

    results2.append(merged_df)


code_1 = listcode_stock[0]
if skip == 1:
    merged_df = pd.read_csv(path2+'predicted_output2_merged_df_a_all_0525.csv')#, encoding='shift-jis'
    merged_df[f'date_{code_1}'] = pd.to_datetime(merged_df[f'date_{code_1}'])
else:
    merged_df = reduce(lambda left, right: pd.merge(left, right, on='datetime', how='outer'), results2)
    for codem in listcode_stock:
        #merged_df = merged_df[merged_df[f'date_{codem}'] != ""]
        merged_df = merged_df.replace("", pd.NA).dropna(subset=[f'date_{codem}'])
    merged_df.to_csv(path2+'predicted_output2_merged_df_a_all_0525.csv', index=False)

merged_df = merged_df.fillna(0)
print("Predicted output saved to 'predicted_output.csv'")
print(merged_df)

days_pred = 1000
horizon = 1
# 学習データとテストデータに分割
# 最後から3日の日付を取得
unique_dates = merged_df[f'date_{code_1}'].drop_duplicates()

# 最後の3つの一意な日付を取得
#last_3_dates = unique_dates.nlargest(2)
last_3_dates = unique_dates.nsmallest(2)

# 最後から3日間の行を含むデータフレームを作成
test_df = merged_df[merged_df[f'date_{code_1}'].isin(last_3_dates)]

# 最後の3日以外の行を含むデータフレームを作成
train_df = merged_df[~merged_df[f'date_{code_1}'].isin(last_3_dates)]
print(train_df)

list_sel = []
for codem in listcode_stock:
    for i in range(-range_in,range_in+1):
        list_sel.append(f'div_point{i}_{codem}')
print(list_sel)
list_out = []
for codem in listcode_stock:
    for i in range(-range_out,range_out+1):
        list_out.append(f'div_point{i}_out_{codem}')
print(list_out)

test_df = test_df.fillna(0)

X = train_df[list_sel].values
y = train_df[list_out].values
xdf = pd.DataFrame(X, columns=list_sel)
xdf.to_csv(path2+'predicted_output_xdf.csv', index=False)


# テンソルに変換
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# データローダーの設定
batch_size = 64
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# モデルの初期化
input_size = len(list_sel)  # 入力パラメータの数
output_size = len(list_out)  # 出力パラメータの数
# 隠れ層のサイズをリストで指定
hidden_layers = [2*input_size, 2*input_size, 1*output_size]

model = DynamicNN(input_size, hidden_layers, output_size)
# ロス関数とオプティマイザ
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# トレーニングループ
num_epochs = 1000
best_loss = float('inf')  # 最小損失を追跡するための初期値
best_model_path = 'best_model.pth'

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, targets in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    epoch_loss = running_loss / len(dataloader)
    
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"Model saved with loss: {best_loss}")

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss}")

# 最小損失モデルのロード
model.load_state_dict(torch.load(best_model_path))
# モデルの保存
torch.save(model.state_dict(), path3)
print("Model saved to 'model.pth'")
# 新しいデータの予測
X = test_df[list_sel].values
new_data = torch.tensor(X, dtype=torch.float32)  # ダミー新規データ
model.eval()
with torch.no_grad():
    output = model(new_data)
    print(f"Predicted output: {output}")
# 出力結果をデータフレームに変換
test_df_out = test_df
output_df = pd.DataFrame(output.numpy(), columns=list_out)
test_df_out = test_df_out.reset_index(drop=True)  # 入力データのインデックスをリセット
output_df = output_df.reset_index(drop=True)  # 予測結果のインデックスをリセット
result_df = pd.concat([test_df_out, output_df], axis=1)

# 出力結果をCSVに保存
result_df.to_csv(path2+'predicted_output_0525.csv', index=False)
test_df_out.to_csv(path2+'predicted_output2_testdf.csv', index=False)
print("Predicted output saved to 'predicted_output.csv'")

# =============================================================================
# 予測精度の確認プロット機能を追加
# =============================================================================

def plot_prediction_accuracy(test_df, output_df, list_out, num_samples=3):
    """
    予測結果と実際の値を比較するプロット機能
    
    Parameters:
    - test_df: 実際の値を含むテストデータ
    - output_df: 予測結果のデータフレーム
    - list_out: 出力変数のリスト
    - num_samples: プロットするサンプル数
    """
    
    # 実際の値を取得
    actual_values = test_df[list_out].values
    predicted_values = output_df.values
    
    # 全体的な精度指標を計算
    mse = mean_squared_error(actual_values, predicted_values)
    mae = mean_absolute_error(actual_values, predicted_values)
    r2 = r2_score(actual_values, predicted_values)
    
    print(f"\n=== Prediction Accuracy Metrics ===")
    print(f"Mean Squared Error (MSE): {mse:.6f}")
    print(f"Mean Absolute Error (MAE): {mae:.6f}")
    print(f"R² Score: {r2:.6f}")
    
    # 特徴量を選択してプロット（全体が多すぎる場合は一部を選択）
    n_features_to_plot = min(6, len(list_out))  # 最大6個の特徴量をプロット
    selected_features = list_out[:n_features_to_plot]
    
    # サンプルを選択（ランダムまたは等間隔）
    if len(test_df) >= num_samples:
        sample_indices = np.linspace(0, len(test_df)-1, num_samples, dtype=int)
    else:
        sample_indices = range(len(test_df))
    
    # 1. 散布図プロット（実際値 vs 予測値）
    plt.figure(figsize=(15, 10))
    
    # 全体の散布図
    plt.subplot(2, 3, 1)
    plt.scatter(actual_values.flatten(), predicted_values.flatten(), alpha=0.6, s=20)
    plt.plot([actual_values.min(), actual_values.max()], 
             [actual_values.min(), actual_values.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Actual vs Predicted Values (All Data)')
    plt.grid(True, alpha=0.3)
    
    # 残差プロット
    plt.subplot(2, 3, 2)
    residuals = actual_values.flatten() - predicted_values.flatten()
    plt.scatter(predicted_values.flatten(), residuals, alpha=0.6, s=20)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals (Actual - Predicted)')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    
    # 特徴量別の予測精度
    for i, feature in enumerate(selected_features[:4]):
        plt.subplot(2, 3, i+3)
        feature_idx = list_out.index(feature)
        actual_feature = actual_values[:, feature_idx]
        predicted_feature = predicted_values[:, feature_idx]
        
        plt.scatter(actual_feature, predicted_feature, alpha=0.6, s=20)
        plt.plot([actual_feature.min(), actual_feature.max()], 
                 [actual_feature.min(), actual_feature.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'{feature[:20]}...')  # 長い場合は切り詰め
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path2 + 'prediction_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. サンプル別の時系列比較プロット
    plt.figure(figsize=(18, 12))
    
    for i, sample_idx in enumerate(sample_indices):
        plt.subplot(num_samples, 1, i+1)
        
        # 選択した特徴量について実際値と予測値をプロット
        feature_indices = range(min(10, len(selected_features)))  # 最大10個の特徴量
        x_positions = range(len(feature_indices))
        
        actual_sample = actual_values[sample_idx, feature_indices]
        predicted_sample = predicted_values[sample_idx, feature_indices]
        
        plt.plot(x_positions, actual_sample, 'o-', label='Actual Values', linewidth=2, markersize=6)
        plt.plot(x_positions, predicted_sample, 's-', label='Predicted Values', linewidth=2, markersize=6)
        
        plt.xlabel('Feature Index')
        plt.ylabel('Values')
        plt.title(f'Sample {sample_idx+1}: Actual vs Predicted Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # x軸のラベルを設定（特徴量名が長い場合は回転）
        if len(selected_features) <= 10:
            plt.xticks(x_positions, [f'{selected_features[j][:15]}...' for j in feature_indices], 
                      rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(path2 + 'prediction_sample_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. 誤差分布のヒストグラム
    plt.figure(figsize=(12, 8))
    
    # 絶対誤差の分布
    plt.subplot(2, 2, 1)
    absolute_errors = np.abs(residuals)
    plt.hist(absolute_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Absolute Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Absolute Errors')
    plt.grid(True, alpha=0.3)
    
    # 相対誤差の分布（0で割ることを避ける）
    plt.subplot(2, 2, 2)
    relative_errors = np.abs(residuals) / (np.abs(actual_values.flatten()) + 1e-8)
    plt.hist(relative_errors, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    plt.xlabel('Relative Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Relative Errors')
    plt.grid(True, alpha=0.3)
    
    # Q-Q plot（正規性の確認）
    plt.subplot(2, 2, 3)
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Q-Q Plot of Residuals (Normality Check)')
    plt.grid(True, alpha=0.3)
    
    # 特徴量別の誤差
    plt.subplot(2, 2, 4)
    feature_errors = np.mean(np.abs(actual_values - predicted_values), axis=0)
    top_error_indices = np.argsort(feature_errors)[-10:]  # 誤差の大きい上位10個
    
    plt.bar(range(len(top_error_indices)), feature_errors[top_error_indices])
    plt.xlabel('Feature Index')
    plt.ylabel('Mean Absolute Error')
    plt.title('Mean Absolute Error by Feature (Top 10)')
    plt.xticks(range(len(top_error_indices)), top_error_indices)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path2 + 'prediction_error_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. 詳細な統計情報を表示
    print(f"\n=== Detailed Statistics ===")
    print(f"Number of samples: {len(actual_values)}")
    print(f"Number of features: {len(list_out)}")
    print(f"Mean of residuals: {np.mean(residuals):.6f}")
    print(f"Standard deviation of residuals: {np.std(residuals):.6f}")
    print(f"Mean absolute error: {np.mean(absolute_errors):.6f}")
    print(f"Median absolute error: {np.median(absolute_errors):.6f}")
    print(f"Maximum absolute error: {np.max(absolute_errors):.6f}")
    print(f"Mean relative error: {np.mean(relative_errors):.6f}")

# 予測精度の確認プロットを実行
print("\nGenerating prediction accuracy plots...")
plot_prediction_accuracy(test_df, output_df, list_out, num_samples=3)
print("Plot generation completed! Image files have been saved.")