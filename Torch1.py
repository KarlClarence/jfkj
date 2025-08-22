import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from torch.utils.data import Dataset, DataLoader

# ==================== 1. 数据加载与预处理 ====================
# 假设 data.csv 已经上传，可以直接读取
data = pd.read_csv('data.csv')
data = data[data['报告类型'] == 'NOON']
# 定义特征和目标变量
numeric_features = ['船舶载重(t)', '船舶吃水(m)', '船舶总长度(m)', '船龄',
                    '航行距离(nm)', '航行时间(hrs)',
                    '轻油MDO/MGO(mt)']
categorical_features = ['船舶类型']
target_feature = '重油IFO(mt)'


# 删除包含缺失值的行，或者进行插补
data.dropna(subset=numeric_features + categorical_features + [target_feature], inplace=True)

# 分割特征和目标变量
X = data[numeric_features + categorical_features]
y = data[target_feature]

# 训练集和测试集分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 数值特征标准化
scaler = StandardScaler()
X_train_numeric = scaler.fit_transform(X_train[numeric_features])
X_test_numeric = scaler.transform(X_test[numeric_features])

# 类别特征独热编码
encoder = OneHotEncoder(handle_unknown='ignore')
X_train_categorical = encoder.fit_transform(X_train[categorical_features]).toarray()
X_test_categorical = encoder.transform(X_test[categorical_features]).toarray()

# 合并处理后的特征
X_train_processed = np.hstack((X_train_numeric, X_train_categorical))
X_test_processed = np.hstack((X_test_numeric, X_test_categorical))

# ==================== 2. PyTorch Dataset 和 DataLoader ====================
class CustomDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets.values, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

train_dataset = CustomDataset(X_train_processed, y_train)
test_dataset = CustomDataset(X_test_processed, y_test)

batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ==================== 3. 神经网络模型构建 ====================
# 检查是否有可用的CUDA设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备是: {device}")

# 输入特征维度
input_dim = X_train_processed.shape[1]

class FuelConsumptionPredictor(nn.Module):
    def __init__(self, input_dim):
        super(FuelConsumptionPredictor, self).__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.output_layer = nn.Linear(64, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.output_layer(x)
        return x

model = FuelConsumptionPredictor(input_dim).to(device)

# ==================== 4. 模型训练 ====================
epochs = 100
learning_rate = 0.001
criterion = nn.MSELoss()  # 回归问题使用均方误差
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

print("开始训练...")
for epoch in range(epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 打印训练进度
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

print("训练完成！")

# ==================== 5. 模型评估与预测 ====================
model.eval()  # 设置模型为评估模式
test_loss = 0
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        test_loss += loss.item()

avg_test_loss = test_loss / len(test_loader)
print(f"测试集上的平均均方误差 (MSE): {avg_test_loss:.4f}")

# 假设要对一些新的数据进行预测
# 注意：新数据也需要进行与训练数据相同的预处理
# new_data_df = pd.DataFrame(...)
# new_data_processed = scaler.transform(new_data_df[numeric_features])
# new_data_categorical = encoder.transform(new_data_df[categorical_features]).toarray()
# new_data_combined = np.hstack((new_data_processed, new_data_categorical))
# new_data_tensor = torch.tensor(new_data_combined, dtype=torch.float32).to(device)
# with torch.no_grad():
#     predictions = model(new_data_tensor)
#     print("预测结果:", predictions.cpu().numpy())
print("\n--- 测试集上20个预测结果与真实结果的对比 ---")
model.eval()  # 再次确保模型处于评估模式
with torch.no_grad():
    # 获取测试集数据
    test_inputs = torch.tensor(X_test_processed, dtype=torch.float32).to(device)
    test_targets = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    # 预测整个测试集
    predictions = model(test_inputs).cpu().numpy().flatten()
    actuals = test_targets.cpu().numpy().flatten()

    # 计算差值
    differences = predictions - actuals

    # 输出前20个样本的结果
    num_samples_to_show = 20
    print(f"{'预测值':<15}{'真实值':<15}{'差值':<15}")
    print("-" * 45)
    for i in range(min(num_samples_to_show, len(predictions))):
        print(f"{predictions[i]:<15.4f}{actuals[i]:<15.4f}{differences[i]:<15.4f}")
# ==================== 模型评估与R²计算 ====================
model.eval()

all_predictions = []
all_actuals = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        
        all_predictions.extend(outputs.cpu().numpy().flatten())
        all_actuals.extend(targets.cpu().numpy().flatten())

# 转换为numpy数组
predictions_array = np.array(all_predictions)
actuals_array = np.array(all_actuals)

# 计算R²分数
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

r2 = r2_score(actuals_array, predictions_array)
mse = mean_squared_error(actuals_array, predictions_array)
mae = mean_absolute_error(actuals_array, predictions_array)
rmse = np.sqrt(mse)

print(f"R²分数: {r2:.4f}")
print(f"均方误差 (MSE): {mse:.4f}")
print(f"均方根误差 (RMSE): {rmse:.4f}")
print(f"平均绝对误差 (MAE): {mae:.4f}")

# 计算调整后的R²
n = len(actuals_array)  # 样本数量
p = input_dim  # 特征数量
adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f"调整后的R²: {adjusted_r2:.4f}")