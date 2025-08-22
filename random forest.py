import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 加载数据
data = pd.read_csv('data.csv')

# 数据预处理
print("原始数据行数:", len(data))

# 定义特征列
numeric_features = ['船舶载重(t)', '船舶吃水(m)', '船舶总长度(m)', '船龄',
                    '航行距离(nm)', '航行时间(hrs)', '平均速度(kts)',
                    '轻油MDO/MGO(mt)']
categorical_features = ['船舶类型','报告类型']

# 预处理管道
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 目标变量
y = data['重油IFO(mt)']
X = data[numeric_features + categorical_features]

# 分割数据集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# 模型评估函数
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{model_name} 模型评估结果:")
    print(f"MSE: {mse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")

    # 计算平均百分比误差
    ape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    print(f"平均百分比误差: {ape:.2f}%")

    return y_pred


# ==================== XGBoost 模型 ====================
print("\n训练XGBoost模型...")
xgb_model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.05,
        random_state=42,
        objective='reg:squarederror',
        n_jobs=-1
    ))
])

xgb_model.fit(X_train, y_train)

print("\n=== XGBoost 模型评估 ===")
xgb_pred = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

# ==================== 随机森林 模型 ====================
print("\n训练随机森林模型...")
rf_model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
        min_samples_split=5,
        min_samples_leaf=2
    ))
])

rf_model.fit(X_train, y_train)

print("\n=== 随机森林 模型评估 ===")
rf_pred = evaluate_model(rf_model, X_test, y_test, "随机森林")

# 特征重要性分析
print("\n=== 特征重要性分析 ===")

# 获取特征名称
numeric_feature_names = numeric_features
categorical_feature_names = list(
    rf_model.named_steps['preprocessor']
    .named_transformers_['cat']
    .get_feature_names_out(categorical_features)
)
all_feature_names = numeric_feature_names + categorical_feature_names

# XGBoost特征重要性
print("\nXGBoost特征重要性:")
xgb_importances = xgb_model.named_steps['regressor'].feature_importances_
for name, importance in sorted(zip(all_feature_names, xgb_importances),
                               key=lambda x: x[1], reverse=True):
    print(f"{name}: {importance:.4f}")1

# 随机森林特征重要性
print("\n随机森林特征重要性:")
rf_importances = rf_model.named_steps['regressor'].feature_importances_
for name, importance in sorted(zip(all_feature_names, rf_importances),
                               key=lambda x: x[1], reverse=True):
    print(f"{name}: {importance:.4f}")

# 保存最佳模型
if r2_score(y_test, xgb_pred) > r2_score(y_test, rf_pred):
    print("\n最佳模型: XGBoost")
    best_model = xgb_model
else:
    print("\n最佳模型: 随机森林")
    best_model = rf_model

for i in range(10):
    sample = X_test.iloc[i:i+1] 
    prediction = xgb_model.predict(sample)
    actual = y_test.iloc[i]
    print(f"样本 {i}:")
    print(f"预测值: {prediction[0]:.4f}")
    print(f"实际值: {actual:.4f}")
    print(f"差值: {abs(prediction[0] - actual):.4f}\n")

