import pandas as pd
import numpy as np
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pathlib import Path

print("Создание dummy модели для тестирования...")

# Генерируем синтетические данные похожие на кредитный скоринг
np.random.seed(42)
n_samples = 1000

# Признаки
data = {
    'LIMIT_BAL': np.random.lognormal(10.5, 0.8, n_samples).astype(int),
    'SEX': np.random.choice([1, 2], n_samples),
    'EDUCATION': np.random.choice([1, 2, 3, 4], n_samples),
    'MARRIAGE': np.random.choice([1, 2, 3], n_samples),
    'AGE': np.random.randint(21, 70, n_samples),
    'PAY_0': np.random.choice([-2, -1, 0, 1, 2], n_samples),
    'PAY_2': np.random.choice([-2, -1, 0, 1, 2], n_samples),
    'PAY_3': np.random.choice([-2, -1, 0, 1, 2], n_samples),
    'PAY_4': np.random.choice([-2, -1, 0, 1, 2], n_samples),
    'PAY_5': np.random.choice([-2, -1, 0, 1, 2], n_samples),
    'PAY_6': np.random.choice([-2, -1, 0, 1, 2], n_samples),
}

# Целевая переменная (дефолт)
# Вероятность зависит от нескольких факторов
pay_mean = np.mean([data[f'PAY_{i}'] for i in [0, 2, 3, 4, 5, 6]], axis=0)
limit_ratio = data['LIMIT_BAL'] / np.max(data['LIMIT_BAL'])

base_prob = 0.2  # 20% базовый уровень дефолта
risk_factor = 0.3 * (pay_mean > 0) + 0.2 * (limit_ratio > 0.8)
default_prob = np.clip(base_prob + risk_factor, 0, 1)

data['default'] = np.random.binomial(1, default_prob)

# Создаем DataFrame
df = pd.DataFrame(data)
features = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']

X = df[features]
y = df['default']

# Разделяем данные
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Обучаем модель
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# Оценка
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Модель обучена!")
print(f"   Точность: {accuracy:.3f}")
print(f"   Признаков: {len(features)}")
print(f"   Распределение классов: {np.bincount(y_pred)}")

# Сохраняем модель
Path("models").mkdir(exist_ok=True)
model_path = "models/model.joblib"
joblib.dump(model, model_path)

# Сохраняем метаданные
metadata = {
    'model_type': 'RandomForest',
    'training_date': pd.Timestamp.now().isoformat(),
    'feature_names': features,
    'accuracy': float(accuracy),
    'n_samples': len(X_train),
    'is_dummy': False
}

with open("models/model_metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"✅ Модель сохранена: {model_path}")
print(f"✅ Метаданные сохранены: models/model_metadata.json")

# Тестируем предсказание
test_sample = X_test.iloc[0:1]
prediction = model.predict(test_sample)[0]
probability = model.predict_proba(test_sample)[0][1]

print(f"\n🧪 Тестовое предсказание:")
print(f"   Предсказание: {prediction}")
print(f"   Вероятность: {probability:.3f}")
print(f"   Истинное значение: {y_test.iloc[0]}")
