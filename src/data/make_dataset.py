import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Создание синтетических тренировочных и тестовых данных"""
    
    np.random.seed(42)
    n_samples = 3000
    
    # Генерируем данные похожие на кредитный скоринг
    data = {
        'LIMIT_BAL': np.random.lognormal(10.5, 0.8, n_samples).astype(int),
        'SEX': np.random.choice([1, 2], n_samples, p=[0.4, 0.6]),
        'EDUCATION': np.random.choice([1, 2, 3, 4], n_samples, p=[0.1, 0.5, 0.3, 0.1]),
        'MARRIAGE': np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.4, 0.1]),
        'AGE': np.random.randint(21, 70, n_samples),
        'PAY_0': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'PAY_2': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'PAY_3': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'PAY_4': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'PAY_5': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'PAY_6': np.random.choice([-2, -1, 0, 1, 2], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
    }
    
    # Генерируем суммы счетов (коррелируют с лимитом)
    limit_bal = data['LIMIT_BAL']
    for i in range(1, 7):
        data[f'BILL_AMT{i}'] = (limit_bal * np.random.uniform(0.1, 0.9, n_samples)).astype(int)
    
    # Генерируем суммы платежей (обычно меньше счетов)
    for i in range(1, 7):
        bill_amt = data[f'BILL_AMT{i}']
        data[f'PAY_AMT{i}'] = (bill_amt * np.random.uniform(0.3, 1.2, n_samples)).astype(int)
    
    # Генерируем целевую переменную (дефолт)
    # Вероятность дефолта зависит от нескольких факторов
    pay_mean = np.mean([data[f'PAY_{i}'] for i in [0, 2, 3, 4, 5, 6]], axis=0)
    limit_ratio = data['LIMIT_BAL'] / np.max(data['LIMIT_BAL'])
    
    # Базовая вероятность + рисковые факторы
    base_prob = 0.2  # 20% базовый уровень дефолта
    risk_factor = 0.3 * (pay_mean > 0) + 0.2 * (limit_ratio > 0.8)
    default_prob = np.clip(base_prob + risk_factor, 0, 1)
    
    data['default'] = np.random.binomial(1, default_prob)
    
    # Создаем DataFrame
    df = pd.DataFrame(data)
    
    # Разделяем на train/test
    train_size = int(0.8 * len(df))
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    return train_df, test_df

def save_data():
    """Сохранение данных"""
    train_df, test_df = create_sample_data()
    
    # Создаем директории
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    # Сохраняем
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    
    logger.info(f"Тренировочные данные: {len(train_df)} записей")
    logger.info(f"Тестовые данные: {len(test_df)} записей")
    logger.info(f"Распределение дефолтов в train: {train_df['default'].mean():.2%}")
    logger.info(f"Распределение дефолтов в test: {test_df['default'].mean():.2%}")
    
    return train_df, test_df

if __name__ == "__main__":
    print("Создание синтетических данных для кредитного скоринга...")
    train_df, test_df = save_data()
    print("✅ Данные успешно созданы и сохранены!")
    print(f"   Train: data/processed/train.csv ({len(train_df)} записей)")
    print(f"   Test: data/processed/test.csv ({len(test_df)} записей)")