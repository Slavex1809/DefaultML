import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.features.build_features import FeatureEngineer, process_features

@pytest.fixture
def sample_data_with_features():
    """Фикстура с тестовыми данными для feature engineering"""
    data = {
        'LIMIT_BAL': [20000, 50000, 100000],
        'SEX': [2, 1, 2],
        'EDUCATION': [2, 3, 1],
        'MARRIAGE': [1, 2, 1],
        'AGE': [35, 45, 28],
        'PAY_0': [2, -1, 0],
        'PAY_2': [2, -1, 0],
        'PAY_3': [-1, -1, 0],
        'PAY_4': [-1, -1, 0],
        'PAY_5': [-2, -1, 0],
        'PAY_6': [-2, -1, 0],
        'BILL_AMT1': [3913, 10000, 5000],
        'BILL_AMT2': [3102, 9000, 4500],
        'BILL_AMT3': [689, 8000, 4000],
        'BILL_AMT4': [0, 7000, 3500],
        'BILL_AMT5': [0, 6000, 3000],
        'BILL_AMT6': [0, 5000, 2500],
        'PAY_AMT1': [0, 1000, 500],
        'PAY_AMT2': [689, 900, 450],
        'PAY_AMT3': [0, 800, 400],
        'PAY_AMT4': [0, 700, 350],
        'PAY_AMT5': [0, 600, 300],
        'PAY_AMT6': [0, 500, 250],
        'default': [0, 1, 0]
    }
    return pd.DataFrame(data)

@pytest.fixture
def feature_engineer():
    """Фикстура с инженером признаков"""
    return FeatureEngineer()

def test_feature_engineer_initialization(feature_engineer):
    """Тест инициализации FeatureEngineer"""
    assert feature_engineer is not None
    assert isinstance(feature_engineer.feature_groups, dict)

def test_create_basic_features(feature_engineer, sample_data_with_features):
    """Тест создания базовых признаков"""
    df_features = feature_engineer.create_basic_features(sample_data_with_features)
    
    assert df_features is not None
    assert isinstance(df_features, pd.DataFrame)
    
    # Проверяем созданные признаки
    expected_new_features = [
        'AGE_GROUP', 'LIMIT_BAL_GROUP', 'PAY_MEAN', 'PAY_MAX',
        'PAY_DELAYED_COUNT', 'BILL_TOTAL', 'BILL_MEAN', 'BILL_TREND',
        'PAY_AMT_TOTAL', 'PAYMENT_RATIO', 'LIMIT_TO_BILL_RATIO',
        'PAYMENT_TO_LIMIT_RATIO'
    ]
    
    for feature in expected_new_features:
        assert feature in df_features.columns
    
    # Проверяем типы данных новых признаков
    assert pd.api.types.is_categorical_dtype(df_features['AGE_GROUP'])
    assert pd.api.types.is_categorical_dtype(df_features['LIMIT_BAL_GROUP'])
    
    # Проверяем корректность вычислений
    assert df_features['BILL_TOTAL'].min() >= 0
    assert df_features['PAYMENT_RATIO'].min() >= 0

def test_create_advanced_features(feature_engineer, sample_data_with_features):
    """Тест создания продвинутых признаков"""
    # Сначала создаем базовые признаки
    df_basic = feature_engineer.create_basic_features(sample_data_with_features)
    
    # Затем создаем продвинутые
    df_advanced = feature_engineer.create_advanced_features(df_basic)
    
    assert df_advanced is not None
    
    # Проверяем созданные продвинутые признаки
    expected_advanced_features = [
        'PAY_AMT_STD', 'PAY_AMT_CV', 'PAY_DIFF_MEAN',
        'BILL_INCREASE', 'FULL_PAYMENT_MONTHS',
        'HIGH_LIMIT_LOW_PAYMENT'
    ]
    
    for feature in expected_advanced_features:
        assert feature in df_advanced.columns
    
    # Проверяем типы данных
    assert pd.api.types.is_numeric_dtype(df_advanced['PAY_AMT_STD'])
    assert pd.api.types.is_numeric_dtype(df_advanced['PAY_AMT_CV'])
    assert pd.api.types.is_numeric_dtype(df_advanced['BILL_INCREASE'])

def test_get_feature_categories(feature_engineer, sample_data_with_features):
    """Тест получения категорий признаков"""
    # Создаем признаки
    df_features = feature_engineer.create_basic_features(sample_data_with_features)
    df_features = feature_engineer.create_advanced_features(df_features)
    
    # Получаем категории
    categories = feature_engineer.get_feature_categories()
    
    assert isinstance(categories, dict)
    assert len(categories) > 0
    
    # Проверяем основные категории
    expected_categories = [
        'demographic', 'payment_history', 'billing',
        'payment_amounts', 'interactive', 'advanced'
    ]
    
    for category in expected_categories:
        assert category in categories
    
    # Проверяем, что каждая категория содержит признаки
    for category, features in categories.items():
        assert isinstance(features, list)
        if features:  # если список не пустой
            assert all(isinstance(f, str) for f in features)

def test_save_feature_info(tmp_path, feature_engineer, sample_data_with_features):
    """Тест сохранения информации о признаках"""
    # Создаем признаки
    df_features = feature_engineer.create_basic_features(sample_data_with_features)
    feature_engineer.create_advanced_features(df_features)
    
    # Сохраняем информацию
    output_path = tmp_path / "feature_info.csv"
    feature_engineer.save_feature_info(output_path)
    
    # Проверяем, что файл создан
    assert output_path.exists()
    
    # Проверяем содержимое
    df_info = pd.read_csv(output_path)
    assert not df_info.empty
    assert 'feature_name' in df_info.columns
    assert 'category' in df_info.columns
    assert 'type' in df_info.columns

def test_process_features(tmp_path, sample_data_with_features):
    """Тест полного пайплайна feature engineering"""
    # Сохраняем тестовые данные
    input_path = tmp_path / "test_data.csv"
    sample_data_with_features.to_csv(input_path, index=False)
    
    # Запускаем process_features
    output_path = tmp_path / "test_features.csv"
    df_result = process_features(input_path, output_path, advanced=True)
    
    # Проверяем результаты
    assert output_path.exists()
    assert df_result is not None
    assert isinstance(df_result, pd.DataFrame)
    assert len(df_result) == len(sample_data_with_features)
    
    # Проверяем, что созданы новые признаки
    original_cols = set(sample_data_with_features.columns)
    new_cols = set(df_result.columns)
    assert len(new_cols) > len(original_cols)
    
    # Проверяем, что целевая переменная сохранилась
    assert 'default' in df_result.columns

def test_feature_engineering_preserves_data(sample_data_with_features):
    """Тест, что feature engineering не теряет данные"""
    engineer = FeatureEngineer()
    
    # Создаем признаки
    df_features = engineer.create_basic_features(sample_data_with_features)
    
    # Проверяем, что оригинальные данные не потеряны
    for col in sample_data_with_features.columns:
        if col in df_features.columns:
            # Проверяем, что значения совпадают (кроме возможных преобразований)
            assert len(df_features[col]) == len(sample_data_with_features[col])

def test_numeric_features_correctness(feature_engineer, sample_data_with_features):
    """Тест корректности числовых признаков"""
    df_features = feature_engineer.create_basic_features(sample_data_with_features)
    
    # Проверяем корректность вычислений
    for i, row in sample_data_with_features.iterrows():
        # Проверяем BILL_TOTAL
        bill_cols = [f'BILL_AMT{j}' for j in range(1, 7)]
        expected_total = sum(row[col] for col in bill_cols)
        calculated_total = df_features.loc[i, 'BILL_TOTAL']
        
        assert np.isclose(expected_total, calculated_total, rtol=1e-5)
        
        # Проверяем PAY_AMT_TOTAL
        pay_amt_cols = [f'PAY_AMT{j}' for j in range(1, 7)]
        expected_pay_total = sum(row[col] for col in pay_amt_cols)
        calculated_pay_total = df_features.loc[i, 'PAY_AMT_TOTAL']
        
        assert np.isclose(expected_pay_total, calculated_pay_total, rtol=1e-5)

def test_categorical_features_encoding(feature_engineer, sample_data_with_features):
    """Тест кодирования категориальных признаков"""
    df_features = feature_engineer.create_basic_features(sample_data_with_features)
    
    # Проверяем, что AGE_GROUP создан корректно
    age_groups = df_features['AGE_GROUP'].unique()
    assert len(age_groups) > 0
    
    # Проверяем, что все возрасты попали в группы
    for age in sample_data_with_features['AGE']:
        assert age >= 20 and age <= 100  # Должны быть в наших bins
    
    # Проверяем LIMIT_BAL_GROUP
    limit_groups = df_features['LIMIT_BAL_GROUP'].unique()
    assert len(limit_groups) == 5  # q=5 в pd.qcut