import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Добавляем src в путь для импортов
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.make_dataset import DataProcessor
from src.data.validation import DataValidator
import great_expectations as gx

@pytest.fixture
def sample_data():
    """Фикстура с тестовыми данными"""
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
def data_processor():
    """Фикстура с процессором данных"""
    return DataProcessor()

def test_data_processor_initialization(data_processor):
    """Тест инициализации DataProcessor"""
    assert data_processor is not None
    assert data_processor.data_url is not None

def test_clean_data(data_processor, sample_data):
    """Тест очистки данных"""
    cleaned_data = data_processor.clean_data(sample_data.copy())
    
    assert cleaned_data is not None
    assert isinstance(cleaned_data, pd.DataFrame)
    assert 'default' in cleaned_data.columns
    assert len(cleaned_data) == len(sample_data)
    
    # Проверяем отсутствие пропусков в ключевых колонках
    assert cleaned_data['LIMIT_BAL'].isnull().sum() == 0
    assert cleaned_data['default'].isnull().sum() == 0

def test_split_data(data_processor, sample_data):
    """Тест разделения данных"""
    train_df, test_df = data_processor.split_data(sample_data, test_size=0.33)
    
    assert len(train_df) > 0
    assert len(test_df) > 0
    assert len(train_df) + len(test_df) == len(sample_data)
    
    # Проверяем наличие целевой переменной
    assert 'default' in train_df.columns
    assert 'default' in test_df.columns

def test_create_expectation_suite():
    """Тест создания expectation suite"""
    context = gx.get_context(mode="ephemeral")
    validator = DataValidator(context)
    
    suite = validator.create_expectation_suite("test_suite")
    
    assert suite is not None
    assert suite.expectation_suite_name == "test_suite"
    assert len(suite.expectations) > 0

def test_validate_data(sample_data):
    """Тест валидации данных"""
    context = gx.get_context(mode="ephemeral")
    validator = DataValidator(context)
    
    # Создаем suite
    validator.create_expectation_suite("test_suite")
    
    # Валидируем данные
    results = validator.validate_dataframe(sample_data, context)
    
    assert 'success' in results
    assert 'statistics' in results
    assert isinstance(results['success'], bool)

def test_validation_with_invalid_data():
    """Тест валидации с невалидными данными"""
    context = gx.get_context(mode="ephemeral")
    validator = DataValidator(context)
    
    # Создаем suite
    validator.create_expectation_suite("test_suite")
    
    # Создаем невалидные данные
    invalid_data = pd.DataFrame({
        'LIMIT_BAL': [-1000],  # Отрицательный лимит
        'AGE': [150],  # Нереальный возраст
        'default': [5]  # Невалидное значение
    })
    
    results = validator.validate_dataframe(invalid_data, context)
    
    # Ожидаем, что валидация не пройдет
    assert results['success'] is False

def test_save_validation_results(tmp_path, sample_data):
    """Тест сохранения результатов валидации"""
    context = gx.get_context(mode="ephemeral")
    validator = DataValidator(context)
    
    # Создаем suite
    validator.create_expectation_suite("test_suite")
    
    # Валидируем данные
    results = validator.validate_dataframe(sample_data, context)
    
    # Сохраняем результаты
    output_path = tmp_path / "validation_report.json"
    validator.save_validation_report(results, output_path.parent)
    
    # Проверяем, что файл создан
    assert output_path.exists()
    
    # Проверяем содержимое
    import json
    with open(output_path, 'r') as f:
        saved_results = json.load(f)
    
    assert saved_results['success'] == results['success']

def test_data_types(sample_data):
    """Тест типов данных"""
    # Проверяем числовые колонки
    numeric_cols = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1']
    for col in numeric_cols:
        assert pd.api.types.is_numeric_dtype(sample_data[col])
    
    # Проверяем категориальные колонки
    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    for col in categorical_cols:
        assert pd.api.types.is_numeric_dtype(sample_data[col])

def test_missing_values(sample_data):
    """Тест отсутствия пропусков в тестовых данных"""
    # В тестовых данных не должно быть пропусков
    assert sample_data.isnull().sum().sum() == 0

def test_target_distribution(sample_data):
    """Тест распределения целевой переменной"""
    target_counts = sample_data['default'].value_counts()
    
    assert len(target_counts) > 0  # Должны быть оба класса
    assert 0 in target_counts.index  # Класс 0 должен присутствовать
    assert 1 in target_counts.index  # Класс 1 должен присутствовать