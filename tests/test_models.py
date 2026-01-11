import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import joblib
from unittest.mock import Mock, patch, MagicMock

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.pipeline import create_model_pipeline, get_hyperparameter_grid
from src.models.train import ModelTrainer
from src.models.predict import ModelPredictor

@pytest.fixture
def sample_training_data():
    """Фикстура с данными для обучения"""
    np.random.seed(42)
    
    # Создаем синтетические данные
    n_samples = 100
    data = {
        'LIMIT_BAL': np.random.randint(10000, 500000, n_samples),
        'SEX': np.random.choice([1, 2], n_samples),
        'EDUCATION': np.random.choice([0, 1, 2, 3, 4, 5, 6], n_samples),
        'MARRIAGE': np.random.choice([0, 1, 2, 3], n_samples),
        'AGE': np.random.randint(21, 70, n_samples),
        'PAY_0': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'PAY_2': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'PAY_3': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'PAY_4': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'PAY_5': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'PAY_6': np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples),
        'BILL_AMT1': np.random.randint(0, 200000, n_samples),
        'BILL_AMT2': np.random.randint(0, 200000, n_samples),
        'BILL_AMT3': np.random.randint(0, 200000, n_samples),
        'BILL_AMT4': np.random.randint(0, 200000, n_samples),
        'BILL_AMT5': np.random.randint(0, 200000, n_samples),
        'BILL_AMT6': np.random.randint(0, 200000, n_samples),
        'PAY_AMT1': np.random.randint(0, 50000, n_samples),
        'PAY_AMT2': np.random.randint(0, 50000, n_samples),
        'PAY_AMT3': np.random.randint(0, 50000, n_samples),
        'PAY_AMT4': np.random.randint(0, 50000, n_samples),
        'PAY_AMT5': np.random.randint(0, 50000, n_samples),
        'PAY_AMT6': np.random.randint(0, 50000, n_samples),
    }
    
    # Создаем целевую переменную (несбалансированную, как в реальных данных)
    default_proba = 0.22  # примерно 22% дефолтов
    data['default'] = np.random.binomial(1, default_proba, n_samples)
    
    return pd.DataFrame(data)

@pytest.fixture
def sample_prediction_data():
    """Фикстура с данными для предсказания"""
    data = {
        'LIMIT_BAL': [20000, 50000],
        'SEX': [2, 1],
        'EDUCATION': [2, 3],
        'MARRIAGE': [1, 2],
        'AGE': [35, 45],
        'PAY_0': [2, -1],
        'PAY_2': [2, -1],
        'PAY_3': [-1, -1],
        'PAY_4': [-1, -1],
        'PAY_5': [-2, -1],
        'PAY_6': [-2, -1],
        'BILL_AMT1': [3913, 10000],
        'BILL_AMT2': [3102, 9000],
        'BILL_AMT3': [689, 8000],
        'BILL_AMT4': [0, 7000],
        'BILL_AMT5': [0, 6000],
        'BILL_AMT6': [0, 5000],
        'PAY_AMT1': [0, 1000],
        'PAY_AMT2': [689, 900],
        'PAY_AMT3': [0, 800],
        'PAY_AMT4': [0, 700],
        'PAY_AMT5': [0, 600],
        'PAY_AMT6': [0, 500]
    }
    return pd.DataFrame(data)

def test_create_pipeline():
    """Тест создания пайплайна"""
    # Тестируем разные типы моделей
    model_types = ['gradient_boosting', 'random_forest', 'logistic_regression']
    
    for model_type in model_types:
        pipeline = create_model_pipeline(model_type=model_type)
        
        assert pipeline is not None
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')
        assert hasattr(pipeline, 'predict_proba')
        
        # Проверяем структуру пайплайна
        assert 'preprocessor' in pipeline.named_steps
        assert 'feature_selection' in pipeline.named_steps
        assert 'classifier' in pipeline.named_steps

def test_pipeline_fit_predict(sample_training_data):
    """Тест обучения и предсказания пайплайна"""
    # Создаем пайплайн
    pipeline = create_model_pipeline(model_type='logistic_regression')
    
    # Разделяем данные
    X = sample_training_data.drop('default', axis=1)
    y = sample_training_data['default']
    
    # Обучаем
    pipeline.fit(X, y)
    
    # Предсказываем
    predictions = pipeline.predict(X.head(10))
    probabilities = pipeline.predict_proba(X.head(10))
    
    assert predictions is not None
    assert probabilities is not None
    assert len(predictions) == 10
    assert probabilities.shape == (10, 2)  # 2 класса
    
    # Проверяем, что вероятности суммируются в 1
    assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)

def test_get_hyperparameter_grid():
    """Тест получения сетки гиперпараметров"""
    model_types = ['gradient_boosting', 'random_forest', 'logistic_regression']
    
    for model_type in model_types:
        param_grid = get_hyperparameter_grid(model_type)
        
        assert isinstance(param_grid, dict)
        assert len(param_grid) > 0
        
        # Проверяем, что ключи корректны
        for key in param_grid.keys():
            assert key.startswith('classifier__') or key.startswith('feature_selection__')

def test_model_trainer_initialization():
    """Тест инициализации ModelTrainer"""
    trainer = ModelTrainer(experiment_name="test_experiment")
    
    assert trainer is not None
    assert trainer.experiment_name == "test_experiment"

def test_model_predictor_initialization():
    """Тест инициализации ModelPredictor"""
    # Создаем mock модель
    mock_model = Mock()
    mock_model.predict.return_value = np.array([0, 1])
    mock_model.predict_proba.return_value = np.array([[0.7, 0.3], [0.2, 0.8]])
    
    predictor = ModelPredictor(model=mock_model)
    
    assert predictor is not None
    assert predictor.model_loaded is True
    assert predictor.model == mock_model

@patch('src.models.train.mlflow')
def test_model_trainer_train(mock_mlflow, sample_training_data, tmp_path):
    """Тест обучения модели с моком MLflow"""
    # Настраиваем мок MLflow
    mock_mlflow.start_run.return_value.__enter__.return_value.info.run_id = "test_run_id"
    
    # Создаем временный файл с данными
    data_path = tmp_path / "train.csv"
    sample_training_data.to_csv(data_path, index=False)
    
    # Создаем trainer
    trainer = ModelTrainer(experiment_name="test_experiment")
    
    # Заменяем mlflow.set_tracking_uri чтобы избежать создания директории
    mock_mlflow.set_tracking_uri = Mock()
    mock_mlflow.set_experiment = Mock()
    mock_mlflow.log_param = Mock()
    mock_mlflow.log_metric = Mock()
    mock_mlflow.log_artifact = Mock()
    mock_mlflow.sklearn.log_model = Mock()
    
    # Запускаем обучение
    result = trainer.train(
        model_type='logistic_regression',
        data_path=data_path,
        use_grid_search=False
    )
    
    assert result is not None
    assert 'run_id' in result
    assert 'metrics' in result
    assert 'model_path' in result
    
    # Проверяем, что метрики были рассчитаны
    metrics = result['metrics']
    assert 'roc_auc' in metrics
    assert 'f1' in metrics
    assert 'accuracy' in metrics

def test_model_predictor_predict(sample_prediction_data):
    """Тест предсказаний ModelPredictor"""
    # Создаем mock модель
    mock_model = Mock()
    mock_model.predict.return_value = np.array([0, 1])
    mock_model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])
    
    predictor = ModelPredictor(model=mock_model)
    
    # Выполняем предсказания
    predictions, probabilities = predictor.predict(sample_prediction_data)
    
    assert predictions is not None
    assert probabilities is not None
    assert len(predictions) == 2
    assert len(probabilities) == 2
    
    # Проверяем, что модель была вызвана
    mock_model.predict.assert_called_once()
    mock_model.predict_proba.assert_called_once()

def test_model_predictor_validate_input(sample_prediction_data):
    """Тест валидации входных данных"""
    predictor = ModelPredictor(model=Mock())
    
    # Валидируем корректные данные
    is_valid = predictor.validate_input(sample_prediction_data)
    assert is_valid is True
    
    # Тестируем с отсутствующей колонкой
    invalid_data = sample_prediction_data.drop('LIMIT_BAL', axis=1)
    is_valid = predictor.validate_input(invalid_data)
    assert is_valid is False
    
    # Тестируем с некорректным типом данных
    invalid_data = sample_prediction_data.copy()
    invalid_data['LIMIT_BAL'] = 'not_a_number'
    is_valid = predictor.validate_input(invalid_data)
    assert is_valid is False

def test_model_predictor_single_prediction():
    """Тест одиночного предсказания"""
    # Создаем mock модель
    mock_model = Mock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])
    
    predictor = ModelPredictor(model=mock_model)
    
    # Тестовые признаки
    test_features = {
        'LIMIT_BAL': 20000,
        'SEX': 2,
        'EDUCATION': 2,
        'MARRIAGE': 1,
        'AGE': 35,
        'PAY_0': 2,
        'PAY_2': 2,
        'PAY_3': -1,
        'PAY_4': -1,
        'PAY_5': -2,
        'PAY_6': -2,
        'BILL_AMT1': 3913,
        'BILL_AMT2': 3102,
        'BILL_AMT3': 689,
        'BILL_AMT4': 0,
        'BILL_AMT5': 0,
        'BILL_AMT6': 0,
        'PAY_AMT1': 0,
        'PAY_AMT2': 689,
        'PAY_AMT3': 0,
        'PAY_AMT4': 0,
        'PAY_AMT5': 0,
        'PAY_AMT6': 0
    }
    
    prediction, probability = predictor.predict_single(test_features)
    
    assert prediction == 1
    assert probability == 0.8
    assert isinstance(prediction, int)
    assert isinstance(probability, float)

def test_model_predictor_get_stats():
    """Тест получения статистики предсказаний"""
    predictor = ModelPredictor(model=Mock())
    predictor.prediction_count = 10
    predictor.metadata = {'model_type': 'test', 'version': '1.0'}
    
    stats = predictor.get_prediction_stats()
    
    assert stats['total_predictions'] == 10
    assert stats['model_loaded'] is False  # потому что mock модель
    assert 'metadata' in stats

@patch('src.models.predict.joblib')
@patch('src.models.predict.Path')
def test_load_latest_model(mock_path, mock_joblib, tmp_path):
    """Тест загрузки последней модели"""
    # Настраиваем моки
    mock_model = Mock()
    mock_joblib.load.return_value = mock_model
    
    # Создаем временные файлы моделей
    mock_model_file = Mock()
    mock_model_file.stat.return_value.st_mtime = 1000
    mock_model_file.stem = "model_12345"
    
    mock_models_dir = Mock()
    mock_models_dir.glob.return_value = [mock_model_file]
    mock_models_dir.exists.return_value = True
    
    mock_path.return_value = mock_models_dir
    
    # Мокаем open для метаданных
    mock_metadata_file = Mock()
    mock_metadata_file.exists.return_value = True
    
    mock_models_dir.__truediv__.return_value = mock_metadata_file
    
    with patch('builtins.open', create=True) as mock_open:
        mock_file = MagicMock()
        mock_file.__enter__.return_value.read.return_value = '{"model_type": "test"}'
        mock_open.return_value = mock_file
        
        # Загружаем модель
        predictor = ModelPredictor.load_latest_model()
        
        assert predictor is not None
        assert predictor.model_loaded is True
        assert predictor.metadata == {"model_type": "test"}

def test_pipeline_with_custom_features():
    """Тест пайплайна с кастомными признаками"""
    numeric_features = ['LIMIT_BAL', 'AGE']
    categorical_features = ['SEX', 'EDUCATION']
    
    pipeline = create_model_pipeline(
        model_type='gradient_boosting',
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_estimators=50,
        learning_rate=0.05
    )
    
    assert pipeline is not None
    
    # Проверяем параметры
    classifier = pipeline.named_steps['classifier']
    assert classifier.n_estimators == 50
    assert classifier.learning_rate == 0.05

def test_error_handling():
    """Тест обработки ошибок"""
    # Тест с неизвестным типом модели
    with pytest.raises(ValueError, match="Неизвестный тип модели"):
        create_model_pipeline(model_type='unknown_model')
    
    # Тест с пустыми данными
    predictor = ModelPredictor(model=Mock())
    empty_df = pd.DataFrame()
    
    with pytest.raises(ValueError, match="Данные пусты"):
        predictor.predict(empty_df)
    
    # Тест предсказания без модели
    empty_predictor = ModelPredictor()
    
    with pytest.raises(ValueError, match="Модель не загружена"):
        empty_predictor.predict(pd.DataFrame({'test': [1, 2, 3]}))