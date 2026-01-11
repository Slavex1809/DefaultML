import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.api.app import app
from src.api.schemas import PredictionInput

@pytest.fixture
def client():
    """Фикстура для тестового клиента"""
    return TestClient(app)

@pytest.fixture
def sample_prediction_input():
    """Фикстура с тестовыми входными данными"""
    return {
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }

@pytest.fixture
def mock_model_predictor():
    """Фикстура с моком ModelPredictor"""
    mock_predictor = Mock()
    mock_predictor.model_loaded = True
    mock_predictor.metadata = {'model_version': '1.0.0'}
    mock_predictor.predict.return_value = (
        np.array([0]),
        np.array([0.15])
    )
    return mock_predictor

def test_root_endpoint(client):
    """Тест корневого эндпоинта"""
    response = client.get("/")
    
    assert response.status_code == 200
    data = response.json()
    
    assert "message" in data
    assert "version" in data
    assert data["message"] == "Credit Default Prediction API"
    assert "/docs" in data["docs"]
    assert "/health" in data["health"]

@patch('src.api.app.model_predictor')
def test_health_check(mock_model_predictor, client):
    """Тест эндпоинта проверки здоровья"""
    mock_model_predictor.model_loaded = True
    mock_model_predictor.metadata = {'model_version': '1.0.0'}
    
    response = client.get("/health")
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["api_version"] == "1.0.0"
    assert "timestamp" in data

@patch('src.api.app.model_predictor')
def test_health_check_no_model(mock_model_predictor, client):
    """Тест эндпоинта проверки здоровья без модели"""
    mock_model_predictor.model_loaded = False
    
    response = client.get("/health")
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["status"] == "degraded"
    assert data["model_loaded"] is False

@patch('src.api.app.model_predictor')
def test_model_info(mock_model_predictor, client):
    """Тест эндпоинта информации о модели"""
    mock_model_predictor.model_loaded = True
    mock_model_predictor.metadata = {
        'model_type': 'GradientBoosting',
        'timestamp': '2024-01-15T10:30:00',
        'metrics': {'roc_auc': 0.78, 'f1': 0.65},
        'feature_count': 23
    }
    
    response = client.get("/model/info")
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["model_name"] == "CreditDefaultModel"
    assert data["model_type"] == "GradientBoosting"
    assert "metrics" in data
    assert data["feature_count"] == 23

@patch('src.api.app.model_predictor')
def test_model_info_no_model(mock_model_predictor, client):
    """Тест эндпоинта информации о модели без модели"""
    mock_model_predictor.model_loaded = False
    
    response = client.get("/model/info")
    
    assert response.status_code == 503
    data = response.json()
    assert "detail" in data
    assert data["detail"] == "Модель не загружена"

@patch('src.api.app.model_predictor')
def test_predict_endpoint(mock_model_predictor, client, sample_prediction_input):
    """Тест эндпоинта предсказания"""
    mock_model_predictor.model_loaded = True
    mock_model_predictor.metadata = {'model_version': '1.0.0'}
    mock_model_predictor.predict.return_value = (
        np.array([0]),
        np.array([0.15])
    )
    
    response = client.post("/predict", json=sample_prediction_input)
    
    assert response.status_code == 200
    data = response.json()
    
    assert "prediction" in data
    assert "probability" in data
    assert "prediction_time" in data
    assert "model_version" in data
    
    assert data["prediction"] == 0
    assert data["probability"] == 0.15
    assert data["model_version"] == "1.0.0"

@patch('src.api.app.model_predictor')
def test_predict_endpoint_no_model(mock_model_predictor, client, sample_prediction_input):
    """Тест эндпоинта предсказания без модели"""
    mock_model_predictor.model_loaded = False
    
    response = client.post("/predict", json=sample_prediction_input)
    
    assert response.status_code == 503
    data = response.json()
    assert "detail" in data
    assert data["detail"] == "Модель не загружена"

@patch('src.api.app.model_predictor')
def test_predict_endpoint_invalid_data(client):
    """Тест эндпоинта предсказания с невалидными данными"""
    invalid_data = {
        "LIMIT_BAL": -1000,  # Отрицательное значение
        "SEX": 3,  # Невалидное значение
        "AGE": 200  # Нереальный возраст
        # Отсутствуют обязательные поля
    }
    
    response = client.post("/predict", json=invalid_data)
    
    # FastAPI возвращает 422 при ошибках валидации Pydantic
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data

@patch('src.api.app.model_predictor')
def test_batch_predict_endpoint(mock_model_predictor, client, sample_prediction_input):
    """Тест эндпоинта батчевого предсказания"""
    mock_model_predictor.model_loaded = True
    mock_model_predictor.metadata = {'model_version': '1.0.0'}
    mock_model_predictor.predict.return_value = (
        np.array([0, 1]),
        np.array([0.15, 0.85])
    )
    
    batch_input = {
        "records": [sample_prediction_input, sample_prediction_input]
    }
    
    response = client.post("/predict/batch", json=batch_input)
    
    assert response.status_code == 200
    data = response.json()
    
    assert "predictions" in data
    assert "total_records" in data
    assert "processing_time" in data
    
    assert len(data["predictions"]) == 2
    assert data["total_records"] == 2
    assert isinstance(data["processing_time"], float)
    
    # Проверяем структуру каждого предсказания
    for prediction in data["predictions"]:
        assert "prediction" in prediction
        assert "probability" in prediction
        assert "prediction_time" in prediction
        assert "model_version" in prediction

def test_validate_endpoint(client, sample_prediction_input):
    """Тест эндпоинта валидации"""
    response = client.post("/validate", json=sample_prediction_input)
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["valid"] is True
    assert "message" in data
    assert "timestamp" in data

def test_get_example_features(client):
    """Тест эндпоинта получения примера данных"""
    response = client.get("/features/example")
    
    assert response.status_code == 200
    data = response.json()
    
    # Проверяем, что все обязательные поля присутствуют
    required_fields = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
    ]
    
    for field in required_fields:
        assert field in data
    
    # Проверяем типы данных
    assert isinstance(data["LIMIT_BAL"], (int, float))
    assert isinstance(data["AGE"], int)
    assert isinstance(data["SEX"], int)

def test_metrics_endpoint(client):
    """Тест эндпоинта метрик"""
    response = client.get("/metrics")
    
    assert response.status_code == 200
    data = response.json()
    
    assert "uptime_seconds" in data
    assert "api_version" in data
    assert "model_loaded" in data
    assert "start_time" in data
    assert "current_time" in data

def test_openapi_docs(client):
    """Тест доступности OpenAPI документации"""
    response = client.get("/docs")
    
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

def test_redoc_docs(client):
    """Тест доступности ReDoc документации"""
    response = client.get("/redoc")
    
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

def test_openapi_json(client):
    """Тест доступности OpenAPI JSON схемы"""
    response = client.get("/openapi.json")
    
    assert response.status_code == 200
    data = response.json()
    
    assert "openapi" in data
    assert "info" in data
    assert "paths" in data
    assert data["info"]["title"] == "Credit Default Prediction API"

def test_error_handling(client):
    """Тест обработки ошибок API"""
    # Пытаемся получить несуществующий эндпоинт
    response = client.get("/nonexistent")
    
    assert response.status_code == 404
    data = response.json()
    assert "detail" in data

def test_cors_headers(client):
    """Тест CORS заголовков"""
    response = client.options("/predict")
    
    # OPTIONS запрос может возвращать разные коды в зависимости от конфигурации
    # Главное - проверить наличие CORS заголовков
    if response.status_code == 200:
        assert "access-control-allow-origin" in response.headers

def test_prediction_input_validation():
    """Тест валидации входных данных через Pydantic"""
    # Корректные данные
    valid_data = {
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }
    
    prediction_input = PredictionInput(**valid_data)
    
    assert prediction_input.LIMIT_BAL == 20000
    assert prediction_input.AGE == 35
    assert prediction_input.SEX == 2
    
    # Проверяем конвертацию в словарь
    input_dict = prediction_input.to_dict()
    assert isinstance(input_dict, dict)
    assert len(input_dict) == 23  # 23 признака

def test_prediction_input_invalid():
    """Тест невалидных входных данных"""
    # Невалидные данные - отрицательный лимит
    invalid_data = {
        "LIMIT_BAL": -1000,  # Должно быть >= 0
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 35,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 3913,
        "BILL_AMT2": 3102,
        "BILL_AMT3": 689,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 689,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }
    
    with pytest.raises(ValueError):
        PredictionInput(**invalid_data)