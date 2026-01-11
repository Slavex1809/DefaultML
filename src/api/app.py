from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
import uvicorn
import pandas as pd
import numpy as np
import joblib
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import sys

# Добавляем src в путь для импортов
sys.path.append(str(Path(__file__).parent.parent))

from .schemas import (
    PredictionInput, PredictionOutput,
    BatchPredictionInput, BatchPredictionOutput,
    ModelInfo, HealthCheck
)
from src.models.predict import ModelPredictor

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Создаем FastAPI приложение
app = FastAPI(
    title="Credit Default Prediction API",
    description="API для предсказания вероятности дефолта по кредитным картам",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене указать конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальные переменные
model_predictor: Optional[ModelPredictor] = None
API_VERSION = "1.0.0"
START_TIME = datetime.now()

def load_model():
    """Загрузка модели при старте приложения"""
    global model_predictor
    try:
        # Ищем последнюю обученную модель
        models_dir = Path("models")
        if models_dir.exists():
            # Ищем файлы моделей
            model_files = list(models_dir.glob("model_*.joblib"))
            if model_files:
                # Берем самую свежую модель
                latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
                logger.info(f"Загрузка модели: {latest_model}")
                
                # Загружаем модель
                model = joblib.load(latest_model)
                
                # Создаем предсказатель
                model_predictor = ModelPredictor(model)
                
                # Загружаем метаданные если есть
                metadata_file = models_dir / f"metadata_{latest_model.stem.split('_')[1]}.json"
                if metadata_file.exists():
                    import json
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    model_predictor.metadata = metadata
                
                logger.info(f"✅ Модель успешно загружена: {latest_model.name}")
                return True
            else:
                logger.warning("Файлы моделей не найдены")
        else:
            logger.warning("Директория models не существует")
        
        # Если модель не найдена, создаем заглушку
        logger.warning("Создание заглушки модели для тестирования")
        from src.models.pipeline import create_model_pipeline
        dummy_model = create_model_pipeline('logistic_regression')
        model_predictor = ModelPredictor(dummy_model)
        model_predictor.metadata = {
            'model_type': 'dummy',
            'training_date': datetime.now().isoformat()
        }
        
        return True
        
    except Exception as e:
        logger.error(f"Ошибка при загрузке модели: {e}")
        model_predictor = None
        return False

@app.on_event("startup")
async def startup_event():
    """Событие при запуске приложения"""
    logger.info("Запуск Credit Default Prediction API...")
    load_model()
    logger.info(f"API готов к работе. Версия: {API_VERSION}")

@app.get("/", include_in_schema=False)
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "Credit Default Prediction API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }

@app.get("/health", response_model=HealthCheck, tags=["Мониторинг"])
async def health_check():
    """Проверка здоровья API"""
    model_loaded = model_predictor is not None
    
    return HealthCheck(
        status="healthy" if model_loaded else "degraded",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_loaded,
        api_version=API_VERSION
    )

@app.get("/model/info", response_model=ModelInfo, tags=["Модель"])
async def get_model_info():
    """Получение информации о модели"""
    if not model_predictor:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    
    metadata = model_predictor.metadata or {}
    
    return ModelInfo(
        model_name="CreditDefaultModel",
        model_version=metadata.get('model_version', '1.0.0'),
        model_type=metadata.get('model_type', 'unknown'),
        training_date=metadata.get('timestamp', datetime.now().isoformat()),
        metrics=metadata.get('metrics', {}),
        feature_count=metadata.get('feature_count', 23)
    )

@app.post("/predict", response_model=PredictionOutput, tags=["Предсказания"])
async def predict(data: PredictionInput):
    """
    Предсказание дефолта для одного клиента
    
    - **LIMIT_BAL**: Кредитный лимит
    - **SEX**: Пол (1=мужской, 2=женский)
    - **EDUCATION**: Образование
    - **MARRIAGE**: Семейное положение
    - **AGE**: Возраст
    - **PAY_0** до **PAY_6**: История платежей
    - **BILL_AMT1** до **BILL_AMT6**: Суммы счетов
    - **PAY_AMT1** до **PAY_AMT6**: Суммы платежей
    """
    if not model_predictor:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    
    try:
        start_time = time.time()
        
        # Конвертируем входные данные в DataFrame
        input_dict = data.to_dict()
        input_df = pd.DataFrame([input_dict])
        
        # Делаем предсказание
        prediction, probability = model_predictor.predict(input_df)
        
        processing_time = time.time() - start_time
        
        logger.info(f"Prediction: {prediction[0]}, Probability: {probability[0]:.3f}, Time: {processing_time:.3f}s")
        
        return PredictionOutput(
            prediction=int(prediction[0]),
            probability=float(probability[0]),
            prediction_time=datetime.now().isoformat(),
            model_version=model_predictor.metadata.get('model_version', '1.0.0') if model_predictor.metadata else '1.0.0'
        )
        
    except Exception as e:
        logger.error(f"Ошибка предсказания: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Предсказания"])
async def predict_batch(data: BatchPredictionInput):
    """
    Батчевое предсказание дефолта для нескольких клиентов
    """
    if not model_predictor:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    
    try:
        start_time = time.time()
        
        # Конвертируем входные данные в DataFrame
        records = [record.to_dict() for record in data.records]
        input_df = pd.DataFrame(records)
        
        # Делаем предсказания
        predictions, probabilities = model_predictor.predict(input_df)
        
        # Формируем ответ
        output_predictions = []
        for pred, prob in zip(predictions, probabilities):
            output_predictions.append(
                PredictionOutput(
                    prediction=int(pred),
                    probability=float(prob),
                    prediction_time=datetime.now().isoformat(),
                    model_version=model_predictor.metadata.get('model_version', '1.0.0') if model_predictor.metadata else '1.0.0'
                )
            )
        
        processing_time = time.time() - start_time
        
        logger.info(f"Batch prediction: {len(predictions)} records, Time: {processing_time:.3f}s")
        
        return BatchPredictionOutput(
            predictions=output_predictions,
            total_records=len(predictions),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Ошибка батчевого предсказания: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")

@app.get("/features/example", tags=["Утилиты"])
async def get_example_features():
    """Получение примера входных данных"""
    example = {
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
    
    return JSONResponse(content=example)

@app.post("/validate", tags=["Утилиты"])
async def validate_input(data: PredictionInput):
    """
    Валидация входных данных без предсказания
    """
    return {
        "valid": True,
        "message": "Данные прошли валидацию",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/metrics", tags=["Мониторинг"])
async def get_api_metrics():
    """Получение метрик API"""
    uptime = (datetime.now() - START_TIME).total_seconds()
    
    return {
        "uptime_seconds": uptime,
        "uptime_human": str(datetime.now() - START_TIME),
        "start_time": START_TIME.isoformat(),
        "current_time": datetime.now().isoformat(),
        "api_version": API_VERSION,
        "model_loaded": model_predictor is not None
    }

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Обработчик исключений HTTP"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat(),
            "path": request.url.path
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Обработчик общих исключений"""
    logger.error(f"Необработанное исключение: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Внутренняя ошибка сервера",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )

def custom_openapi():
    """Кастомная OpenAPI схема"""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    # Добавляем примеры
    openapi_schema["paths"]["/predict"]["post"]["responses"]["200"]["content"][
        "application/json"]["example"] = {
            "prediction": 0,
            "probability": 0.15,
            "prediction_time": "2024-01-15T10:30:00",
            "model_version": "1.0.0"
        }
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )