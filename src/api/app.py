"""
FastAPI приложение для кредитного скоринга
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Optional

# Добавляем путь для импорта
sys.path.append(str(Path(__file__).parent.parent))

# Импорты из нашего проекта
try:
    from src.models.predict import ModelPredictor, model_predictor
    from pydantic import BaseModel, Field, validator
except ImportError as e:
    print(f"Warning: {e}")
    # Fallback импорты
    from pydantic import BaseModel, Field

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
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic модели
class PredictionInput(BaseModel):
    """Схема для входных данных предсказания"""
    
    LIMIT_BAL: float = Field(..., ge=0, description="Кредитный лимит")
    SEX: int = Field(..., ge=1, le=2, description="Пол (1=мужской, 2=женский)")
    EDUCATION: int = Field(..., ge=0, le=6, description="Образование")
    MARRIAGE: int = Field(..., ge=0, le=3, description="Семейное положение")
    AGE: int = Field(..., ge=18, le=100, description="Возраст")
    PAY_0: int = Field(..., ge=-2, le=8, description="Статус платежа в сентябре")
    PAY_2: int = Field(..., ge=-2, le=8, description="Статус платежа в августе")
    PAY_3: int = Field(..., ge=-2, le=8, description="Статус платежа в июле")
    PAY_4: int = Field(..., ge=-2, le=8, description="Статус платежа в июне")
    PAY_5: int = Field(..., ge=-2, le=8, description="Статус платежа в мае")
    PAY_6: int = Field(..., ge=-2, le=8, description="Статус платежа в апреле")
    
    class Config:
        json_schema_extra = {
            "example": {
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
                "PAY_6": -2
            }
        }

class BatchPredictionInput(BaseModel):
    """Схема для батчевого предсказания"""
    records: List[PredictionInput]

class PredictionOutput(BaseModel):
    """Схема для выходных данных предсказания"""
    prediction: int = Field(..., ge=0, le=1, description="Предсказание (0=нет дефолта, 1=дефолт)")
    probability: float = Field(..., ge=0, le=1, description="Вероятность дефолта")
    timestamp: str = Field(..., description="Время предсказания")
    model_version: str = Field(default="1.0.0", description="Версия модели")
    risk_level: str = Field(..., description="Уровень риска")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prediction": 0,
                "probability": 0.15,
                "timestamp": "2024-02-06T10:30:00",
                "model_version": "1.0.0",
                "risk_level": "low"
            }
        }

class HealthCheck(BaseModel):
    """Статус здоровья API"""
    status: str
    timestamp: str
    model_loaded: bool
    api_version: str = "1.0.0"
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-02-06T10:30:00",
                "model_loaded": True,
                "api_version": "1.0.0"
            }
        }

class ModelInfo(BaseModel):
    """Информация о модели"""
    model_name: str = Field(default="CreditDefaultModel", description="Название модели")
    model_type: str = Field(..., description="Тип модели")
    model_version: str = Field(default="1.0.0", description="Версия модели")
    training_date: Optional[str] = Field(None, description="Дата обучения")
    feature_count: int = Field(..., description="Количество признаков")
    is_dummy: bool = Field(default=False, description="Демо-модель")
    accuracy: Optional[float] = Field(None, description="Точность модели")
    
    class Config:
        json_schema_extra = {
            "example": {
                "model_name": "CreditDefaultModel",
                "model_type": "RandomForest",
                "model_version": "1.0.0",
                "feature_count": 23,
                "is_dummy": False,
                "accuracy": 0.78
            }
        }

# Эндпоинты
@app.get("/", include_in_schema=False)
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "Credit Default Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict",
            "model_info": "/model/info",
            "example": "/example"
        }
    }

@app.get("/health", response_model=HealthCheck)
async def health_check():
    """Проверка здоровья API"""
    return HealthCheck(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_predictor.model_loaded if 'model_predictor' in globals() else False
    )

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Получение информации о модели"""
    try:
        if 'model_predictor' not in globals():
            raise HTTPException(status_code=503, detail="Модель не инициализирована")
        
        info = model_predictor.get_model_info()
        
        return ModelInfo(
            model_name="CreditDefaultModel",
            model_type=info.get('model_type', 'unknown'),
            model_version="1.0.0",
            training_date=info.get('training_date'),
            feature_count=info.get('feature_count', 0),
            is_dummy=info.get('is_dummy', True),
            accuracy=info.get('metadata', {}).get('accuracy')
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict", response_model=PredictionOutput)
async def predict(data: PredictionInput):
    """
    Предсказание дефолта для одного клиента
    
    - **LIMIT_BAL**: Кредитный лимит
    - **SEX**: Пол (1=мужской, 2=женский)
    - **EDUCATION**: Образование
    - **MARRIAGE**: Семейное положение
    - **AGE**: Возраст
    - **PAY_0** до **PAY_6**: История платежей
    """
    try:
        if 'model_predictor' not in globals():
            raise HTTPException(status_code=503, detail="Модель не загружена")
        
        # Конвертируем в словарь
        features = data.dict()
        
        # Делаем предсказание
        prediction, probability = model_predictor.predict_single(features)
        
        # Определяем уровень риска
        if probability > 0.7:
            risk_level = "high"
        elif probability > 0.4:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        return PredictionOutput(
            prediction=prediction,
            probability=float(probability),
            timestamp=datetime.now().isoformat(),
            risk_level=risk_level
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(data: BatchPredictionInput):
    """Батчевое предсказание"""
    try:
        if 'model_predictor' not in globals():
            raise HTTPException(status_code=503, detail="Модель не загружена")
        
        # Конвертируем в DataFrame
        records = [record.dict() for record in data.records]
        df = pd.DataFrame(records)
        
        # Делаем предсказания
        predictions, probabilities = model_predictor.predict(df)
        
        # Формируем ответ
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            risk_level = "high" if prob > 0.7 else "medium" if prob > 0.4 else "low"
            
            results.append({
                "id": i + 1,
                "prediction": int(pred),
                "probability": float(prob),
                "risk_level": risk_level
            })
        
        return {
            "total": len(results),
            "predictions": results,
            "timestamp": datetime.now().isoformat(),
            "model_version": "1.0.0"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/example")
async def get_example():
    """Пример входных данных"""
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
        "PAY_6": -2
    }

@app.get("/test")
async def test_endpoint():
    """Тестовый эндпоинт для проверки"""
    return {
        "status": "ok",
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "timestamp": datetime.now().isoformat()
    }

# Обработчики ошибок
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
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
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )

if __name__ == "__main__":
    print("Запуск API...")
    print(f"Python: {sys.version}")
    print(f"Рабочая директория: {Path.cwd()}")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
