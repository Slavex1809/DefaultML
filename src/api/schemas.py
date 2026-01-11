from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
import numpy as np

class PredictionInput(BaseModel):
    """Схема для входных данных предсказания"""
    
    # Демографические данные
    LIMIT_BAL: float = Field(..., ge=0, description="Кредитный лимит")
    SEX: int = Field(..., ge=1, le=2, description="Пол (1=мужской, 2=женский)")
    EDUCATION: int = Field(..., ge=0, le=6, description="Образование (0,1,2,3,4,5,6)")
    MARRIAGE: int = Field(..., ge=0, le=3, description="Семейное положение (0,1,2,3)")
    AGE: int = Field(..., ge=18, le=100, description="Возраст")
    
    # История платежей (PAY_0 to PAY_6)
    PAY_0: int = Field(..., ge=-2, le=8, description="Статус платежа в сентябре")
    PAY_2: int = Field(..., ge=-2, le=8, description="Статус платежа в августе")
    PAY_3: int = Field(..., ge=-2, le=8, description="Статус платежа в июле")
    PAY_4: int = Field(..., ge=-2, le=8, description="Статус платежа в июне")
    PAY_5: int = Field(..., ge=-2, le=8, description="Статус платежа в мае")
    PAY_6: int = Field(..., ge=-2, le=8, description="Статус платежа в апреле")
    
    # Суммы счетов (BILL_AMT1 to BILL_AMT6)
    BILL_AMT1: float = Field(..., description="Сумма счета в сентябре")
    BILL_AMT2: float = Field(..., description="Сумма счета в августе")
    BILL_AMT3: float = Field(..., description="Сумма счета в июле")
    BILL_AMT4: float = Field(..., description="Сумма счета в июне")
    BILL_AMT5: float = Field(..., description="Сумма счета в мае")
    BILL_AMT6: float = Field(..., description="Сумма счета в апреле")
    
    # Суммы платежей (PAY_AMT1 to PAY_AMT6)
    PAY_AMT1: float = Field(..., description="Сумма платежа в сентябре")
    PAY_AMT2: float = Field(..., description="Сумма платежа в августе")
    PAY_AMT3: float = Field(..., description="Сумма платежа в июле")
    PAY_AMT4: float = Field(..., description="Сумма платежа в июне")
    PAY_AMT5: float = Field(..., description="Сумма платежа в мае")
    PAY_AMT6: float = Field(..., description="Сумма платежа в апреле")
    
    @validator('BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 
               'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
               'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3',
               'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6')
    def check_amounts(cls, v):
        """Проверка сумм на положительные значения"""
        if v < 0:
            raise ValueError('Сумма не может быть отрицательной')
        return v
    
    def to_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь"""
        return self.dict()
    
    def to_dataframe_row(self) -> Dict[str, List]:
        """Конвертация в формат для DataFrame"""
        return {k: [v] for k, v in self.dict().items()}

class BatchPredictionInput(BaseModel):
    """Схема для батчевого предсказания"""
    records: List[PredictionInput] = Field(..., min_items=1, max_items=1000)
    
    @validator('records')
    def check_records_limit(cls, v):
        if len(v) > 1000:
            raise ValueError('Максимальное количество записей: 1000')
        return v

class PredictionOutput(BaseModel):
    """Схема для выходных данных предсказания"""
    prediction: int = Field(..., ge=0, le=1, description="Предсказание (0=нет дефолта, 1=дефолт)")
    probability: float = Field(..., ge=0, le=1, description="Вероятность дефолта")
    prediction_time: str = Field(..., description="Время предсказания")
    model_version: str = Field(..., description="Версия модели")
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": 0,
                "probability": 0.15,
                "prediction_time": "2024-01-15T10:30:00",
                "model_version": "1.0.0"
            }
        }

class BatchPredictionOutput(BaseModel):
    """Схема для батчевых предсказаний"""
    predictions: List[PredictionOutput]
    total_records: int
    processing_time: float
    
    class Config:
        schema_extra = {
            "example": {
                "predictions": [
                    {
                        "prediction": 0,
                        "probability": 0.15,
                        "prediction_time": "2024-01-15T10:30:00",
                        "model_version": "1.0.0"
                    }
                ],
                "total_records": 1,
                "processing_time": 0.05
            }
        }

class ModelInfo(BaseModel):
    """Информация о модели"""
    model_name: str
    model_version: str
    model_type: str
    training_date: str
    metrics: Dict[str, float]
    feature_count: int
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "CreditDefaultModel",
                "model_version": "1.0.0",
                "model_type": "GradientBoosting",
                "training_date": "2024-01-15",
                "metrics": {"roc_auc": 0.78, "f1": 0.65},
                "feature_count": 23
            }
        }

class HealthCheck(BaseModel):
    """Статус здоровья API"""
    status: str
    timestamp: str
    model_loaded: bool
    api_version: str
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-15T10:30:00",
                "model_loaded": True,
                "api_version": "1.0.0"
            }
        }