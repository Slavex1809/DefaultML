import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelPredictor:
    """Класс для выполнения предсказаний с помощью обученной модели"""
    
    def __init__(self, model=None, model_path: Optional[Path] = None):
        """
        Инициализация предсказателя
        
        Args:
            model: Обученная модель (sklearn pipeline)
            model_path: Путь к сохраненной модели
        """
        if model is not None:
            self.model = model
            self.model_loaded = True
            logger.info("Модель загружена из объекта")
        elif model_path is not None and model_path.exists():
            self.model = joblib.load(model_path)
            self.model_loaded = True
            logger.info(f"Модель загружена из файла: {model_path}")
        else:
            self.model = None
            self.model_loaded = False
            logger.warning("Модель не загружена")
        
        self.metadata: Dict[str, Any] = {}
        self.prediction_count = 0
    
    def predict(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Выполнение предсказаний
        
        Args:
            data: DataFrame с признаками
            
        Returns:
            Tuple с предсказаниями (0/1) и вероятностями
        """
        if not self.model_loaded:
            raise ValueError("Модель не загружена")
        
        try:
            # Проверяем данные
            if data.empty:
                raise ValueError("Данные пусты")
            
            # Сохраняем оригинальные колонки для логирования
            original_columns = data.columns.tolist()
            
            # Выполняем предсказания
            predictions = self.model.predict(data)
            probabilities = self.model.predict_proba(data)[:, 1]
            
            # Обновляем счетчик
            self.prediction_count += len(predictions)
            
            logger.info(f"Выполнено предсказаний: {len(predictions)}")
            logger.info(f"Распределение: {pd.Series(predictions).value_counts().to_dict()}")
            
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Ошибка при предсказании: {e}")
            raise
    
    def predict_single(self, features: Dict[str, Any]) -> Tuple[int, float]:
        """
        Предсказание для одного наблюдения
        
        Args:
            features: Словарь с признаками
            
        Returns:
            Tuple с предсказанием и вероятностью
        """
        # Конвертируем в DataFrame
        df = pd.DataFrame([features])
        
        predictions, probabilities = self.predict(df)
        
        return int(predictions[0]), float(probabilities[0])
    
    def get_prediction_stats(self) -> Dict[str, Any]:
        """Получение статистики предсказаний"""
        return {
            "total_predictions": self.prediction_count,
            "model_loaded": self.model_loaded,
            "last_prediction_time": datetime.now().isoformat() if self.prediction_count > 0 else None,
            "metadata": self.metadata
        }
    
    def validate_input(self, data: pd.DataFrame) -> bool:
        """
        Валидация входных данных
        
        Args:
            data: DataFrame для валидации
            
        Returns:
            True если данные валидны
        """
        try:
            # Проверяем необходимые колонки
            required_columns = [
                'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
                'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
                'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 
                'BILL_AMT5', 'BILL_AMT6',
                'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 
                'PAY_AMT5', 'PAY_AMT6'
            ]
            
            missing_columns = set(required_columns) - set(data.columns)
            if missing_columns:
                logger.warning(f"Отсутствуют колонки: {missing_columns}")
                return False
            
            # Проверяем типы данных
            numeric_cols = required_columns.copy()
            categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
            
            for col in numeric_cols:
                if col in data.columns:
                    if not pd.api.types.is_numeric_dtype(data[col]):
                        logger.warning(f"Колонка {col} не числовая")
                        return False
            
            logger.info("Данные прошли валидацию")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при валидации данных: {e}")
            return False
    
    @classmethod
    def load_latest_model(cls, models_dir: Path = Path("models")) -> "ModelPredictor":
        """
        Загрузка последней обученной модели
        
        Args:
            models_dir: Директория с моделями
            
        Returns:
            ModelPredictor instance
        """
        if not models_dir.exists():
            raise FileNotFoundError(f"Директория {models_dir} не существует")
        
        # Ищем файлы моделей
        model_files = list(models_dir.glob("model_*.joblib"))
        if not model_files:
            raise FileNotFoundError("Файлы моделей не найдены")
        
        # Берем самую свежую модель
        latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
        
        # Загружаем метаданные если есть
        metadata = {}
        metadata_file = models_dir / f"metadata_{latest_model.stem.split('_')[1]}.json"
        if metadata_file.exists():
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        
        # Создаем предсказатель
        predictor = cls(model_path=latest_model)
        predictor.metadata = metadata
        
        return predictor

def create_test_data() -> pd.DataFrame:
    """Создание тестовых данных"""
    test_data = {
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
    
    return pd.DataFrame(test_data)

if __name__ == "__main__":
    # Пример использования
    try:
        # Пробуем загрузить модель
        predictor = ModelPredictor.load_latest_model()
        
        # Создаем тестовые данные
        test_df = create_test_data()
        
        # Валидируем данные
        if predictor.validate_input(test_df):
            # Делаем предсказания
            predictions, probabilities = predictor.predict(test_df)
            
            print("✅ Предсказания выполнены успешно!")
            print(f"Predictions: {predictions}")
            print(f"Probabilities: {probabilities}")
            
            # Выводим статистику
            stats = predictor.get_prediction_stats()
            print(f"\nСтатистика: {stats}")
        else:
            print("❌ Данные не прошли валидацию")
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")