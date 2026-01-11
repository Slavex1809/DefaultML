import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Класс для создания новых признаков"""
    
    def __init__(self):
        self.feature_groups = {}
    
    def create_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создание базовых признаков"""
        logger.info("Создание базовых признаков...")
        
        # Создаем копию датафрейма
        df_features = df.copy()
        
        # 1. Признаки из демографии
        # Возрастные группы
        df_features['AGE_GROUP'] = pd.cut(
            df_features['AGE'],
            bins=[20, 30, 40, 50, 60, 100],
            labels=['20-30', '30-40', '40-50', '50-60', '60+']
        )
        
        # Биннинг кредитного лимита
        df_features['LIMIT_BAL_GROUP'] = pd.qcut(
            df_features['LIMIT_BAL'],
            q=5,
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High']
        )
        
        # 2. Признаки из истории платежей
        pay_cols = [f'PAY_{i}' for i in range(0, 7)]
        
        # Средний статус платежа
        df_features['PAY_MEAN'] = df_features[pay_cols].mean(axis=1)
        
        # Максимальный просроченный платеж
        df_features['PAY_MAX'] = df_features[pay_cols].max(axis=1)
        
        # Количество просрочек
        df_features['PAY_DELAYED_COUNT'] = (df_features[pay_cols] > 0).sum(axis=1)
        
        # 3. Признаки из сумм счетов
        bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
        
        # Общая сумма счетов
        df_features['BILL_TOTAL'] = df_features[bill_cols].sum(axis=1)
        
        # Средняя сумма счета
        df_features['BILL_MEAN'] = df_features[bill_cols].mean(axis=1)
        
        # Тренд счетов (последний / первый)
        df_features['BILL_TREND'] = df_features['BILL_AMT6'] / (df_features['BILL_AMT1'] + 1)
        
        # 4. Признаки из сумм платежей
        pay_amt_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
        
        # Общая сумма платежей
        df_features['PAY_AMT_TOTAL'] = df_features[pay_amt_cols].sum(axis=1)
        
        # Отношение платежей к счетам
        df_features['PAYMENT_RATIO'] = df_features['PAY_AMT_TOTAL'] / (df_features['BILL_TOTAL'] + 1)
        
        # 5. Интерактивные признаки
        # Отношение кредитного лимита к средней сумме счета
        df_features['LIMIT_TO_BILL_RATIO'] = df_features['LIMIT_BAL'] / (df_features['BILL_MEAN'] + 1)
        
        # Отношение платежей к лимиту
        df_features['PAYMENT_TO_LIMIT_RATIO'] = df_features['PAY_AMT_TOTAL'] / (df_features['LIMIT_BAL'] + 1)
        
        logger.info(f"Создано {len(df_features.columns) - len(df.columns)} новых признаков")
        
        return df_features
    
    def create_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создание продвинутых признаков"""
        logger.info("Создание продвинутых признаков...")
        
        df_features = df.copy()
        
        # 1. Волатильность платежей
        pay_amt_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
        df_features['PAY_AMT_STD'] = df_features[pay_amt_cols].std(axis=1)
        df_features['PAY_AMT_CV'] = df_features['PAY_AMT_STD'] / (df_features[pay_amt_cols].mean(axis=1) + 1)
        
        # 2. Изменение статуса платежей
        pay_cols = [f'PAY_{i}' for i in range(0, 7)]
        df_features['PAY_DIFF_MEAN'] = df_features[pay_cols].diff(axis=1).mean(axis=1)
        
        # 3. Признаки на основе биллинга
        bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
        df_features['BILL_INCREASE'] = (df_features['BILL_AMT6'] > df_features['BILL_AMT1']).astype(int)
        
        # 4. Платежная дисциплина
        # Количество месяцев с полной оплатой
        df_features['FULL_PAYMENT_MONTHS'] = (df_features[pay_amt_cols] > 0).sum(axis=1)
        
        # 5. Рисковые комбинации
        # Высокий лимит + низкие платежи
        df_features['HIGH_LIMIT_LOW_PAYMENT'] = (
            (df_features['LIMIT_BAL'] > df_features['LIMIT_BAL'].quantile(0.75)) &
            (df_features['PAY_AMT_TOTAL'] < df_features['PAY_AMT_TOTAL'].quantile(0.25))
        ).astype(int)
        
        logger.info(f"Всего признаков: {len(df_features.columns)}")
        
        # Сохраняем информацию о созданных признаках
        original_cols = set(df.columns)
        new_cols = set(df_features.columns) - original_cols
        self.feature_groups['advanced'] = list(new_cols)
        
        return df_features
    
    def get_feature_categories(self) -> Dict[str, List[str]]:
        """Возвращает признаки по категориям"""
        return {
            'demographic': ['AGE', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE_GROUP', 'LIMIT_BAL_GROUP'],
            'payment_history': [f'PAY_{i}' for i in range(0, 7)] + ['PAY_MEAN', 'PAY_MAX', 'PAY_DELAYED_COUNT'],
            'billing': [f'BILL_AMT{i}' for i in range(1, 7)] + ['BILL_TOTAL', 'BILL_MEAN', 'BILL_TREND'],
            'payment_amounts': [f'PAY_AMT{i}' for i in range(1, 7)] + ['PAY_AMT_TOTAL', 'PAYMENT_RATIO'],
            'interactive': ['LIMIT_TO_BILL_RATIO', 'PAYMENT_TO_LIMIT_RATIO'],
            'advanced': self.feature_groups.get('advanced', [])
        }
    
    def save_feature_info(self, output_path: Path):
        """Сохранение информации о признаках"""
        feature_categories = self.get_feature_categories()
        
        # Создаем DataFrame с информацией
        feature_list = []
        for category, features in feature_categories.items():
            for feature in features:
                feature_list.append({
                    'feature_name': feature,
                    'category': category,
                    'type': 'numerical' if 'AMT' in feature or 'RATIO' in feature 
                            else 'categorical' if 'GROUP' in feature or feature in ['SEX', 'EDUCATION', 'MARRIAGE']
                            else 'binary' if feature in ['BILL_INCREASE', 'HIGH_LIMIT_LOW_PAYMENT']
                            else 'numerical'
                })
        
        df_features = pd.DataFrame(feature_list)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_features.to_csv(output_path, index=False)
        
        logger.info(f"Информация о признаках сохранена: {output_path}")

def process_features(input_path: Path, output_path: Path, 
                    advanced: bool = True) -> pd.DataFrame:
    """
    Полный пайплайн создания признаков
    """
    logger.info(f"Загрузка данных из {input_path}")
    df = pd.read_csv(input_path)
    
    # Создаем инженер признаков
    engineer = FeatureEngineer()
    
    # Создаем базовые признаки
    df_features = engineer.create_basic_features(df)
    
    # Создаем продвинутые признаки если нужно
    if advanced:
        df_features = engineer.create_advanced_features(df_features)
    
    # Сохраняем данные
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(output_path, index=False)
    
    # Сохраняем информацию о признаках
    feature_info_path = output_path.parent / "feature_info.csv"
    engineer.save_feature_info(feature_info_path)
    
    logger.info(f"Признаки сохранены в {output_path}")
    logger.info(f"Исходные признаки: {len(df.columns)}")
    logger.info(f"Финальные признаки: {len(df_features.columns)}")
    
    return df_features

if __name__ == "__main__":
    # Пример использования
    train_input = Path("data/processed/train.csv")
    test_input = Path("data/processed/test.csv")
    
    if train_input.exists():
        print("Обработка train данных...")
        train_features = process_features(
            train_input,
            Path("data/processed/train_features.csv"),
            advanced=True
        )
        print(f"Train features shape: {train_features.shape}")
    
    if test_input.exists():
        print("\nОбработка test данных...")
        test_features = process_features(
            test_input,
            Path("data/processed/test_features.csv"),
            advanced=True
        )
        print(f"Test features shape: {test_features.shape}")
    
    print("\n✅ Feature engineering завершен!")