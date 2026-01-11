import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Optional
import urllib.request
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataProcessor:
    """Класс для обработки данных кредитного скоринга"""
    
    def __init__(self, data_url: Optional[str] = None):
        self.data_url = data_url or (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
            "default%20of%20credit%20card%20clients.xls"
        )
        
    def download_data(self, output_path: Path) -> Path:
        """Загрузка данных с UCI репозитория"""
        try:
            logger.info(f"Загрузка данных из {self.data_url}")
            
            # Создаем директорию если нет
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Скачиваем файл
            urllib.request.urlretrieve(self.data_url, output_path)
            
            logger.info(f"Данные сохранены в {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке данных: {e}")
            raise
    
    def load_data(self, file_path: Path) -> pd.DataFrame:
        """Загрузка данных из файла"""
        try:
            # Пробуем разные форматы
            if file_path.suffix == '.xls' or file_path.suffix == '.xlsx':
                df = pd.read_excel(file_path, header=1)  # В этом датасете заголовок во второй строке
            else:
                df = pd.read_csv(file_path)
            
            logger.info(f"Данные загружены. Размер: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке файла {file_path}: {e}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Очистка и предобработка данных"""
        logger.info("Начало очистки данных...")
        
        # 1. Удаляем ненужную колонку ID если есть
        if 'ID' in df.columns:
            df = df.drop(columns=['ID'])
            logger.info("Колонка 'ID' удалена")
        
        # 2. Переименуем целевую переменную для удобства
        if 'default payment next month' in df.columns:
            df = df.rename(columns={'default payment next month': 'default'})
        elif 'default.payment.next.month' in df.columns:
            df = df.rename(columns={'default.payment.next.month': 'default'})
        
        # 3. Проверяем и переименуем PAY_ колонки если нужно
        pay_columns = [col for col in df.columns if 'PAY_' in col]
        logger.info(f"Найдены PAY колонки: {pay_columns}")
        
        # 4. Проверка пропущенных значений
        missing_values = df.isnull().sum().sum()
        if missing_values > 0:
            logger.warning(f"Найдены пропущенные значения: {missing_values}")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            logger.info("Пропущенные значения заполнены медианами")
        
        # 5. Проверка дубликатов
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Найдены дубликаты: {duplicates}")
            df = df.drop_duplicates()
            logger.info("Дубликаты удалены")
        
        logger.info(f"Очистка завершена. Финальный размер: {df.shape}")
        return df
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Разделение данных на train/test"""
        from sklearn.model_selection import train_test_split
        
        X = df.drop('default', axis=1)
        y = df['default']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )
        
        train_df = pd.concat([X_train, y_train], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")
        logger.info(f"Распределение в train: {train_df['default'].value_counts().to_dict()}")
        logger.info(f"Распределение в test: {test_df['default'].value_counts().to_dict()}")
        
        return train_df, test_df
    
    def process_pipeline(self, raw_data_path: Path, 
                        processed_dir: Path = Path("data/processed")) -> Tuple[Path, Path]:
        """Полный пайплайн обработки данных"""
        
        # 1. Загрузка данных
        logger.info("Шаг 1: Загрузка данных...")
        df = self.load_data(raw_data_path)
        
        # 2. Очистка
        logger.info("Шаг 2: Очистка данных...")
        df_clean = self.clean_data(df)
        
        # 3. Разделение
        logger.info("Шаг 3: Разделение данных...")
        train_df, test_df = self.split_data(df_clean)
        
        # 4. Сохранение
        logger.info("Шаг 4: Сохранение данных...")
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        train_path = processed_dir / "train.csv"
        test_path = processed_dir / "test.csv"
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        logger.info(f"Train данные сохранены: {train_path}")
        logger.info(f"Test данные сохранены: {test_path}")
        
        return train_path, test_path

if __name__ == "__main__":
    # Пример использования
    processor = DataProcessor()
    
    # Определяем пути
    raw_data_path = Path("data/raw/default_of_credit_card_clients.csv")
    
    # Если данных нет - скачиваем
    if not raw_data_path.exists():
        print("Данные не найдены, начинаю загрузку...")
        raw_data_path = Path("data/raw/default_of_credit_card_clients.xls")
        processor.download_data(raw_data_path)
    
    # Обрабатываем данные
    train_path, test_path = processor.process_pipeline(raw_data_path)
    
    print(f"\n✅ Обработка завершена!")
    print(f"   Train: {train_path}")
    print(f"   Test: {test_path}")