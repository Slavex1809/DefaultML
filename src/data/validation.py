import pandas as pd
import great_expectations as gx
from great_expectations.core.expectation_configuration import ExpectationConfiguration
from pathlib import Path
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataValidator:
    """Класс для валидации данных с Great Expectations"""
    
    def __init__(self, context: gx.DataContext = None):
        self.context = context or gx.get_context()
        
    def create_expectation_suite(self, suite_name: str = "credit_data_suite") -> gx.ExpectationSuite:
        """Создание набора правил для валидации"""
        try:
            logger.info(f"Создание expectation suite: {suite_name}")
            
            # Создаем новый suite
            suite = self.context.add_expectation_suite(
                expectation_suite_name=suite_name
            )
            
            # Определяем ожидания
            expectations = [
                # Проверка существования важных колонок
                ExpectationConfiguration(
                    expectation_type="expect_column_to_exist",
                    kwargs={"column": "LIMIT_BAL"}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_to_exist",
                    kwargs={"column": "AGE"}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_to_exist",
                    kwargs={"column": "default"}
                ),
                
                # Проверка отсутствия null
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_not_be_null",
                    kwargs={"column": "LIMIT_BAL"}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_not_be_null",
                    kwargs={"column": "default"}
                ),
                
                # Проверка диапазонов
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_between",
                    kwargs={
                        "column": "AGE", 
                        "min_value": 18, 
                        "max_value": 100,
                        "mostly": 0.99  # допускаем 1% аномалий
                    }
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_between",
                    kwargs={
                        "column": "LIMIT_BAL", 
                        "min_value": 0, 
                        "max_value": 1000000
                    }
                ),
                
                # Проверка категориальных значений
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_in_set",
                    kwargs={"column": "default", "value_set": [0, 1]}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_in_set",
                    kwargs={"column": "SEX", "value_set": [1, 2]}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_in_set",
                    kwargs={"column": "EDUCATION", "value_set": [0, 1, 2, 3, 4, 5, 6]}
                ),
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_in_set",
                    kwargs={"column": "MARRIAGE", "value_set": [0, 1, 2, 3]}
                ),
            ]
            
            # Добавляем проверки для PAY колонок
            for i in range(0, 7):
                pay_col = f"PAY_{i}" if i > 0 else "PAY_0"
                expectations.append(
                    ExpectationConfiguration(
                        expectation_type="expect_column_values_to_be_between",
                        kwargs={
                            "column": pay_col, 
                            "min_value": -2, 
                            "max_value": 8
                        }
                    )
                )
            
            # Добавляем все ожидания в suite
            for exp in expectations:
                suite.add_expectation(
                    expectation_configuration=exp,
                    send_usage_event=False
                )
            
            # Сохраняем suite
            self.context.save_expectation_suite(suite)
            logger.info(f"Expectation suite создан с {len(expectations)} правилами")
            
            return suite
            
        except Exception as e:
            logger.error(f"Ошибка при создании expectation suite: {e}")
            raise
    
    def validate_data(self, data_path: Path, suite_name: str = "credit_data_suite") -> dict:
        """Валидация CSV файла"""
        try:
            logger.info(f"Валидация файла: {data_path}")
            
            # Загружаем данные
            df = pd.read_csv(data_path)
            
            # Создаем datasource
            datasource = self.context.sources.add_pandas(
                name=f"validation_datasource_{data_path.stem}"
            )
            
            # Создаем data asset
            data_asset = datasource.add_dataframe_asset(
                name=f"validation_data_{data_path.stem}",
                dataframe=df
            )
            
            # Создаем batch request
            batch_request = data_asset.build_batch_request()
            
            # Получаем checkpoint
            checkpoint = self.context.add_or_update_checkpoint(
                name=f"{data_path.stem}_checkpoint",
                validations=[
                    {
                        "batch_request": batch_request,
                        "expectation_suite_name": suite_name,
                    }
                ],
            )
            
            # Запускаем валидацию
            results = checkpoint.run()
            
            # Форматируем результаты
            validation_result = {
                "success": results.success,
                "statistics": results.to_json_dict()["statistics"],
                "run_id": results.run_id,
                "data_path": str(data_path),
                "suite_name": suite_name,
                "timestamp": pd.Timestamp.now().isoformat()
            }
            
            logger.info(f"Валидация завершена. Успех: {validation_result['success']}")
            
            return validation_result
            
        except Exception as e:
            logger.error(f"Ошибка при валидации: {e}")
            raise
    
    def save_validation_report(self, results: dict, output_dir: Path):
        """Сохранение отчета о валидации"""
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Создаем имя файла на основе времени
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            report_path = output_dir / f"validation_report_{timestamp}.json"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Отчет сохранен: {report_path}")
            
            return report_path
            
        except Exception as e:
            logger.error(f"Ошибка при сохранении отчета: {e}")
            raise

def validate_train_test_data():
    """Функция для валидации train и test данных"""
    validator = DataValidator()
    
    # Создаем expectation suite если его нет
    try:
        suite = validator.context.get_expectation_suite("credit_data_suite")
        logger.info("Найден существующий expectation suite")
    except:
        logger.info("Создание нового expectation suite")
        suite = validator.create_expectation_suite()
    
    # Валидируем train данные
    train_path = Path("data/processed/train.csv")
    if train_path.exists():
        logger.info("Валидация train данных...")
        train_results = validator.validate_data(train_path)
        validator.save_validation_report(
            train_results, 
            Path("data/expectations/train")
        )
    else:
        logger.warning(f"Train файл не найден: {train_path}")
    
    # Валидируем test данные
    test_path = Path("data/processed/test.csv")
    if test_path.exists():
        logger.info("Валидация test данных...")
        test_results = validator.validate_data(test_path)
        validator.save_validation_report(
            test_results, 
            Path("data/expectations/test")
        )
    else:
        logger.warning(f"Test файл не найден: {test_path}")
    
    logger.info("✅ Валидация данных завершена")

if __name__ == "__main__":
    validate_train_test_data()