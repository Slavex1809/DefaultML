# DefaultML: Кредитный скоринг с автоматизированным ML пайплайном

![CI/CD Status](https://github.com/yourusername/DefaultML/actions/workflows/ci-cd.yml/badge.svg)
![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Полный ML пайплайн для предсказания дефолта по кредитным картам с автоматизацией всех этапов: от обработки данных до развертывания и мониторинга.

## Цель проекта

Разработка end-to-end автоматизированного пайплайна для:
- Предсказания вероятности дефолта клиента (PD-модель)
- Автоматизации процессов разработки и тестирования
- Внедрения лучших практик MLOps

## Данные

- **Датасет**: Default of Credit Card Clients Dataset с UCI Machine Learning Repository
- **Целевая переменная**: `default.payment.next.month` (дефолт в следующем месяце)
- **Признаки**: 23 признака, включая демографические данные, историю платежей и суммы счетов

## Структура проекта
DefaultML/
├── data/ # Данные (версионируются DVC)
│ ├── raw/ # Исходные данные
│ ├── processed/ # Обработанные данные
│ └── expectations/ # Наборы правил Great Expectations
├── models/ # Сохраненные модели
├── notebooks/ # EDA и эксперименты
├── src/ # Исходный код
│ ├── data/ # Обработка данных
│ ├── features/ # Feature Engineering
│ ├── models/ # Обучение и предсказание
│ └── api/ # FastAPI приложение
├── tests/ # Unit-тесты
├── .github/workflows/ # GitHub Actions CI/CD
├── Dockerfile # Контейнеризация
├── docker-compose.yml # Развертывание
├── dvc.yaml # DVC пайплайн
├── requirements.txt # Зависимости
└── README.md # Документация

## Быстрый старт

### Установка

1. Клонируйте репозиторий:
```bash
git clone https://github.com/yourusername/DefaultML.git
cd DefaultML
2. Создайте виртуальное окружение:
python -m venv venv
# Для Windows:
venv\Scripts\activate
# Для Linux/Mac:
source venv/bin/activate
3. Установите зависимости:
pip install -r requirements.txt
pip install -r requirements_dev.txt

Запуск пайплайна
python src/data/make_dataset.py
python src/features/build_features.py
python src/models/train.py
uvicorn src.api.app:app --reload

Эндпоинты
GET / - Информация о API

GET /health - Проверка здоровья

GET /model/info - Информация о модели

POST /predict - Предсказание для одного клиента

POST /predict/batch - Батчевое предсказание

Пример запроса
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'

Инструменты и технологии
MLOps: MLflow, DVC, Great Expectations

ML библиотеки: scikit-learn, pandas, numpy

API: FastAPI, Pydantic, Uvicorn

Тестирование: pytest, coverage

CI/CD: GitHub Actions

Контейнеризация: Docker, Docker Compose

Валидация данных: Great Expectations, Pandera

Мониторинг: Population Stability Index (PSI)

Запуск тестов:
python -m pytest tests/ -v
