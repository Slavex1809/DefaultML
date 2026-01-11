import pandas as pd
import numpy as np
from scipy import stats
from typing import Tuple, Dict, Any
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataDriftMonitor:
    """Мониторинг дрифта данных"""
    
    def __init__(self, reference_data: pd.DataFrame):
        self.reference_data = reference_data
        self.reference_stats = self._calculate_statistics(reference_data)
    
    def _calculate_statistics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Расчет статистик для данных"""
        stats = {}
        
        for column in data.select_dtypes(include=[np.number]).columns:
            stats[column] = {
                'mean': float(data[column].mean()),
                'std': float(data[column].std()),
                'min': float(data[column].min()),
                'max': float(data[column].max()),
                'percentiles': {
                    '25': float(data[column].quantile(0.25)),
                    '50': float(data[column].quantile(0.50)),
                    '75': float(data[column].quantile(0.75))
                }
            }
        
        return stats
    
    def calculate_psi(self, current_data: pd.DataFrame, 
                     feature: str, bins: int = 10) -> float:
        """
        Расчет Population Stability Index (PSI) для одного признака
        
        PSI интерпретация:
        - < 0.1: Незначительное изменение
        - 0.1 - 0.25: Умеренное изменение
        - > 0.25: Значительное изменение
        """
        # Создаем бины на основе референсных данных
        ref_series = self.reference_data[feature]
        current_series = current_data[feature]
        
        # Используем квантили для создания бинов
        bin_edges = np.percentile(ref_series, np.linspace(0, 100, bins + 1))
        
        # Уникальные значения для категориальных признаков
        if len(bin_edges) != len(set(bin_edges)):
            bin_edges = np.array(list(range(bins + 1)))
        
        # Вычисляем распределения
        ref_dist, _ = np.histogram(ref_series, bins=bin_edges)
        current_dist, _ = np.histogram(current_series, bins=bin_edges)
        
        # Нормализуем распределения
        ref_dist = ref_dist / len(ref_series)
        current_dist = current_dist / len(current_series)
        
        # Добавляем небольшое значение чтобы избежать деления на 0
        ref_dist = ref_dist + 1e-10
        current_dist = current_dist + 1e-10
        
        # Вычисляем PSI
        psi = np.sum((current_dist - ref_dist) * np.log(current_dist / ref_dist))
        
        return float(psi)
    
    def detect_drift(self, current_data: pd.DataFrame, 
                    threshold: float = 0.25) -> Dict[str, Any]:
        """
        Детектирование дрифта для всех признаков
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_features': len(self.reference_data.columns),
            'drifted_features': [],
            'psi_scores': {},
            'recommendation': 'No action needed'
        }
        
        drifted_count = 0
        
        for column in self.reference_data.select_dtypes(include=[np.number]).columns:
            if column not in current_data.columns:
                continue
                
            psi_score = self.calculate_psi(current_data, column)
            results['psi_scores'][column] = psi_score
            
            if psi_score > threshold:
                drifted_count += 1
                results['drifted_features'].append({
                    'feature': column,
                    'psi_score': psi_score,
                    'severity': 'high' if psi_score > 0.5 else 'medium'
                })
        
        results['drifted_count'] = drifted_count
        results['drift_percentage'] = (drifted_count / len(results['psi_scores'])) * 100
        
        if drifted_count > 0:
            results['recommendation'] = 'Consider retraining the model'
        
        return results
    
    def generate_report(self, drift_results: Dict[str, Any], 
                       output_path: str = None) -> str:
        """Генерация отчета о дрифте"""
        report_lines = [
            "=" * 60,
            "DATA DRIFT MONITORING REPORT",
            "=" * 60,
            f"Timestamp: {drift_results['timestamp']}",
            f"Total features analyzed: {drift_results['total_features']}",
            f"Features with drift: {drift_results['drifted_count']}",
            f"Drift percentage: {drift_results['drift_percentage']:.2f}%",
            "\nDRIFTED FEATURES:"
        ]
        
        if drift_results['drifted_features']:
            for feature_info in drift_results['drifted_features']:
                report_lines.append(
                    f"  - {feature_info['feature']}: "
                    f"PSI={feature_info['psi_score']:.3f} "
                    f"({feature_info['severity']})"
                )
        else:
            report_lines.append("  None")
        
        report_lines.extend([
            "\nTOP 5 FEATURES BY PSI SCORE:"
        ])
        
        # Сортируем по PSI score
        sorted_scores = sorted(
            drift_results['psi_scores'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        for feature, score in sorted_scores:
            report_lines.append(f"  - {feature}: {score:.3f}")
        
        report_lines.extend([
            "\nRECOMMENDATION:",
            f"  {drift_results['recommendation']}",
            "=" * 60
        ])
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to: {output_path}")
        
        return report

if __name__ == "__main__":
    # Пример использования
    print("Пример мониторинга дрифта...")
    
    # Создаем тестовые данные
    np.random.seed(42)
    
    # Референсные данные
    ref_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 1000),
        'feature2': np.random.exponential(1, 1000),
        'feature3': np.random.uniform(0, 10, 1000)
    })
    
    # Текущие данные (с дрифтом)
    current_data = pd.DataFrame({
        'feature1': np.random.normal(0.5, 1.2, 100),  # Смещенное распределение
        'feature2': np.random.exponential(2, 100),     # Измененный параметр
        'feature3': np.random.uniform(0, 10, 100)      # Без изменений
    })
    
    # Создаем монитор
    monitor = DataDriftMonitor(ref_data)
    
    # Детектируем дрифт
    results = monitor.detect_drift(current_data, threshold=0.1)
    
    # Генерируем отчет
    report = monitor.generate_report(results)
    print(report)