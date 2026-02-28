import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
import mesa
from datetime import datetime, timedelta
import random
from scipy.stats import beta
from collections import defaultdict
from typing import Dict, List, Any
from model import KeynesSchumpeterModel, MacroStatistics
from Firms import Kfirm, Cfirm
from Households import Household
from Gov_Bank import Government, Bank

def run_experiment(
        params: Dict[str, Any],
        n_periods: int = 100,
        verbose: bool = True
) -> MacroStatistics:
    """
    Запустить эксперимент с заданными параметрами

    Args:
        params: словарь с параметрами модели
        n_periods: количество периодов
        verbose: печатать прогресс

    Returns:
        MacroStatistics объект со статистикой
    """
    # Создание модели
    model = KeynesSchumpeterModel(**params)

    # Запуск симуляции
    for period in range(1, n_periods + 1):
        model.step()

        if verbose and period % 20 == 0:
            print(f"Период {period}/{n_periods} завершен")
            stats = model.get_current_stats()
            print(
                f"  GDP: {stats['gdp']:.2f}, рост: {stats['gdp_growth']:.2f}%, безработица: {stats['unemployment'] * 100:.1f}%")
    model.stats.plot(show_plots=False)
    return model.stats


# ===========================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# ===========================================

if __name__ == "__main__":
    # ---- Базовые параметры ----
    base_params = {
        # Количество агентов
        'N_k_firms': 10,
        'N_c_firms': 50,
        'N_households': 5000,

        # Технологические параметры
        'nu': 0.04,  # доля sales на R&D
        'xi': 0.5,  # split между инновациями и имитацией

        # Рыночные параметры
        'mu0': 0.2,  # начальная наценка
        'chi': 1.0,  # чувствительность рыночной доли

        # Финансовые параметры
        'lambda_': 1.0,  # loan-to-sales ratio
        'k': 10.0,  # кредитный мультипликатор
        'r': 0.01,  # процентная ставка ЦБ

        # Фискальная политика
        'tr': 0.1,  # налог на зарплаты
        'tr_firm': 0.1,  # налог на прибыль
        'wu': 0.5,  # пособие по безработице

        # Рынок труда
        'wage': 100.0,  # начальная зарплата
    }

    # ---- Сценарий 1: Базовая экономика ----
    print("=" * 60)
    print("СЦЕНАРИЙ 1: БАЗОВАЯ ЭКОНОМИКА")
    print("=" * 60)

    stats1 = run_experiment(base_params, n_periods=5)