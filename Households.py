import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
import mesa
from datetime import datetime, timedelta
import random
from scipy.stats import beta
from Gov_Bank import Government, Bank

class Household(mesa.Agent):
    def __init__(self, agent_id, model, initially_employed=False):
        super().__init__(agent_id, model)
        self.id = agent_id
        self.model = model

        # Параметры занятости
        self.employed = initially_employed
        self.employer_id = None
        self.unemp_benefit = 30
        self.unemployment_duration = 0

        # Параметры поиска работы
        self.consumption_rate = random.uniform(0.7, 0.95)  # APC
        self.autonomous_consumption = 0.0

        # Доходы и сбережения
        self.wage_income = 0
        self.benefit_income = 0
        self.taxes_paid = 0
        self.consumption = 0
        self.cash = 100

        # Параметры покупки товаров
        self.search_intensity = random.randint(3, 7)  # кол-во посещаемых фирм
        self.switching_margin = 0.05  # 5% - минимальная разница цен для переключения
        self.current_suppliers = []  # Текущие поставщики (C-фирмы)

    # ---------- ПОТРЕБЛЕНИЕ ----------
    def receive_wage(self, amount):
        """Получение зарплаты"""
        self.wage_income = amount

    def receive_benefit(self):
        """Получение пособия по безработице"""
        if not self.employed:
            self.benefit_income = self.model.wage * self.model.wu
            return self.benefit_income
        return 0.0

    def pay_taxes(self):
        """Уплата налогов"""
        total_income = self.wage_income + self.benefit_income
        if self.employed:
                self.taxes_paid = total_income * self.model.tr
        else:
            self.taxes_paid = 0

        self.cash-=self.taxes_paid

        return self.taxes_paid

    def get_disposable_income(self):
        """Доход после налогов"""
        return self.wage_income + self.benefit_income - self.taxes_paid

    def consume(self):
        disposable = self.get_disposable_income()
        budget = min(self.cash, disposable * self.consumption_rate)

        remaining_budget = budget
        total_spent = 0

        active_firms = [f for f in self.model.c_firms if f.inventory > 0]
        if not active_firms:
            self.consumption = 0
            return 0

        # Считаем сумму долей рынка только среди фирм, у которых есть товар
        total_f = sum(firm.f for firm in active_firms)

        for firm in active_firms:
            if remaining_budget <= 0:
                break

            # РАСПРЕДЕЛЯЕМ ИСХОДНЫЙ БЮДЖЕТ (budget), а не остаток
            # Защита от деления на ноль, если total_f == 0
            allocated_budget = budget * (firm.f / total_f) if total_f > 0 else 0

            # NOTIONAL demand
            desired_quantity = allocated_budget / firm.price
            firm.desired_demand += desired_quantity

            # Реальная продажа
            sold_items = min(desired_quantity, firm.inventory)
            unsatisfied = desired_quantity - sold_items
            firm.unsatisfied_demand += unsatisfied

            amount_spent = sold_items * firm.price

            # Денежные и реальные потоки
            firm.sales += sold_items
            firm.revenue += amount_spent
            firm.inventory -= sold_items

            remaining_budget -= amount_spent
            total_spent += amount_spent

        self.consumption = total_spent
        self.cash -= self.consumption
        return total_spent

    def reset_period_variables(self):
        """Сброс доходов за период"""
        self.wage_income = 0
        self.benefit_income = 0
        self.taxes_paid = 0

