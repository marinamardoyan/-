import os

import numpy as np
import mesa
from collections import defaultdict
from typing import Dict, List, Any
import pandas as pd
import random
import matplotlib.pyplot as plt
from typing import Dict, List, Any
from Firms import Kfirm, Cfirm
from Households import Household
from Gov_Bank import Government, Bank
class MacroStatistics:
    """
    Сбор и анализ макроэкономических показателей    """

    def __init__(self):
        # Временные ряды
        self.time = []

        # Основные макропоказатели
        self.gdp = []
        self.gdp_growth = []
        self.consumption = []
        self.investment = []
        self.gov_spending = []
        self.net_exports = 0  # для замкнутой экономики = 0

        # Рынок труда
        self.employment = []
        self.unemployment_rate = []
        self.labor_force = []
        self.wage_rate = []

        # Цены и инфляция
        self.price_level = []
        self.inflation = []
        self.markup_avg = []

        # Финансовый сектор
        self.money_supply = []
        self.total_credit = []
        self.total_deposits = []
        self.interest_rate = []
        self.bank_profits = []

        self.gov_tax_revenue = []
        self.gov_benefit_payments = []
        self.gov_budget_balance = []
        self.gov_debt = []

        # Фирмы и производство
        self.n_firms_total = []
        self.n_firms_k = []
        self.n_firms_c = []
        self.bankruptcies_total = []
        self.bankruptcies_k = []
        self.bankruptcies_c = []

        # Распределение доходов
        self.profit_share = []  # доля прибыли в GDP
        self.wage_share = []  # доля зарплат в GDP
        self.gini_coefficient = []  # коэффициент Джини

        # Неравенство фирм
        self.firm_size_gini = []
        self.productivity_dispersion = []

        # Кризисные индикаторы
        self.crisis_dummy = []  # 1 если кризис (growth < -3%)
        self.recession_dummy = []  # 1 если рецессия (growth < 0%)

    def to_dict(self) -> Dict[str, List]:
        """Преобразовать всю статистику в словарь"""
        return {
            # Время
            'time': self.time,

            # Основные макропоказатели
            'gdp': self.gdp,
            'gdp_growth': self.gdp_growth,
            'consumption': self.consumption,
            'investment': self.investment,
            'gov_spending': self.gov_spending,

            # Рынок труда
            'employment': self.employment,
            'unemployment_rate': self.unemployment_rate,
            'wage_rate': self.wage_rate,

            # Цены
            'price_level': self.price_level,
            'inflation': self.inflation,
            'markup_avg': self.markup_avg,

            # Финансы
            'total_credit': self.total_credit,
            'total_deposits': self.total_deposits,
            'interest_rate': self.interest_rate,
            'bank_profits': self.bank_profits,

            # Госфинансы
            'gov_tax_revenue': self.gov_tax_revenue,
            'gov_benefit_payments': self.gov_benefit_payments,
            'gov_budget_balance': self.gov_budget_balance,
            'gov_debt': self.gov_debt,

            # Фирмы
            'n_firms_total': self.n_firms_total,
            'bankruptcies_total': self.bankruptcies_total,

            # Распределение
            'profit_share': self.profit_share,
            'wage_share': self.wage_share,
            'gini_coefficient': self.gini_coefficient,

            # Кризисы
            'crisis_dummy': self.crisis_dummy,
            'recession_dummy': self.recession_dummy,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Преобразовать в pandas DataFrame"""
        return pd.DataFrame(self.to_dict())

    def print_latest(self, n_last=5):
        """Вывести последние n наблюдений"""
        df = self.to_dataframe()
        print("\n=== МАКРОЭКОНОМИЧЕСКАЯ СТАТИСТИКА ===")
        print(df.tail(n_last).to_string())

    def summary_statistics(self) -> Dict[str, Any]:
        """Рассчитать сводную статистику"""
        df = self.to_dataframe()

        # Базовые статистики
        stats = {
            'mean_gdp_growth': df['gdp_growth'].mean(),
            'std_gdp_growth': df['gdp_growth'].std(),
            'mean_unemployment': df['unemployment_rate'].mean(),
            'min_unemployment': df['unemployment_rate'].min(),
            'max_unemployment': df['unemployment_rate'].max(),
            'mean_inflation': df['inflation'].mean(),
            'crisis_frequency': df['crisis_dummy'].mean() if len(df) > 0 else 0,
            'recession_frequency': df['recession_dummy'].mean() if len(df) > 0 else 0,
            'mean_profit_share': df['profit_share'].mean(),
            'mean_wage_share': df['wage_share'].mean(),
            'mean_gini': df['gini_coefficient'].mean(),
        }
        return stats


    def plot(self, show_plots=False):
            """
            Сохраняет графики макроэкономических показателей в папку 'Plots'

            Parameters:
            show_plots (bool): если True, также показывает графики на экране
            """
            # Создаем папку для графиков, если её нет
            os.makedirs('Plots', exist_ok=True)

            # Проверяем, есть ли данные
            if len(self.time) == 0:
                print("Нет данных для построения графиков")
                return

            # Конвертируем в DataFrame для удобства
            df = self.to_dataframe()

            # 1. ОСНОВНЫЕ МАКРОПОКАЗАТЕЛИ
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Основные макроэкономические показатели', fontsize=16)

            # GDP
            axes[0, 0].plot(df['time'], df['gdp'], 'b-', linewidth=2)
            axes[0, 0].set_title('ВВП')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('ВВП')
            axes[0, 0].grid(True, alpha=0.3)

            # Рост GDP
            axes[0, 1].plot(df['time'], df['gdp_growth'], 'g-', linewidth=2)
            axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[0, 1].set_title('Рост ВВП (%)')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('%')
            axes[0, 1].grid(True, alpha=0.3)

            # Компоненты GDP
            axes[1, 0].plot(df['time'], df['consumption'], 'b-', label='Потребление', linewidth=2)
            axes[1, 0].plot(df['time'], df['investment'], 'r-', label='Инвестиции', linewidth=2)
            axes[1, 0].plot(df['time'], df['gov_spending'], 'g-', label='Госрасходы', linewidth=2)
            axes[1, 0].set_title('Компоненты ВВП')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Значение')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

            # Кризисные индикаторы
            axes[1, 1].fill_between(df['time'], 0, df['recession_dummy'],
                                    alpha=0.3, color='orange', label='Рецессия')
            axes[1, 1].fill_between(df['time'], 0, df['crisis_dummy'],
                                    alpha=0.5, color='red', label='Кризис')
            axes[1, 1].set_title('Кризисные периоды')
            axes[1, 1].set_xlabel('Период')
            axes[1, 1].set_ylabel('Индикатор')
            axes[1, 1].set_ylim([0, 1.1])
            axes[1, 1].legend()

            plt.tight_layout()
            plt.savefig('Plots/macro_main.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 2. РЫНОК ТРУДА
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Рынок труда', fontsize=16)

            # Занятость
            axes[0, 0].plot(df['time'], df['employment'], 'b-', linewidth=2)
            axes[0, 0].set_title('Занятость')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('Количество работников')
            axes[0, 0].grid(True, alpha=0.3)

            # Безработица
            axes[0, 1].plot(df['time'], df['unemployment_rate'] * 100, 'r-', linewidth=2)
            axes[0, 1].set_title('Уровень безработицы (%)')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('%')
            axes[0, 1].grid(True, alpha=0.3)

            # Зарплата
            axes[1, 0].plot(df['time'], df['wage_rate'], 'g-', linewidth=2)
            axes[1, 0].set_title('Ставка заработной платы')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Зарплата')
            axes[1, 0].grid(True, alpha=0.3)

            # Инфляция и зарплата (нормированные)
            if len(df) > 1:
                wage_norm = df['wage_rate'] / df['wage_rate'].iloc[0]
                price_norm = df['price_level'] / df['price_level'].iloc[0]
                axes[1, 1].plot(df['time'], wage_norm, 'g-', label='Зарплата (норм.)', linewidth=2)
                axes[1, 1].plot(df['time'], price_norm, 'b-', label='Цены (норм.)', linewidth=2)
                axes[1, 1].set_title('Реальная зарплата')
                axes[1, 1].set_xlabel('Период')
                axes[1, 1].set_ylabel('Индекс (1 = начальный период)')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/labor_market.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 3. ЦЕНЫ И ИНФЛЯЦИЯ
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Цены и инфляция', fontsize=16)

            # Уровень цен
            axes[0, 0].plot(df['time'], df['price_level'], 'b-', linewidth=2)
            axes[0, 0].set_title('Уровень цен')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('Цена')
            axes[0, 0].grid(True, alpha=0.3)

            # Инфляция
            axes[0, 1].plot(df['time'], df['inflation'], 'r-', linewidth=2)
            axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
            axes[0, 1].set_title('Инфляция (%)')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('%')
            axes[0, 1].grid(True, alpha=0.3)

            # Средняя маржа
            axes[1, 0].plot(df['time'], df['markup_avg'], 'g-', linewidth=2)
            axes[1, 0].set_title('Средняя маржа C-фирм')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Маржа')
            axes[1, 0].grid(True, alpha=0.3)

            # Цена и зарплата
            axes[1, 1].plot(df['time'], df['price_level'], 'b-', label='Цены', linewidth=2)
            axes[1, 1].plot(df['time'], df['wage_rate'], 'g-', label='Зарплата', linewidth=2)
            axes[1, 1].set_title('Цены vs Зарплата')
            axes[1, 1].set_xlabel('Период')
            axes[1, 1].set_ylabel('Значение')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/prices.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 4. ФИНАНСОВЫЙ СЕКТОР
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Финансовый сектор', fontsize=16)

            # Кредит и депозиты
            axes[0, 0].plot(df['time'], df['total_credit'], 'r-', label='Кредиты', linewidth=2)
            axes[0, 0].plot(df['time'], df['total_deposits'], 'g-', label='Депозиты', linewidth=2)
            axes[0, 0].set_title('Кредиты и депозиты')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('Значение')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            # Процентная ставка
            axes[0, 1].plot(df['time'], df['interest_rate'] * 100, 'b-', linewidth=2)
            axes[0, 1].set_title('Процентная ставка (%)')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('%')
            axes[0, 1].grid(True, alpha=0.3)

            # Прибыль банка
            axes[1, 0].plot(df['time'], df['bank_profits'], 'm-', linewidth=2)
            axes[1, 0].set_title('Прибыль банка')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Прибыль')
            axes[1, 0].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/financial.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 5. ГОСУДАРСТВЕННЫЕ ФИНАНСЫ
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Государственные финансы', fontsize=16)

            # Налоги и пособия
            axes[0, 0].plot(df['time'], df['gov_tax_revenue'], 'g-', label='Налоги', linewidth=2)
            axes[0, 0].plot(df['time'], df['gov_benefit_payments'], 'r-', label='Пособия', linewidth=2)
            axes[0, 0].set_title('Налоги и пособия')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('Значение')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            # Бюджетный баланс
            axes[0, 1].plot(df['time'], df['gov_budget_balance'], 'b-', linewidth=2)
            axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
            axes[0, 1].fill_between(df['time'], 0, df['gov_budget_balance'],
                                    where=(df['gov_budget_balance'] > 0),
                                    color='green', alpha=0.3, label='Профицит')
            axes[0, 1].fill_between(df['time'], 0, df['gov_budget_balance'],
                                    where=(df['gov_budget_balance'] < 0),
                                    color='red', alpha=0.3, label='Дефицит')
            axes[0, 1].set_title('Бюджетный баланс')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('Баланс')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            # Государственный долг
            axes[1, 0].plot(df['time'], df['gov_debt'], 'r-', linewidth=2)
            axes[1, 0].set_title('Государственный долг')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Долг')
            axes[1, 0].grid(True, alpha=0.3)

            # Долг к ВВП
            if df['gdp'].iloc[-1] > 0:
                debt_to_gdp = df['gov_debt'] / df['gdp'] * 100
                axes[1, 1].plot(df['time'], debt_to_gdp, 'm-', linewidth=2)
                axes[1, 1].set_title('Долг к ВВП (%)')
                axes[1, 1].set_xlabel('Период')
                axes[1, 1].set_ylabel('%')
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/government.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 6. РАСПРЕДЕЛЕНИЕ И НЕРАВЕНСТВО
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Распределение доходов и неравенство', fontsize=16)

            # Доли прибыли и зарплат
            axes[0, 0].plot(df['time'], df['profit_share'] * 100, 'r-', label='Прибыль', linewidth=2)
            axes[0, 0].plot(df['time'], df['wage_share'] * 100, 'b-', label='Зарплаты', linewidth=2)
            axes[0, 0].set_title('Доли в ВВП (%)')
            axes[0, 0].set_xlabel('Период')
            axes[0, 0].set_ylabel('%')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            # Коэффициент Джини
            axes[0, 1].plot(df['time'], df['gini_coefficient'], 'g-', linewidth=2)
            axes[0, 1].set_title('Коэффициент Джини')
            axes[0, 1].set_xlabel('Период')
            axes[0, 1].set_ylabel('Джини')
            axes[0, 1].grid(True, alpha=0.3)

            # Количество фирм
            axes[1, 0].plot(df['time'], df['n_firms_total'], 'b-', label='Всего', linewidth=2)
            axes[1, 0].set_title('Количество фирм')
            axes[1, 0].set_xlabel('Период')
            axes[1, 0].set_ylabel('Количество')
            axes[1, 0].grid(True, alpha=0.3)

            # Банкротства
            axes[1, 1].plot(df['time'], df['bankruptcies_total'], 'r-', linewidth=2)
            axes[1, 1].set_title('Банкротства')
            axes[1, 1].set_xlabel('Период')
            axes[1, 1].set_ylabel('Количество')
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/distribution.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            # 7. ОБЩИЙ ГРАФИК (все основные показатели)
            fig, ax = plt.subplots(figsize=(15, 8))

            # Нормируем показатели для сравнения
            norm_gdp = df['gdp'] / df['gdp'].iloc[0] if df['gdp'].iloc[0] > 0 else df['gdp']
            norm_emp = df['employment'] / df['employment'].iloc[0] if df['employment'].iloc[0] > 0 else df['employment']
            norm_wage = df['wage_rate'] / df['wage_rate'].iloc[0] if df['wage_rate'].iloc[0] > 0 else df['wage_rate']

            ax.plot(df['time'], norm_gdp, 'b-', label='ВВП (норм.)', linewidth=2)
            ax.plot(df['time'], norm_emp, 'g-', label='Занятость (норм.)', linewidth=2)
            ax.plot(df['time'], norm_wage, 'r-', label='Зарплата (норм.)', linewidth=2)
            ax.set_title('Динамика основных показателей (нормировано)', fontsize=14)
            ax.set_xlabel('Период')
            ax.set_ylabel('Индекс (1 = начальный период)')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Plots/all_indicators.png', dpi=300, bbox_inches='tight')
            if show_plots:
                plt.show()
            else:
                plt.close()

            print(f"Графики сохранены в папку 'Plots/'")

            # Возвращаем словарь с последними значениями
            # return self.get_current_stats()


# ===========================================
# MAIN MODEL
# ===========================================
class KeynesSchumpeterModel(mesa.Model):
    """
    Main model class coordinating all agents.
    """

    def __init__(self,
                 # Firm counts
                 N_k_firms=50, N_c_firms=200, N_households=5000,

                 # Technology parameters
                 nu=0.04, xi=0.5, zeta1=0.3, zeta2=0.3,
                 alpha1=3, beta1=3, x1_low=-0.15, x1_high=0.15,

                 # Market parameters
                 zeta1_market=1.0, zeta2_market=1.0, chi=1.0, nu_market=0.1,
                 tau=0.1, mu0=0.2, mu1=0.2,

                 # Financial parameters
                 lambda_=1.0, k=10.0, r=0.01, psi_D=0.5, psi_L=0.5,

                 # Labor market
                 wage=1.0, psi1=1.0, psi2=0.0, psi3=0.02,  # wage equation params

                 # Fiscal policy
                 tr=0.3,  # tax rate on wages
                 tr_firm=0.4,  # tax rate on profits
                 wu=0.5,  # unemployment benefit rate
                 tax_on_wages=True,
                 g = 0.1,
                 b = 3,
                 eta = 3,

                 # Other
                 advertising_prob=1):

        super().__init__()

        # Store parameters
        self.N_k_firms = N_k_firms
        self.N_c_firms = N_c_firms
        self.N_households = N_households

        # Technology parameters
        self.nu = nu
        self.xi = xi
        self.zeta1 = zeta1
        self.zeta2 = zeta2
        self.alpha1 = alpha1
        self.beta1 = beta1
        self.x1_low = x1_low
        self.x1_high = x1_high

        # Market parameters
        self.zeta1 = zeta1_market
        self.zeta2 = zeta2_market
        self.chi = chi
        self.nu = nu_market
        self.tau = tau
        self.mu0 = mu0
        self.mu1 = mu1

        # Financial parameters
        self.lambda_ = lambda_
        self.k = k
        self.r = r
        self.psi_D = psi_D
        self.psi_L = psi_L

        # Labor market
        self.wage = wage
        self.psi1 = psi1
        self.psi2 = psi2
        self.psi3 = psi3

        # Fiscal policy
        self.tr = tr
        self.tr_firm = tr_firm
        self.wu = wu
        self.tax_on_wages = tax_on_wages

        # Other
        self.b = b
        self.advertising_prob = advertising_prob

        # Time
        self.time = 0

        # Aggregate variables
        self.GDP = 0.0
        self.GDP_history = []
        self.unemployment_rate = 0.0
        self.unemployment_history = []
        self.E_avg = 0.0
        self.stats = MacroStatistics()
        self.current_period = 0

        # История для расчетов
        self.gdp_growth_history = []
        # Create agents
        self.create_agents()
        self.g = g
        self.eta = eta
    def create_agents(self):
        """Create all agents"""
        # K-firms
        self.k_firms = [Kfirm(i, self) for i in range(self.N_k_firms)]

        # C-firms
        offset = self.N_k_firms
        self.c_firms = [Cfirm(offset + i, self) for i in range(self.N_c_firms)]
        self.firms = self.c_firms + self.k_firms

        # Households
        offset += self.N_c_firms
        self.households = [Household(offset + i, self) for i in range(self.N_households)]

        # Bank
        self.bank = Bank(self)

        # Government
        self.government = Government(self)

    # === 3. C-фирмы (главный сектор) ===
    def labor_market_step(self):

        # --- 1. Список безработных ---
        unemployed = [h for h in self.households if not h.employed]
        random.shuffle(unemployed)

        # --- 2. K-фирмы ---
        for firm in self.k_firms:
            print('ФИрма', firm.id)
            print('ORDERS RECEIVED', firm.orders_received )
            Qd = sum([order[1] for order in firm.orders_received])
            desired = int(Qd / max(firm.B, 1e-6))
            current = len(firm.workers)
            print('Желаемое количество', desired)
            print('Имеющееся', current)
            if desired > current:
                to_hire = desired - current
                for _ in range(min(to_hire, len(unemployed))):
                    h = unemployed.pop()
                    h.employed = True
                    h.employer_id = firm.id
                    firm.workers.append(h)
                    h.wage = self.wage

            elif desired < current:
                to_fire = current - desired
                for _ in range(to_fire):
                    h = firm.workers.pop()
                    h.employed = False
                    h.employer_id = None
                    unemployed.append(h)
                    h.wage = 0

        # --- 3. C-фирмы ---
        for firm in self.c_firms:
            print('ФИрма', firm.id)
            desired = int(np.ceil(firm.desired_output() / max(firm.A, 1e-6)))
            current = len(firm.workers)
            print('Желаемое количество', desired)
            print('Имеющееся', current)

            if firm.credit_rationed:
                desired = int(desired * 0.8)

            if desired > current:
                to_hire = desired - current
                for _ in range(min(to_hire, len(unemployed))):
                    h = unemployed.pop()
                    h.employed = True
                    h.employer_id = firm.id
                    firm.workers.append(h)
                    h.wage = self.wage

            elif desired < current:
                to_fire = current - desired
                for _ in range(to_fire):
                    h = firm.workers.pop()
                    h.employed = False
                    h.employer_id = None
                    unemployed.append(h)
                    h.wage = 0

        # --- 4. Безработица ---
        self.unemployment_rate = len(unemployed) / len(self.households)
        self.unemployment_history.append(self.unemployment_rate)

    def wage_setting_step(self):
        """Equation (8): Update wage based on productivity, CPI, unemployment"""
        if len(self.GDP_history) < 2:
            return

        # Calculate average productivity
        employed = len(self.households) * (1 - self.unemployment_rate)
        if employed == 0:
            return
        productivity = sum(f.revenue for f in self.c_firms + self.k_firms) / employed
        print('==============SALES K_firm:==================', sum(f.sales for f in self.c_firms + self.k_firms ))
        #productivity = self.GDP / employed
        prev_employed = len(self.households) * (1 - self.unemployment_history[-2])
        if prev_employed == 0:
            return

        prev_productivity = self.GDP_history[-2] / prev_employed
        print('GDP', self.GDP)
        print('GDP_prev', self.GDP_history[-2] )
        productivity_growth = (productivity - prev_productivity) / prev_productivity

        # CPI change (simplified - use average price change)
        avg_price = np.mean([f.price for f in self.c_firms]) if self.c_firms else 1.0
        prev_avg_price = 1.0  # would need to track
        cpi_growth = 0.0  # simplified

        # Unemployment change
        u_growth = (self.unemployment_rate - self.unemployment_history[-2]) / max(self.unemployment_history[-2], 1e-6)

        # Update wage
        print('productivity_growth:', productivity_growth)
        multiplier = max(0.95, min(1.05, (1 + self.psi1 * productivity_growth +
                      self.psi2 * cpi_growth +
                      self.psi3 * u_growth)))
        self.wage *= multiplier

    def consumption_goods_market_step(self):
        """Step 6: Run consumption goods market"""
        # Calculate competitiveness for each firm
        for firm in self.c_firms:
            firm.compute_competitiveness()

        # Calculate average competitiveness
        all_E = [f.E for f in self.c_firms]
        self.E_avg = np.mean(all_E) if all_E else 0

        # Calculate total consumption demand
        total_demand = sum(h.consume() for h in self.households)
        print('Совокупный спрос:', total_demand)
        print('Общие оставшиеся запасы:', sum(c.inventory for c in self.c_firms))



        # Update market shares
        for firm in self.c_firms:

            firm.update_market_share()

        # Normalize market shares
        total_f = sum(f.f for f in self.c_firms)
        for firm in self.c_firms:
            firm.f /= total_f

        # Update markups and prices for next period
        for firm in self.c_firms:
            firm.update_markup()
            firm.update_price()
            print('Новая цена:', firm.price)

    def capital_goods_market_step(self):
        """
        Единый рынок капитальных товаров:
        - Производство
        - Оплата
        - Получение станков (в том же периоде)
        """
        print(f"\n--- Рынок капитальных товаров (период {self.current_period}) ---")

        # 1. K-фирмы производят по заказам
        # for k_firm in self.k_firms:
        #     k_firm.produce()
        #     print(f"K-firm {k_firm.id}: производство={k_firm.production}")

        # 2. Обрабатываем заказы C-фирм
        total_investment = 0

        for c_firm in self.c_firms:
            for order in c_firm.investment_orders:
                supplier_id, quantity, total_cost = order
                k_firm = next((k for k in self.k_firms if k.id == supplier_id), None)

                if k_firm and k_firm.machines_available > 0:
                    # Сколько станков реально получит
                    delivered = min(quantity, k_firm.machines_available)

                    if delivered > 0:
                        # 1. C-фирма получает станки
                        unit_cost = total_cost / quantity if quantity > 0 else 0
                        for _ in range(int(delivered)):
                            c_firm.machines.append((k_firm.A, unit_cost, 0))
                        c_firm.capital_stock += delivered
                        k_firm.historical_clients.add(c_firm)

                        # 2. C-фирма платит
                        actual_cost = delivered * (total_cost / quantity)
                        c_firm.net_worth -= actual_cost

                        # 3. K-фирма получает деньги
                        k_firm.revenue += actual_cost
                        k_firm.sales += delivered

                        # 4. Уменьшаем доступное производство
                        k_firm.machines_available -= delivered

                        print(
                            f"  C-firm {c_firm.id}: заказала {quantity} у K-firm {k_firm.id}, получила {delivered}, заплатила {actual_cost:.2f}")
                        total_investment += actual_cost

                # Если поставщик исчез или ничего не произвел - заказ аннулируется

            # Очищаем заказы после обработки
            c_firm.investment_orders = []

        print(f"Всего инвестиций: {total_investment}")

    def financial_step(self):
        """Step 7: Firms update finances, repay loans"""
        # K-firms produce and update finances
        for firm in self.k_firms:
            firm.update_finances()

        # C-firms update finances
        for firm in self.c_firms:
            firm.update_finances()

        # Bank updates
        #self.bank.collect_deposits()
       # self.bank.allocate_credit()

    def government_step(self):
        """Government collects taxes and pays benefits"""
        # Households pay taxes
        for h in self.households:
            h.pay_taxes()


        # Government collects and pays
        self.government.collect_taxes()
        self.government.pay_benefits()
        self.government.update_budget()

    def entry_exit_step(self):
        bankruptcies = 0
        for firm in self.k_firms + self.c_firms:
            if firm.check_bankruptcy():
                bankruptcies += 1
                print(f"Период {self.current_period}: Фирма {firm.id} банкрот")
                firm.reset_as_entrant()
        if bankruptcies > 0:
            print(f"Всего банкротств: {bankruptcies}")

    def investment_delivery_step(self):
        """Step 9: Deliver machines for next period"""
        for firm in self.c_firms:
            firm.receive_machines()

    def calculate_aggregates(self):
        """Calculate macroeconomic aggregates"""
        # GDP = sum of all firm outputs
        k_output = sum(f.production * f.price for f in self.k_firms)
        c_sales = sum(f.sales * f.price for f in self.c_firms)
        self.GDP = k_output + c_sales
        self.GDP_history.append(self.GDP)

    def collect_macro_statistics(self):
        """Сбор всех макроэкономических показателей"""

        # ---- Основные агрегаты ----
        total_consumption = sum(h.consumption for h in self.households)
        total_investment = sum(f.investment_cost() for f in self.c_firms)
        total_gov = self.government.benefit_payments

        # GDP через расходы
        gdp_expenditure = total_consumption + total_investment + total_gov

        # GDP через выпуск
        k_output_value = sum(f.production * f.price for f in self.k_firms)
        c_output_value = sum(f.sales * f.price for f in self.c_firms)
        gdp_output = k_output_value + c_output_value

        # Используем среднее для надежности
        gdp = (gdp_expenditure + gdp_output) / 2

        # ---- Рост GDP ----
        if len(self.stats.gdp) > 0:
            prev_gdp = self.stats.gdp[-1]
            if prev_gdp > 0:
                gdp_growth = (gdp - prev_gdp) / prev_gdp * 100  # в процентах
            else:
                gdp_growth = 0
        else:
            gdp_growth = 0

        # Кризисные индикаторы
        crisis = 1 if gdp_growth < -3 else 0
        recession = 1 if gdp_growth < 0 else 0

        # ---- Рынок труда ----
        employed = sum(1 for h in self.households if h.employed)
        labor_force = len(self.households)
        unemployment = (labor_force - employed) / labor_force if labor_force > 0 else 1

        # ---- Цены ----
        avg_price = np.mean([f.price for f in self.c_firms]) if self.c_firms else 1
        if len(self.stats.price_level) > 0:
            prev_price = self.stats.price_level[-1]
            inflation = (avg_price - prev_price) / prev_price * 100 if prev_price > 0 else 0
        else:
            inflation = 0

        avg_markup = np.mean([f.mu for f in self.c_firms]) if self.c_firms else 0

        # ---- Финансы ----
        total_credit = sum(f.debt for f in self.c_firms + self.k_firms)
        total_deposits = sum(f.net_worth for f in self.c_firms + self.k_firms)

        # ---- Государственные финансы ----
        tax_revenue = self.government.tax_revenue
        benefit_payments = self.government.benefit_payments
        budget_balance = self.government.budget_balance
        gov_debt = self.government.debt

        # ---- Фирмы ----
        n_k = len(self.k_firms)
        n_c = len(self.c_firms)
        n_total = n_k + n_c

        # Банкротства (считаем через reset_as_entrant, упрощенно)
        # В реальности нужно отслеживать отдельно

        # ---- Распределение доходов ----
        total_profits = sum(f.profit for f in self.k_firms + self.c_firms if f.profit > 0)
        len_workers = sum(len(f.workers) for f in self.k_firms + self.c_firms)
        print('len_workers', len_workers)
        total_wages = sum(len(f.workers) * self.wage for f in self.k_firms + self.c_firms)
        print(total_wages)
        profit_share = total_profits / gdp if gdp > 0 else 0
        wage_share = total_wages / gdp if gdp > 0 else 0

        # ---- Коэффициент Джини для доходов домохозяйств ----
        incomes = [h.wage_income + h.benefit_income for h in self.households]
        incomes.sort()
        n = len(incomes)
        if n > 0 and sum(incomes) > 0:
            # Упрощенный расчет Джини
            cum_y = np.cumsum(incomes)
            sum_cum_y = np.sum(cum_y)
            gini = (n + 1 - 2 * sum_cum_y / cum_y[-1]) / n if cum_y[-1] > 0 else 0
        else:
            gini = 0

        # ---- Добавление в статистику ----
        self.stats.time.append(self.current_period)
        self.stats.gdp.append(gdp)
        self.stats.gdp_growth.append(gdp_growth)
        self.stats.consumption.append(total_consumption)
        self.stats.investment.append(total_investment)
        self.stats.gov_spending.append(total_gov)

        self.stats.employment.append(employed)
        self.stats.unemployment_rate.append(unemployment)
        self.stats.labor_force.append(labor_force)
        self.stats.wage_rate.append(self.wage)

        self.stats.price_level.append(avg_price)
        self.stats.inflation.append(inflation)
        self.stats.markup_avg.append(avg_markup)

        self.stats.total_credit.append(total_credit)
        self.stats.total_deposits.append(total_deposits)
        self.stats.interest_rate.append(self.r)
        self.stats.bank_profits.append(self.bank.profits)

        self.stats.gov_tax_revenue.append(tax_revenue)
        self.stats.gov_benefit_payments.append(benefit_payments)
        self.stats.gov_budget_balance.append(budget_balance)
        self.stats.gov_debt.append(gov_debt)

        self.stats.n_firms_total.append(n_total)
        # Упрощенно: считаем что все фирмы выжили
        self.stats.bankruptcies_total.append(0)

        self.stats.profit_share.append(profit_share)
        self.stats.wage_share.append(wage_share)
        self.stats.gini_coefficient.append(gini)

        self.stats.crisis_dummy.append(crisis)
        self.stats.recession_dummy.append(recession)

        # # Обновляем GDP для модели
        # self.GDP = gdp
        # self.GDP_history.append(gdp)

    def reset_period_variables(self):
        for f in self.c_firms:
            f.reset_period_variables()
        for f in self.k_firms:
            f.reset_period_variables()
        for h in self.households:
            h.reset_period_variables()

    def get_current_stats(self) -> Dict[str, Any]:
        """Получить текущие показатели"""
        if len(self.stats.time) == 0:
            return {}

        last_idx = -1
        return {
            'period': self.stats.time[last_idx],
            'gdp': self.stats.gdp[last_idx],
            'gdp_growth': self.stats.gdp_growth[last_idx],
            'unemployment': self.stats.unemployment_rate[last_idx],
            'inflation': self.stats.inflation[last_idx],
            'profit_share': self.stats.profit_share[last_idx],
            'wage_share': self.stats.wage_share[last_idx],
            'gini': self.stats.gini_coefficient[last_idx],
            'crisis': self.stats.crisis_dummy[last_idx] == 1,
            'recession': self.stats.recession_dummy[last_idx] == 1,
        }

    def print_current_stats(self):
        """Вывести текущую статистику"""
        stats = self.get_current_stats()
        if not stats:
            return

        print(f"\n=== ПЕРИОД {stats['period']} ===")
        print(f"GDP: {stats['gdp']:.2f}")
        print(f"Рост GDP: {stats['gdp_growth']:.2f}%")
        print(f"Безработица: {stats['unemployment'] * 100:.1f}%")
        print(f"Инфляция: {stats['inflation']:.2f}%")
        print(f"Доля прибыли: {stats['profit_share'] * 100:.1f}%")
        print(f"Доля зарплат: {stats['wage_share'] * 100:.1f}%")
        print(f"Коэф. Джини: {stats['gini']:.3f}")
        print(f"Кризис: {'ДА' if stats['crisis'] else 'нет'}")

    def step(self):
        self.reset_period_variables()
        self.current_period += 1
        print(f'========== {self.current_period} PERIOD =================')

        # Step 2: K-firms R&D and advertising
        for firm in self.k_firms:
            firm.step()

        # Step 3: C-firms make plans
        for firm in self.c_firms:
            firm.step()


        # Step 4: Bank allocates credit
        #self.bank.allocate_credit()

        # Step 5: Labor market
        self.labor_market_step()

        # --- ДОБАВИТЬ ПРОИЗВОДСТВО ---
        for firm in self.c_firms + self.k_firms:
            firm.produce()
            for h in firm.workers:
                h.receive_wage(self.wage)
                h.cash += self.wage

        # Pay wages

        # Step 6: Consumption goods market
        self.consumption_goods_market_step()
        self.capital_goods_market_step()

        # Step 7: Firms update finances
        self.financial_step()

        # Government
        self.government_step()

        # Step 9: Machines delivered
        #self.investment_delivery_step()

        # Calculate aggregates
        self.calculate_aggregates()

        # Update wage
        #if self.current_period > 10:
        self.wage_setting_step()

        # Statistics and exit
        self.collect_macro_statistics()
        self.entry_exit_step()
        print('Зарплаты;', self.wage)
        print(
            sum(c.revenue for c in self.c_firms),
            sum(k.revenue for k in self.k_firms),
            sum(h.wage_income for h in self.households)
        )
        if self.current_period % 10 == 0:
            self.print_current_stats()
            print(f"\nПериод {self.current_period}")

            # C-фирмы: ключевые показатели
            c_desired_out = [f.desired_output() for f in self.c_firms if len(f.workers) > 0 ]
            c_sales = [f.sales for f in self.c_firms]
            c_inventory = [f.inventory for f in self.c_firms]
            c_expected = [f.desired_demand if f.demand_history else 0 for f in self.c_firms]
            c_f = [f.f for f in self.c_firms]


            print(f"Живые C-фирмы: {len([f for f in self.c_firms if f.net_worth > 0])}")
            print(
                f"Сред desired_output у активных C: {np.mean(c_desired_out):.2f} (макс {max(c_desired_out, default=0):.2f})")
            print(f"Сред sales у C-фирм: {np.mean(c_sales):.2f}")
            print(f"Сред inventory у C: {np.mean(c_inventory):.2f}")
            print(f"Сред expected demand: {np.mean(c_expected):.2f}")
            print(f"Максимальная рыночная доля f: {np.max(c_f):.6f}")

            total_cons = sum(h.consumption for h in self.households)
            print(f"Общее потребление домохозяйств: {total_cons:.2f}")
            if self.current_period % 20 == 0:
                unsatisfied_total = sum(f.unsatisfied_demand for f in self.c_firms)
                prod_total = sum(f.production for f in self.c_firms)
                workers_c = sum(len(f.workers) for f in self.c_firms)
                print(f"Unsatisfied demand total: {unsatisfied_total:.2f}")
                print(f"Total production C-sector: {prod_total:.2f}")
                print(f"Total workers in C-firms: {workers_c}")
                print(f"Total sales C-sector: {sum(f.sales for f in self.c_firms):.2f}")