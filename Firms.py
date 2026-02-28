import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
import mesa
from datetime import datetime, timedelta
import random
from scipy.stats import beta
from Households import Household
from Gov_Bank import Government, Bank
from collections import Counter


class Kfirm(mesa.Agent):
    """
    Capital-good firm.
    Produces machine tools with productivity A (for user) and B (for producer).
    Invests in R&D (innovation and imitation).
    """

    def __init__(self, firm_id, model):
        super().__init__(firm_id, model)
        self.id = firm_id

        # Technology: (A = user productivity, B = own production efficiency)
        self.A = 1.0 #np.random.lognormal(mean=0, sigma=0.5)
        self.B = 1.0 #np.random.lognormal(mean=0, sigma=0.5)
        self.tau = 1  # technology vintage
        self.sales_demand = 0.0  # спрос текущего периода (value)
        self.sales_demand_prev = 1.0
        self.sales = 1.0
        # Economic variables
        self.revenue = 0.0
        self.revenue_prev = self.revenue
        self.price = 100.0
        self.cost = 1.0
        self.workers = []
        self.net_worth = 100.0
        self.debt = 0.0
        self.production = 0.0
        self.profit = 0.0
        self.taxes_paid = 0.0
        # R&D results
        self.A_innov = self.A
        self.B_innov = self.B
        self.A_im = self.A
        self.B_im = self.B
        self.machines_available = 0.0

        # Orders received
        self.orders_received = []  # (c_firm_id, quantity, total_value)


    def update_cost_and_price(self):
        """Equations (10) and (11): c_i = w/B_i, p_i = (1+μ1)c_i"""
        self.cost = self.model.wage / max(self.B, 1e-6)
        self.price = (1 + self.model.mu1) * self.cost

    def perform_r_and_d(self):
        """Equations (12), (13), (14): Innovation and imitation"""
        # Equation (12): R&D spending = ν * past sales
        RD_exp = self.model.nu * self.revenue_prev

        # Split between innovation and imitation
        IN = self.model.xi * RD_exp
        IM = (1 - self.model.xi) * RD_exp

        # Innovation probability (13)
        theta_in = 1 - np.exp(-self.model.zeta1 * IN)
        if np.random.random() < theta_in:
            xA = np.random.beta(self.model.alpha1, self.model.beta1)
            xB = np.random.beta(self.model.alpha1, self.model.beta1)
            # Scale to support [x1_low, x1_high]
            xA = self.model.x1_low + (self.model.x1_high - self.model.x1_low) * xA
            xB = self.model.x1_low + (self.model.x1_high - self.model.x1_low) * xB
            self.A_innov = self.A * (1 + xA)
            self.B_innov = self.B * (1 + xB)
        else:
            self.A_innov = self.A
            self.B_innov = self.B

        # Imitation probability (14)
        theta_im = 1 - np.exp(-self.model.zeta2 * IM)
        if np.random.random() < theta_im:
            # Copy from competitor based on technological distance
            competitors = [a for a in self.model.k_firms if a.id != self.id]
            if competitors:
                # Calculate technological distances
                distances = [np.sqrt((self.A - c.A) ** 2 + (self.B - c.B) ** 2) for c in competitors]
                # Inverse distance weighting (closer = more likely to imitate)
                if sum(distances) > 0:
                    weights = [1 / d if d > 0 else 1 for d in distances]
                    weights = np.array(weights) / sum(weights)
                    other = np.random.choice(competitors, p=weights)
                else:
                    other = np.random.choice(competitors)
                self.A_im = other.A
                self.B_im = other.B
        else:
            self.A_im = self.A
            self.B_im = self.B

        current_price = (1 + self.model.mu1) * (self.model.wage / max(self.B, 1e-6))
        current_consumer_cost = self.model.wage / max(self.A, 1e-6)
        current_score = current_price + self.model.b * current_consumer_cost

        # Инновационная технология
        innov_price = (1 + self.model.mu1) * (self.model.wage / max(self.B_innov, 1e-6))
        innov_consumer_cost = self.model.wage / max(self.A_innov, 1e-6)
        innov_score = innov_price + self.model.b * innov_consumer_cost

        # Имитированная технология
        im_price = (1 + self.model.mu1) * (self.model.wage / max(self.B_im, 1e-6))
        im_consumer_cost = self.model.wage / max(self.A_im, 1e-6)
        im_score = im_price + self.model.b * im_consumer_cost

        # Выбираем технологию с минимальным score
        scores = [current_score, innov_score, im_score]
        technologies = [
            (self.A, self.B),
            (self.A_innov, self.B_innov),
            (self.A_im, self.B_im)
        ]

        best_idx = np.argmin(scores)
        self.A, self.B = technologies[best_idx]

    # Для отладки (можно убрать)
        print(
            f"K-firm {self.id}: выбрана технология {best_idx} (current={current_score:.3f}, innov={innov_score:.3f}, im={im_score:.3f})")

    def send_brochures(self):
        """Advertise to C-firms"""
        if self.model.current_period == 1:
            self.historical_clients = set(random.sample(self.model.c_firms, 10))
        g = self.model.g  # 0 < g < 1
        n_new = int(g * len(self.historical_clients))

        potential = list(set(self.model.c_firms) - self.historical_clients)
        new_clients = random.sample(potential, min(n_new, len(potential)))
        brochure_receivers = self.historical_clients | set(new_clients)

        for c in brochure_receivers:
            c.receive_brochure(self.id, self.A, self.price)

    def produce(self):
        """Produce machines based on orders received"""

        total_orders = sum(order[1] for order in self.orders_received)  # value
        capacity = len(self.workers) * self.B   # value
        self.production = min(total_orders, capacity)
        # IMPORTANT: available machines = total production
        self.machines_available += self.production

        self.orders_received = []
        return self.production

    def receive_order(self, c_firm_id, quantity, total_value):
        """Receive order from C-firm"""
        self.orders_received.append((c_firm_id, quantity, total_value))


    def update_finances(self):
        """Update net worth after production and sales"""
        # Wage cost
        wage_cost = len(self.workers) * self.model.wage

        # Interest on debt
        interest = self.debt * self.model.bank.rL

        # Profit
        self.profit = self.revenue - wage_cost - interest

        # Taxes (if any)
        if self.profit > 0:
            self.taxes_paid = self.profit * self.model.tr_firm
            self.profit -= self.taxes_paid

        # Update net worth
        self.net_worth += self.profit

        # Repay debt if possible
        repayment = min(self.revenue, self.debt)
        self.debt -= repayment

        # Update sales for next period
        self.sales_prev = self.sales
        self.sales = self.revenue

    def check_bankruptcy(self):
        # Банкротство только если отрицательный капитал ИЛИ
        # нулевые продажи в течение нескольких периодов

        # Добавим счетчик плохих периодов
        if not hasattr(self, 'bad_periods'):
            self.bad_periods = 0

        if self.sales < 1e-6:
            self.bad_periods += 1
            if self.bad_periods >= 3:  # 3 периода без продаж
                return True
        else:
            self.bad_periods = 0

        return False

    def reset_period_variables(self):
        self.production = 0
        self.revenue_prev = self.revenue
        self.sales = 0
        self.revenue = 0


    def reset_as_entrant(self):
        """Reset firm as new entrant"""
        if self.model.k_firms:
            template = np.random.choice(self.model.k_firms)
            self.A = 1.0 #template.A * np.random.uniform(0.8, 1.2)
            self.B = 1.0 #template.B * np.random.uniform(0.8, 1.2)
        else:
            self.A = np.random.lognormal(mean=0, sigma=0.5)
            self.B = np.random.lognormal(mean=0, sigma=0.5)
        for worker in self.workers:
            worker.employed = False
            worker.employer_id = None
            worker.wage = 0
        self.net_worth = 50.0
        self.sales = 1.0
        self.sales_prev = 1.0
        self.workers = []
        self.debt = 0.0
        self.update_cost_and_price()

    def step(self):
        """
        Step 2 from timeline: R&D and advertising
        """
        # Update cost and price based on current wage
        self.update_cost_and_price()
        print('ЦЕна за станок:', self.price)

        # Perform R&D
        self.perform_r_and_d()

        # Send brochures to C-firms
        self.send_brochures()


# ===========================================
# CONSUMPTION-GOOD FIRM (C-FIRM)
# ===========================================
class Cfirm(mesa.Agent):
    """
    Consumption-good firm.
    Produces homogeneous good using machines and labor.
    """

    def __init__(self, firm_id, model):
        super().__init__(firm_id, model)
        self.id = firm_id

        # --- Technology ---
        self.machines = []  # list of (A, purchase_price, age)
        self.A = 1.0  # average productivity

        # --- Market variables ---
        self.production = 0.0
        self.f = 1.0 / model.N_c_firms  # market share
        self.f_prev = self.f
        self.f_prev2 = self.f
        self.demand_history = [20.0, 40.0]
        self.demand_prev = 50.0
        self.mu = model.mu0  # markup rate
        self.price = 100.0
        self.unit_cost = 1.0
        self.inventory =  self.demand_prev * model.tau
        self.unsatisfied_demand = 0.0
        self.sales = 0.0
        self.sales_prev = 1.0
        self.E = 0.0  # competitiveness
        self.workers = []
        # --- Financials ---
        self.net_worth = 100.0
        self.debt = 0.0
        self.credit_rationed = False
        self.credit_applied = 0.0
        self.credit_received = 0.0
        self.profit = 0.0
        self.taxes_paid = 0.0
        self.revenue = 0.0
        self.capacity_desired = 0.85

        # --- Investment ---
        self.capital_stock = 0.0  # number of machines
        self.investment_orders = []  # (supplier_id, quantity, total_cost)
        self.expansion_inv = 0
        self.replacement_inv = 0
        self.desired_demand = 0

        # --- Brochures from K-firms ---
        self.brochures = []  # (k_firm_id, A, price)

    # ---------- MARKET COMPETITION ----------
    def compute_competitiveness(self):
        """Competitiveness E_j = -ζ1 * price - ζ2 * unsatisfied_demand"""
        self.E = -self.model.zeta1 * self.price - self.model.zeta2 * self.unsatisfied_demand

    def update_market_share(self):
        """Update market share based on competitiveness"""
        # Calculate average competitiveness (will be set by model)
        E_avg = self.model.E_avg

        # Store previous values
        self.f_prev2 = self.f_prev
        self.f_prev = self.f

        # f(t) = f(t-1) * [1 + χ * (E - E_avg)/|E_avg|]
        if abs(E_avg) > 1e-6:
            self.f *= (1 + self.model.chi * (self.E - E_avg) / abs(E_avg))
        self.f = max(self.f, 1e-6)

    def update_markup(self):
        """μ(t) = μ(t-1) * [1 + ν * (f(t-1)-f(t-2))/f(t-2)]"""
        if self.f_prev2 > 1e-6:
            growth = (self.f_prev - self.f_prev2) / self.f_prev2
            self.mu *= (1 + self.model.nu * growth)
        self.mu = max(self.mu, 0.01)

    def update_price(self):
        """Update price based on current unit cost and markup"""
        # Update average productivity from machines
        a_counts = Counter(m[0] for m in self.machines)  # A: count
        if a_counts:
            total_a = sum(a * count for a, count in a_counts.items())
            self.A = total_a / len(self.machines)
        else:
            self.A = 1.0
        self.unit_cost = self.model.wage / max(self.A, 1e-6)
        self.price = (1 + self.mu) * self.unit_cost

    # ---------- PRODUCTION ----------
    def expected_demand(self):
        """Adaptive expectations: last period's demand"""
        return self.demand_prev

    def desired_output(self):
        """Desired output = expected demand + desired inventories - current inventory"""
        expected = self.expected_demand()
        print(f'expected_demand у фирмы {self.id}: {expected}')
        desired_inv = expected * self.model.tau
        # print('inventory:',  self.inventory)
        # print('desired_output:', expected + desired_inv - self.inventory)
        return max(0, expected + desired_inv - self.inventory)

    def produce(self):
        capacity = len(self.workers) * self.A
        desired_Y = self.desired_output()
        self.production = min(capacity, desired_Y)
        # print(f'Firm {self.id} produced {self.production} items')
        self.inventory += self.production
        return self.production

    # def sell(self, demand):
    #
    #     self.demand_history.append(demand)
    #     if len(self.demand_history) > 2:
    #         self.demand_history.pop(0)
    #
    #     return


    # ---------- INVESTMENT ----------
    def desired_capital(self):
        """Desired capital stock based on desired output"""
        desired_output = self.desired_output()
        return desired_output / self.capacity_desired

    def calculate_investment(self):
        """
        Calculate gross investment = expansion + replacement
        Replacement follows:
        - age scrapping (eta)
        - payback period rule (b)
        """

        # ---------- EXPANSION INVESTMENT ----------
        desired_K = self.desired_capital()
        # print('DESIRED_K', desired_K)
        self.expansion_inv = max(0, desired_K - self.capital_stock)

        # ---------- UPDATE MACHINE AGES ----------
        # machine = (A_old, unit_cost, age)
        updated_machines = []
        for A, cost, age in self.machines:
            updated_machines.append((A, cost, age + 1))
        self.machines = updated_machines

        # ---------- REPLACEMENT INVESTMENT ----------
        self.replacement_inv = 0
        machines_to_keep = []

        # unit cost of new machine
        c_new = self.model.wage / self.A_new

        for A_old, cost_old, age in self.machines:
            c_old = self.model.wage / A_old

            scrap = False

            # (1) AGE-BASED SCRAPPING (η)
            if age >= self.model.eta:
                scrap = True

            # (2) PAYBACK-BASED SCRAPPING (b)
            elif c_old > c_new:
                payback = self.price_new / (c_old - c_new)
                if payback <= self.model.b:
                    scrap = True

            if scrap:
                self.replacement_inv += 1
            else:
                machines_to_keep.append((A_old, cost_old, age))

        # apply scrapping
        self.machines = machines_to_keep

        # ---------- GROSS INVESTMENT ----------
        self.gross_investment = self.expansion_inv + self.replacement_inv
        # print('EXPANSION_INV', self.expansion_inv)
        # print('REPLACEMENT_INV', self.replacement_inv)

        return self.gross_investment


    def choose_supplier(self):
            if not self.brochures:
                return None, None
            best_score = float("inf")
            chosen = None

            for k_firm, A, price in self.brochures:
                unit_cost = self.model.wage / A
                score = price + self.model.b * unit_cost

                if score < best_score:
                    best_score = score
                    chosen = k_firm
                    chosen_price = price
            return chosen, chosen_price

    def place_orders(self):
        """Step 3: C-фирмы РЕГИСТРИРУЮТ желание купить станки (предзаказ)"""
        supplier_id, price = self.choose_supplier()
        # print('supplier_id', supplier_id)

        if supplier_id is None:
            return
        supplier = next((k for k in self.model.k_firms if k.id == supplier_id), None)
        self.A_new = supplier.A
        self.price_new = supplier.price
        total_inv = self.calculate_investment()
        if total_inv <= 0:
            return



        # Просто регистрируем заказ, не проверяем наличие
        total_cost = total_inv * price
        self.investment_orders.append((supplier_id, total_inv, total_cost))

        # Уведомляем K-фирму о поступившем заказе

        supplier.receive_order(self.id, total_inv, total_cost)


    # ---------- FINANCING ----------
    def production_cost(self):
        """Cost of production (wages)"""
        return len(self.workers) * self.model.wage

    def investment_cost(self):
        """Cost of investment orders"""
        return sum(order[2] for order in self.investment_orders)

    def total_expenditure(self):
        """Total expenditure = production + investment"""
        return self.production_cost() + self.investment_cost()

    def need_credit(self):
        """Credit needed if expenditure > net worth"""
        total_cost = self.total_expenditure()
        if total_cost <= self.net_worth:
            return 0
        return total_cost - self.net_worth

    def max_credit(self):
        """Equation (3): Deb_j(t) ≤ λ * S_j(t-1)"""
        return self.model.lambda_ * self.sales_prev

    def apply_for_credit(self):
        """Apply for credit from bank (Step 3)"""
        self.credit_applied = self.need_credit()
        if self.credit_applied > 0:
            return min(self.credit_applied, self.max_credit())
        return 0

    def receive_credit(self, amount):
        """Receive allocated credit from bank (Step 4)"""
        self.credit_received = amount
        self.debt = amount
        self.credit_rationed = (amount < self.credit_applied)

    def update_finances(self):
        """Update net worth after sales (Step 7)"""
        revenue = self.revenue
        wage_cost = len(self.workers) * self.model.wage
        interest = self.debt * self.model.bank.rL

        # УБРАЛИ investment_cost() - деньги уже списаны на рынке!
        self.profit = revenue - wage_cost - interest

        # Taxes on profit
        if self.profit > 0:
            self.taxes_paid = self.profit * self.model.tr_firm
            self.profit -= self.taxes_paid

        # Update net worth
        self.net_worth += self.profit  # net_worth уже уменьшен на рынке

        # Repay debt if possible
        repayment = min(revenue, self.debt)
        self.debt -= repayment

        # Update sales for next period
        self.sales_prev = self.sales

    # ---------- EMPLOYMENT ----------
    def hire_workers(self, available_workers):
        """Hire workers based on desired production"""
        desired_workers = int(np.ceil(self.desired_output() / max(self.A, 1e-6)))

        # If credit rationed, reduce workforce
        if self.credit_rationed:
            desired_workers = int(desired_workers * 0.8)

        # How many additional workers needed
        current = len(self.workers)
        needed = max(0, desired_workers - current)

        # Hire up to available
        hire_count = min(needed, len(available_workers))
        hired = []
        for _ in range(hire_count):
            if available_workers:
                hired.append(available_workers.pop(0))

        self.workers.extend(hired)
        return hired

    def fire_workers(self):
        """Fire excess workers"""
        desired_workers = int(np.ceil(self.desired_output() / max(self.A, 1e-6)))
        fired = []
        while len(self.workers) > desired_workers and self.workers:
            fired.append(self.workers.pop())
        return fired

    # ---------- BROCHURES ----------
    def receive_brochure(self, k_id, A, price):
        """Receive brochure from K-firm"""
        self.brochures.append((k_id, A, price))

    def clear_brochures(self):
        """Clear brochures at end of period"""
        self.brochures = []

    # ---------- ENTRY/EXIT ----------
    def check_bankruptcy(self):
        # Банкротство только если отрицательный капитал ИЛИ
        # нулевые продажи в течение нескольких периодов

        # Добавим счетчик плохих периодов
        if not hasattr(self, 'bad_periods'):
            self.bad_periods = 0

        if self.net_worth < 1e-6:
            self.bad_periods += 1
            if self.bad_periods >= 3:  # 3 периода без продаж
                return True
        else:
            self.bad_periods = 0

        return False

    def reset_as_entrant(self):
        """Reset firm as new entrant"""
        if self.model.c_firms:
            template = np.random.choice(self.model.c_firms)
            self.mu = template.mu
            self.machines = []
            for _ in range(5):
                if self.model.k_firms:
                    k = np.random.choice(self.model.k_firms)
                    self.machines.append((k.A, k.price, 0))
        else:
            self.mu = self.model.mu0
            self.machines = [(1.0, 1.0, 0) for _ in range(5)]

        self.A = np.mean([m[0] for m in self.machines]) if self.machines else 1.0
        self.net_worth = 50.0
        self.f = 1.0 / len(self.model.c_firms) if self.model.c_firms else 1.0
        self.f_prev = self.f
        self.f_prev2 = self.f
        self.sales = 1.0
        self.sales_prev = 1.0
        #self.sales_history = [1.0, 1.0]
        self.debt = 0.0
        self.demand_prev = 50.0
        self.inventory = self.model.tau * self.demand_prev
        self.update_price()
        for worker in self.workers:
            worker.employed = False
            worker.employer_id = None
            worker.wage_income = 0
        self.workers.clear()
       # self.just_reset = True

    def reset_period_variables(self):
        if self.model.current_period > 1:
            self.demand_prev = self.desired_demand
        self.sales = 0
        self.revenue = 0
        self.desired_demand = 0
        self.unsatisfied_demand = 0


    def step(self):
        """
        Step 3: Decide production and investment, place orders, apply for credit
        """
        # Clear brochures from previous period



        # Calculate investment and place orders
        self.place_orders()

        # Apply for credit
        #self.apply_for_credit()
        self.clear_brochures()
