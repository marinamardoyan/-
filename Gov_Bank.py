import numpy as np
import mesa
from collections import defaultdict
from typing import Dict, List, Any
import pandas as pd
import random


class Bank(mesa.Agent):
    """
    Bank provides credit to firms.
    Central Bank sets interest rate r and credit multiplier k.
    """

    def __init__(self, model):
        super().__init__(0, model)
        self.deposits = 0.0
        self.loans_outstanding = 0.0
        self.profits = 0.0
        self.rD = 0.0  # deposit rate
        self.rL = 0.0  # loan rate

    def update_interest_rates(self):
        """Equation (6): Set rates based on Central Bank rate"""
        self.rD = (1 - self.model.psi_D) * self.model.r
        self.rL = (1 + self.model.psi_L) * self.model.r

    def collect_deposits(self):
        """Collect deposits from firms (their net worth)"""
        self.deposits = sum(f.net_worth for f in self.model.c_firms + self.model.k_firms)

    def total_credit_available(self):
        """Equation (4): MTC(t) = k * Σ NW_j(t-1)"""
        total_nw = sum(c.net_worth for c in self.model.c_firms)
        return self.model.k * total_nw

    def allocate_credit(self):
        """Allocate credit on pecking order basis (Step 4)"""
        # Calculate NW/sales ratio for each C-firm
        c_firms = self.model.c_firms
        for f in c_firms:
            f.credit_ratio = f.net_worth / max(f.sales_prev, 1e-6)

        # Sort by ratio (highest first - better credit rating)
        sorted_firms = sorted(c_firms, key=lambda f: f.credit_ratio, reverse=True)

        total_available = self.total_credit_available()
        allocated = 0.0

        for f in sorted_firms:
            needed = f.need_credit()
            if needed > 0:
                max_debt = f.max_credit()
                requested = min(needed, max_debt)

                if allocated + requested <= total_available:
                    f.receive_credit(requested)
                    allocated += requested
                else:
                    remaining = total_available - allocated
                    f.receive_credit(remaining)
                    allocated = total_available
                    break
            else:
                f.receive_credit(0)

        self.loans_outstanding = allocated

        # Calculate bank profits
        interest_income = self.loans_outstanding * self.rL
        interest_expense = self.deposits * self.rD
        self.profits = interest_income - interest_expense

    def step(self):
        """
        Step 1: Update interest rates based on Central Bank policy
        Step 4: Allocate credit
        """
        # Step 1: Update rates
        self.update_interest_rates()

        # Step 4: Allocate credit (called explicitly by model after firms apply)


# ===========================================
# GOVERNMENT AGENT
# ===========================================
class Government(mesa.Agent):
    """
    Government/Public sector.
    Levies taxes, pays unemployment benefits.
    """

    def __init__(self, model):
        super().__init__(-1, model)
        self.tax_revenue = 0.0
        self.benefit_payments = 0.0
        self.budget_balance = 0.0
        self.debt = 0.0

    def collect_taxes(self):
        """Collect taxes from households and firms"""
        self.tax_revenue = 0.0

        # Household taxes (already calculated)
        for h in self.model.households:
            self.tax_revenue += h.taxes_paid

        # Firm taxes
        for f in self.model.k_firms + self.model.c_firms:
            self.tax_revenue += f.taxes_paid

        return self.tax_revenue

    def pay_benefits(self):
        """Pay unemployment benefits"""
        self.benefit_payments = 0.0

        for h in self.model.households:
            benefit = h.receive_benefit()
            h.cash += h.benefit_income
            self.benefit_payments += benefit

        return self.benefit_payments

    def update_budget(self):
        """Update government budget balance"""
        self.budget_balance = self.tax_revenue - self.benefit_payments

        if self.budget_balance < 0:
            self.debt += abs(self.budget_balance)
        else:
            self.debt = max(0, self.debt - self.budget_balance)

        return self.budget_balance

    def step(self):
        """
        Government actions: collect taxes, pay benefits (called explicitly by model)
        """
        pass


