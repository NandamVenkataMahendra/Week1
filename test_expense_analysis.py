"""Normal and boundary tests for expense_analysis.py."""
import unittest
import pandas as pd
from expense_analysis import clean_expenses, analyze_expenses

class ExpenseCleaningTests(unittest.TestCase):
    def test_normal_case_removes_exact_duplicate(self):
        df = pd.DataFrame([
            ["A1", "2026-01-01", "Food", 100, "Lunch"],
            ["A1", "2026-01-01", "Food", 100, "Lunch"],
            ["A2", "2026-01-02", "Travel", 50, "Bus"],
        ], columns=["expense_id", "date", "category", "amount", "description"])
        result = clean_expenses(df)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["amount"].sum(), 150)

    def test_missing_amount_is_imputed_by_category_median(self):
        df = pd.DataFrame([
            ["A1", "2026-01-01", "Food", 100, "A"],
            ["A2", "2026-01-02", "Food", None, "B"],
            ["A3", "2026-01-03", "Food", 300, "C"],
        ], columns=["expense_id", "date", "category", "amount", "description"])
        result = clean_expenses(df)
        imputed = result.loc[result["expense_id"] == "A2", "amount"].iloc[0]
        self.assertEqual(imputed, 200)

    def test_boundary_zero_amount_is_valid(self):
        df = pd.DataFrame([
            ["A1", "2026-01-01", "Other", 0, "Zero"],
        ], columns=["expense_id", "date", "category", "amount", "description"])
        result = clean_expenses(df)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["amount"], 0)

    def test_boundary_invalid_date_and_negative_amount_removed(self):
        df = pd.DataFrame([
            ["A1", "not-a-date", "Food", 100, "Bad date"],
            ["A2", "2026-01-02", "Food", -5, "Negative"],
            ["A3", "2026-01-03", "Food", 25, "Valid"],
        ], columns=["expense_id", "date", "category", "amount", "description"])
        result = clean_expenses(df)
        self.assertEqual(result["expense_id"].tolist(), ["A3"])

    def test_empty_dataframe_analysis(self):
        empty = pd.DataFrame(columns=["expense_id", "date", "category", "amount", "description"])
        result = analyze_expenses(empty)
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), ["category", "total_expense"])

    def test_missing_required_column_raises_error(self):
        df = pd.DataFrame({"expense_id": ["A1"], "date": ["2026-01-01"]})
        with self.assertRaises(ValueError):
            clean_expenses(df)

if __name__ == "__main__":
    unittest.main(verbosity=2)
