import sqlite3
import pandas as pd

db_path = "../risklens.db"

print("Investigating the database state...\n")

with sqlite3.connect(db_path) as conn:
    # Check 1: Are the tables empty?
    query_counts = """
    SELECT 'customers' AS table_name, COUNT(*) AS row_count FROM customers
    UNION ALL
    SELECT 'loans', COUNT(*) FROM loans
    UNION ALL
    SELECT 'loan_status', COUNT(*) FROM loan_status;
    """
    df_counts = pd.read_sql(query_counts, conn)
    print("--- Table Row Counts ---")
    print(df_counts.to_string(index=False))
    print("\n")
    
    # Check 2: What exact strings are in the status column?
    try:
        query_statuses = """
        SELECT status, COUNT(*) AS frequency 
        FROM loan_status 
        GROUP BY status 
        ORDER BY frequency DESC;
        """
        df_statuses = pd.read_sql(query_statuses, conn)
        print("--- Distinct Loan Statuses ---")
        print(df_statuses.to_string(index=False))
    except Exception:
        pass # Will skip if tables are completely empty