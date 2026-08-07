import pandas as pd
import sqlite3

csv_path = "../data/loan.csv"
db_path = "../risklens.db"

# Removed 'member_id' from the list
columns_to_keep = [
    "emp_length", "home_ownership", "annual_inc", "addr_state", 
    "id", "loan_amnt", "int_rate", "purpose", "issue_d", "term", "loan_status"
]

print("Processing 1.5GB CSV in chunks (bypassing empty member_ids)...")

chunk_size = 100000
first_chunk = True

with sqlite3.connect(db_path) as conn:
    for chunk_num, chunk in enumerate(pd.read_csv(csv_path, usecols=columns_to_keep, chunksize=chunk_size, low_memory=False)):
        
        # 1. Clean the data
        chunk['id'] = pd.to_numeric(chunk['id'], errors='coerce')
        chunk = chunk.dropna(subset=['id']) # Only drop if the main ID is missing
        
        # NOTE: The Lending Club dataset does not expose a real borrower-level
        # identifier (member_id is scrubbed for privacy), so there is no way to
        # link multiple loans back to the same person. customer_id is therefore
        # set equal to loan_id, making this a synthetic 1:1 "customer" per loan
        # rather than a true 1:many customer-to-loans relationship. The schema
        # is still split into customers/loans/loan_status tables to mirror how
        # a real banking data warehouse would be structured and to practice
        # joins across normalized tables — but this dataset cannot support
        # genuine repeat-customer analysis. See README > Limitations.
        chunk['customer_id'] = chunk['id']
        
        # 2. Build the CUSTOMERS table
        customers = chunk[["customer_id", "emp_length", "home_ownership", "annual_inc", "addr_state"]].copy()
        customers.rename(columns={"addr_state": "region"}, inplace=True)
        customers = customers.drop_duplicates(subset=["customer_id"])

        # 3. Build the LOANS table
        loans = chunk[["id", "customer_id", "loan_amnt", "int_rate", "purpose", "issue_d", "term"]].copy()
        loans.rename(columns={"id": "loan_id", "issue_d": "issue_date", "term": "term_months"}, inplace=True)

        # 4. Build the LOAN_STATUS table
        loan_status = chunk[["id", "loan_status"]].copy()
        loan_status.rename(columns={"id": "loan_id", "loan_status": "status"}, inplace=True)

        # 5. Load data into SQLite
        if first_chunk:
            customers.to_sql("customers", conn, if_exists="replace", index=False)
            loans.to_sql("loans", conn, if_exists="replace", index=False)
            loan_status.to_sql("loan_status", conn, if_exists="replace", index=False)
            first_chunk = False
        else:
            customers.to_sql("customers", conn, if_exists="append", index=False)
            loans.to_sql("loans", conn, if_exists="append", index=False)
            loan_status.to_sql("loan_status", conn, if_exists="append", index=False)
            
        print(f"Processed chunk {chunk_num + 1}...")

        

print("ETL Complete! The database is rebuilt.")