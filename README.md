# RiskLens Analytics

RiskLens is a credit risk analytics project built around the Lending Club loan dataset. The goal was to take a large raw CSV, turn it into a cleaner relational database, run useful SQL analysis on it, train a simple default prediction model, and put everything behind a Streamlit dashboard.

This project is mainly meant to show the full path from raw data to a working analytics app.

## What This Project Does

RiskLens has two main parts:

- A backend pipeline that normalizes loan data into SQLite and trains a machine learning model.
- A Streamlit dashboard that lets users explore portfolio risk and score a new loan applicant.

The dashboard currently has two tabs:

- **Portfolio Overview**: filter the portfolio by year, loan term, purpose, and region, then view live KPIs and regional default rates.
- **Applicant Scoring**: enter applicant details and get a default probability with the top risk drivers behind the prediction.

## Tech Used

- Python
- Pandas
- SQLite
- SQL
- Scikit-learn
- Streamlit

## Project Structure

```text
RiskLens/
├── app.py                     # Streamlit dashboard
├── README.md                  # Project documentation
├── requirements.txt           # Python dependencies
├── risklens.db                # Generated SQLite database
├── model.pkl                  # Trained ML model artifact
├── scaler.pkl                 # StandardScaler artifact
├── model_columns.pkl          # Feature column order for inference
├── data/
│   └── loan.csv               # Raw Lending Club dataset, not committed
├── sql/
│   └── analytical_queries.sql # SQL queries for portfolio analysis
└── src/
    ├── 01_etl_normalize.py    # ETL script: CSV to normalized SQLite tables
    ├── 02_test_sql.py         # Database validation / inspection script
    └── 03_train_model.py      # Model training and artifact export
```

## Data

The project uses the Lending Club loan dataset from Kaggle.

The raw file should be placed here:

```text
data/loan.csv
```

The data file is not included in the repo because it is too large.

## Database

The ETL script reads the CSV in chunks and creates three tables in `risklens.db`.

### `customers`

Borrower-level information:

- `customer_id`
- `emp_length`
- `home_ownership`
- `annual_inc`
- `region`

### `loans`

Loan-level information:

- `loan_id`
- `customer_id`
- `loan_amnt`
- `int_rate`
- `purpose`
- `issue_date`
- `term_months`

### `loan_status`

Loan outcome information:

- `loan_id`
- `status`

The local database has about 2.26 million records in each table after the full ETL run.

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS / Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

First, make sure the raw dataset exists at:

```text
data/loan.csv
```

Then run the ETL script:

```bash
cd src
python 01_etl_normalize.py
```

This creates or rebuilds `risklens.db`.

To check that the database was created correctly:

```bash
python 02_test_sql.py
```

This prints row counts and the loan status distribution.

Then train the model:

```bash
python 03_train_model.py
```

The training script saves:

```text
model.pkl
scaler.pkl
model_columns.pkl
```

Go back to the project root before running the app:

```bash
cd ..
```

## Running the Dashboard

From the project root:

```bash
streamlit run app.py
```

The dashboard expects these files to exist in the root folder:

- `risklens.db`
- `model.pkl`
- `scaler.pkl`
- `model_columns.pkl`

## Portfolio Overview

The first dashboard tab runs live SQL queries against `risklens.db`.

Current filters:

- Issue year
- Loan term
- Loan purpose
- Region

The tab shows:

- Total analyzed loans
- Average default rate
- Total portfolio value
- Top regional default rates
- Regional risk bar chart

The regional risk query joins all three normalized tables:

```sql
SELECT 
    c.region,
    COUNT(l.loan_id) AS total_loans,
    ROUND(
        100.0 * SUM(
            CASE 
                WHEN ls.status IN ('Charged Off', 'Default') THEN 1 
                ELSE 0 
            END
        ) / COUNT(l.loan_id), 
        2
    ) AS default_rate_pct
FROM customers c
JOIN loans l ON c.customer_id = l.customer_id
JOIN loan_status ls ON l.loan_id = ls.loan_id
WHERE <selected filters>
GROUP BY c.region
HAVING total_loans > 50
ORDER BY default_rate_pct DESC
LIMIT 15;
```

## Applicant Scoring

The second dashboard tab scores a new loan applicant.

Inputs:

- Loan amount
- Interest rate
- Annual income
- Employment length
- Home ownership
- Loan purpose

The app rebuilds the same feature format used during training, scales the input, and sends it to the saved logistic regression model.

The output is grouped into three simple risk bands:

| Probability | Label |
|---|---|
| Above 60% | High risk |
| 40% to 60% | Moderate risk |
| Below 40% | Low risk |

I also added a small interpretability section that shows the top five feature contributions for the applicant. Positive values push the prediction toward higher default risk, while negative values reduce the estimated risk.

## Model Notes

The model is a logistic regression classifier. I used it because it is fast, simple, and easier to explain than a more complex model.

The target is created from loan status:

```text
Charged Off / Default -> 1
Fully Paid            -> 0
```

Features used include:

- Annual income
- Employment length
- Loan amount
- Interest rate
- Loan-to-income ratio
- Home ownership
- Loan purpose

The training script samples 250,000 rows so the model can train quickly on a local machine. It also uses `class_weight='balanced'` because defaulted loans are less common than fully paid loans.

## SQL Notes

The file `sql/analytical_queries.sql` contains two analysis queries:

- Portfolio risk by region
- Customers with loan amounts above their regional average

These were mainly written to practice joins, aggregations, conditional logic, and correlated subqueries on the normalized database.

## Files Not Committed

These files are generated locally and are ignored by Git:

```text
data/
*.db
*.sqlite3
*.pkl
venv/
__pycache__/
```

## Limitations

- This is an analytics project, not a real lending decision system.
- `customer_id` is synthetic and set equal to `loan_id`, because the Lending Club
  dataset scrubs the real borrower identifier (`member_id`) for privacy. This means
  every "customer" in this project has exactly one loan — it is a 1:1 relationship,
  not a true 1:many customer-to-loans relationship. The schema is still split into
  `customers` / `loans` / `loan_status` tables to mirror how a real banking data
  warehouse is normalized and to practice multi-table joins, but this dataset
  cannot support genuine repeat-customer or customer-lifetime-value analysis.
- Logistic regression is a baseline, but stronger models could probably improve performance.
- The prediction probabilities would need more validation and calibration before any real-world use.


## Summary

RiskLens is a compact full-stack data project: raw loan data goes into an ETL pipeline, gets stored in a normalized SQLite database, is analyzed with SQL, used to train a model, and then served through a Streamlit dashboard.

It was built to practice the full analytics workflow rather than just one isolated part of it.