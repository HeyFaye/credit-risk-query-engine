"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)

Business users ask portfolio questions in plain English. The engine routes each question to a
pre-approved verified SQL template or generates read-only SQL, validates it through a 5-check gate
(retrying once, then escalating to a human analyst), executes it on a READ-ONLY SQLite connection and
returns a focused answer together with the SQL used, the raw data, a confidence score and an audit trail.

Files needed next to this script: credit_risk_portfolio.db, requirements.txt
Secrets (Streamlit Cloud > App settings > Secrets):
    OPENAI_API_KEY = "..."
    OPENAI_API_BASE = "https://.../v1"
"""

import os
import re
import json
import sqlite3
from datetime import datetime

import pandas as pd
import numpy as np
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI

st.set_page_config(page_title="Northbridge Credit Risk Query Engine", page_icon="🏦", layout="wide")

# ----------------------------------------------------------------------------------------------
# Credentials: read from Streamlit secrets (never hard-coded), falling back to environment variables
# ----------------------------------------------------------------------------------------------
def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)

OPENAI_API_KEY = get_secret("OPENAI_API_KEY")
OPENAI_API_BASE = get_secret("OPENAI_API_BASE")
if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY is missing. Add it (and OPENAI_API_BASE) under App settings > Secrets.")
    st.stop()

# ----------------------------------------------------------------------------------------------
# LLMs: a fast generator and a separate, stronger evaluator (independent reviewer)
# ----------------------------------------------------------------------------------------------
GENERATOR_MODEL = 'gpt-4o-mini'
EVALUATOR_MODEL = 'gpt-4o'

@st.cache_resource
def load_llms():
    gen = ChatOpenAI(model=GENERATOR_MODEL, temperature=0, api_key=OPENAI_API_KEY, base_url=OPENAI_API_BASE)
    ev = ChatOpenAI(model=EVALUATOR_MODEL, temperature=0, api_key=OPENAI_API_KEY, base_url=OPENAI_API_BASE)
    return (gen.with_retry(stop_after_attempt=4, wait_exponential_jitter=True),
            ev.with_retry(stop_after_attempt=4, wait_exponential_jitter=True))

llm, evaluator_llm = load_llms()

# ----------------------------------------------------------------------------------------------
# Read-only database connection
# ----------------------------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'credit_risk_portfolio.db')

@st.cache_resource
def get_connection():
    return sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True, check_same_thread=False)

conn = get_connection()

# ----------------------------------------------------------------------------------------------
# Database schema given to the LLM
# ----------------------------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""

# ----------------------------------------------------------------------------------------------
# Verified query template library (10 pre-approved SQL templates)
# ----------------------------------------------------------------------------------------------
sql_1 = """SELECT s.sector_name,
       ROUND(SUM(l.total_outstanding)/1e6, 1) AS outstanding_million_usd,
       ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard','Doubtful','Loss')
                 THEN l.total_outstanding ELSE 0 END)/1e6, 1) AS npa_million_usd
FROM loan_master l
JOIN sector_master s ON s.sector_code = l.sector_code
GROUP BY s.sector_name
ORDER BY outstanding_million_usd DESC"""

sql_2 = """SELECT loan_category,
       ROUND(SUM(total_outstanding)/1e6, 1) AS outstanding_million_usd,
       COUNT(*) AS loan_count
FROM loan_master
GROUP BY loan_category
ORDER BY outstanding_million_usd DESC"""

sql_3 = """SELECT ifrs9_stage,
       COUNT(*) AS loan_count,
       ROUND(SUM(ead_amount)/1e6, 1) AS ead_million_usd,
       ROUND(SUM(ecl_amount)/1e6, 1) AS ecl_million_usd
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage
ORDER BY ifrs9_stage"""

sql_4 = """SELECT s.sector_name,
       ROUND(AVG(p.provision_coverage_ratio), 1) AS avg_pcr_percent
FROM provisioning p
JOIN loan_master l ON l.loan_account_number = p.loan_account_number
JOIN sector_master s ON s.sector_code = l.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY avg_pcr_percent DESC"""

sql_5 = """SELECT borrower_name,
       sector_code,
       ROUND(total_outstanding/1e6, 1) AS outstanding_million_usd,
       asset_classification
FROM loan_master
ORDER BY total_outstanding DESC
LIMIT 10"""

sql_6 = """SELECT group_name,
       COUNT(DISTINCT loan_account_number) AS loan_count,
       ROUND(SUM(total_outstanding)/1e6, 1) AS outstanding_million_usd
FROM loan_master
WHERE group_name IS NOT NULL
GROUP BY group_name
ORDER BY outstanding_million_usd DESC
LIMIT 5"""

sql_7 = """SELECT loan_account_number,
       borrower_name,
       sector_code,
       ROUND(total_outstanding/1e6, 1) AS outstanding_million_usd,
       days_past_due,
       asset_classification
FROM loan_master
WHERE days_past_due > 0
ORDER BY days_past_due DESC"""

sql_8 = """SELECT
     CASE WHEN days_past_due = 0 THEN '0 (Current)'
          WHEN days_past_due <= 30 THEN '1-30'
          WHEN days_past_due <= 60 THEN '31-60'
          WHEN days_past_due <= 90 THEN '61-90'
          ELSE '90+' END AS dpd_bucket,
     COUNT(*) AS loan_count,
     ROUND(SUM(total_outstanding)/1e6, 1) AS outstanding_million_usd
FROM loan_master
GROUP BY dpd_bucket
ORDER BY MIN(days_past_due)"""

sql_9 = """SELECT borrower_id,
       previous_rating,
       internal_rating,
       pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30'
  AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC"""

sql_10 = """SELECT reporting_date,
       ROUND(SUM(ecl_amount)/1e6, 1) AS ecl_million_usd
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date"""


verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },


    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },


    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },


    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },


    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },


    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },


    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },


    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },


    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },


    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}


# Record the output columns of each template (used by the intent classifier and the integrity check)
for _qid, _entry in verified_query_library.items():
    _cur = conn.execute(f"SELECT * FROM ({_entry['sql']}) LIMIT 0")
    _entry['columns'] = [d[0] for d in _cur.description]

# ----------------------------------------------------------------------------------------------
# Tools: intent classification, query generation, validation, retry, execution, response
# ----------------------------------------------------------------------------------------------
def classify_intent(user_question, query_library):
    """
    Classifies the user question and decides which route to take.

    Parameters:
    - user_question (str): The natural language question from the user.
    - query_library (dict): The verified query template library.

    Returns:
    - dict: Contains 'route' (verified or generated),
                     'query_id' (template ID or None),
                     'match_reason' (short explanation of the decision).
    """

    # Describe each template by its purpose AND the columns it actually returns
    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']} | returns columns: {', '.join(entry.get('columns', []))}"
         for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
You are the intent router of Northbridge Bank's credit-risk query engine.
Decide whether the user's question can be answered by ONE pre-approved verified SQL template,
or whether new SQL must be generated.

### ROUTING RULES
1. Route "verified" ONLY if a single template's result set already contains every metric, dimension
   and time period needed to answer the question. A template may return MORE rows than the user needs
   (e.g. all sectors when only one sector is asked about) - that is fine, a later step filters the answer.
2. Route "generated" if the question needs anything the template does not return, for example:
   - a column that is not in the template output (interest rate, restructured flag, state, product type, ...)
   - a different filter or grain (e.g. one IFRS 9 stage tracked over several quarters, when the template
     is either single-quarter or not split by stage)
   - a combination of several templates, or a new calculation (percentage, average, ratio) not in the output.
3. Match on meaning (metric + grain + period), never on keyword overlap alone.
   Example: "How much of our Hospitality book is non-performing?" -> verified VQ1, because VQ1 returns outstanding
   and NPA for every sector (the Hospitality row is picked out later).
   Column glossary: npa = non-performing assets (Substandard/Doubtful/Loss); *_million_usd and *_mn = USD millions;
   ead = exposure at default; ecl = expected credit loss; pcr = provision coverage ratio; dpd = days past due.
4. If route is "generated", query_id MUST be null.

### USER QUESTION
{user_question}

### VERIFIED TEMPLATE LIBRARY
{library_descriptions}

### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        result = json.loads(json_match.group())
        # Safety net: a verified route must point to a template that exists, otherwise fall back to generation
        if result.get('route') == 'verified' and result.get('query_id') not in query_library:
            result = {"route": "generated", "query_id": None,
                      "match_reason": f"Unknown template {result.get('query_id')}; falling back to generation"}
        if result.get('route') == 'generated':
            result['query_id'] = None
        return result
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}

# Shared business and SQL rules used by both the generation and retry prompts
SQL_RULES = """### BUSINESS RULES
- NPA / non-performing / impaired loan: loan_master.asset_classification IN ('Substandard', 'Doubtful', 'Loss').
  (For IFRS 9 questions, "credit-impaired" means provisioning.ifrs9_stage = 3.)
- Overdue loan: loan_master.days_past_due > 0.
- Exposure / book size / outstanding: use loan_master.total_outstanding (or provisioning.ead_amount for IFRS 9 / EAD questions).
- provisioning has ONE ROW PER LOAN PER reporting_date. For point-in-time questions filter to the latest quarter
  reporting_date = '2025-09-30'. Never sum across several reporting dates unless the user asks for a trend,
  in which case GROUP BY reporting_date.
- borrower_rating has one row per borrower per rating_date; the latest rating cycle is rating_date = '2025-09-30'.
- "Last four quarters" = the four provisioning reporting dates 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30.
- Show sector_name (join sector_master on sector_code) rather than sector codes.
- Report USD amounts in millions: ROUND(SUM(x) / 1e6, 2) with a column alias ending in _mn.
- Percentages: multiply by 100.0 (avoid integer division) and ROUND(..., 2); rates/averages ROUND(..., 2).
- Answer ONLY what is asked: do not add filters, joins or extra metrics the user did not request
  (e.g. a question about restructured loans must not also filter on days_past_due).
- Only if the user explicitly asks for a list AND an overall figure (e.g. "show the overall impaired percentage"),
  add the overall figure as an extra column with a window function over the detail rows, e.g.
  ROUND(100.0 * SUM(flag) OVER () / COUNT(*) OVER (), 2). Never apply a window function to an already-grouped
  aggregate unless that is exactly the requested figure.
- Trend questions about one IFRS 9 stage: filter provisioning.ifrs9_stage = <stage> and GROUP BY reporting_date;
  "book size" for a stage = SUM(ead_amount); also return the loan count.
- Use clear, descriptive column aliases and a sensible ORDER BY. Do not add LIMIT unless the user asks for top-N.

### SQL RULES
- SQLite dialect. Exactly ONE read-only statement starting with SELECT or WITH.
- Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, REPLACE, ATTACH, PRAGMA or multiple statements.
- Use only the tables and columns listed in the schema. Alias tables when joining and qualify every column."""


def generate_query(user_question, schema_context):
    """
    Generates a candidate SQL query for a novel question using the database schema.

    Parameters:
    - user_question (str): The natural language question.
    - schema_context (str): Full database schema description.

    Returns:
    - str: Candidate SQL query as a string.
    """

    generation_prompt = f"""
You are a senior credit-risk SQL analyst at Northbridge Bank. Write ONE SQLite query that fully answers
the user's question against the commercial lending database described below.

{SQL_RULES}

### USER QUESTION
{user_question}

### DATABASE SCHEMA
{schema_context}

### OUTPUT
Return ONLY the SQL query - no markdown fences, no comments, no explanation.
"""

    sql = llm.invoke(generation_prompt).content.strip()
    # Strip markdown fences if present
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()
    return sql

def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    """
    Validates a candidate SQL query through five checks before execution.

    Parameters:
    - user_question (str): The original user question.
    - candidate_sql (str): The SQL query to validate.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query library (for integrity check).
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - dict: Contains 'passed' (bool), 'failed_check' (str or None), 'details' (str),
            'relevance_confidence' (float, 0-1) and 'checks_passed' (list of check names).
    """

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None,
        'checks_passed': []
    }
    candidate_sql = candidate_sql.strip().rstrip(';').strip()   # a single trailing semicolon is harmless

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE',
                          'ATTACH', 'DETACH', 'CREATE', 'PRAGMA', 'VACUUM']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result
    if ';' in candidate_sql:
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result
    result['checks_passed'].append('read_only_shape')

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0].lower() for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    assert len(sqlparse.parse(candidate_sql)) == 1                        # sqlparse confirms a single statement
    sql_clean = re.sub(r"'[^']*'", "''", candidate_sql.lower())          # ignore string literals ('Loss', dates)
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', sql_clean)
    # names the query defines itself: column aliases, table aliases, CTE names, and function names
    defined = set(re.findall(r'\bas\s+([a-z_][a-z0-9_]*)', sql_clean))
    defined |= set(re.findall(r'\b(?:from|join)\s+[a-z_][a-z0-9_]*\s+(?:as\s+)?([a-z_][a-z0-9_]*)', sql_clean))
    defined |= set(re.findall(r'\b([a-z_][a-z0-9_]*)\s+as\s*\(', sql_clean))
    functions = set(re.findall(r'\b([a-z_][a-z0-9_]*)\s*\(', sql_clean))
    sql_keywords = {'select','from','where','and','or','group','by','order','having','limit','offset','join','on','as',
                    'case','when','then','else','end','sum','count','avg','min','max','round','desc','asc','left','right',
                    'inner','outer','cross','distinct','null','is','not','in','like','with','union','all','between',
                    'coalesce','over','partition','cast','real','integer','text','numeric','exists','true','false',
                    'using','filter','rows','range','unbounded','preceding','following','current','row','nulls',
                    'first','last','glob','escape','except','intersect','recursive','natural','collate','nocase'}
    unknown = sorted({tok for tok in referenced_identifiers
                      if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
                      and tok not in defined and tok not in functions})
    if unknown:
        result['failed_check'] = 'schema_conformance'
        result['details'] = f'Unknown tables/columns referenced: {unknown}'
        return result
    result['checks_passed'].append('schema_conformance')

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result
    result['checks_passed'].append('parse_plan_dry_run')

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
You are an independent senior reviewer in a bank's Credit Risk Analytics team. Before any SQL result is
shown to a business user you must decide whether the SQL below correctly and completely answers the question.

### WHAT TO CHECK
1. Tables and joins: correct tables, correct join keys, no row duplication from joins.
2. Metrics: the right columns (total_outstanding for exposure, ead_amount / ecl_amount / provision_held for IFRS 9,
   interest_rate, days_past_due, pd_estimate, ...) and the right aggregation (SUM, AVG, COUNT).
3. Business logic: NPA = asset_classification IN ('Substandard','Doubtful','Loss'); IFRS 9 credit-impaired = stage 3;
   provisioning and borrower_rating hold one row per period, so point-in-time answers must filter to the latest date
   (2025-09-30) and trends must GROUP BY the date instead of summing across dates.
4. Coverage: every part of the question is answered (e.g. a list AND an overall percentage); grouping grain,
   ordering and top-N limits match what was asked.

### CONTEXT
{track_context}

### DATABASE SCHEMA
{database_schema}

### USER QUESTION
{user_question}

### CANDIDATE SQL
{candidate_sql}

### CONFIDENCE SCALE
0.90-1.00 fully correct and complete; 0.70-0.89 correct with only cosmetic issues;
0.40-0.69 partially answers or has a logic doubt; below 0.40 wrong.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}

"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    if not json_match:
        result['failed_check'] = 'llm_relevance'
        result['details'] = 'Relevance check returned an unreadable response'
        return result
    relevance_json = json.loads(json_match.group())
    result['relevance_confidence'] = float(relevance_json.get('confidence', 0.0))
    result['relevance_reason'] = relevance_json.get('reason', '')
    if relevance_json.get('verdict') == 'no' or result['relevance_confidence'] < 0.6:
        result['failed_check'] = 'llm_relevance'
        result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
        return result
    result['checks_passed'].append('llm_relevance')

    # Check 5: Verified template integrity check (verified track only)
    if is_verified_track:
        expected_sql = query_library[query_id]['sql']
        try:
            # wrap in a sub-query so templates that already contain LIMIT still work
            expected_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({expected_sql}) LIMIT 0").description]
            actual_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({candidate_sql}) LIMIT 0").description]
            if expected_cols != actual_cols:
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected columns {expected_cols}, got {actual_cols}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result
        result['checks_passed'].append('template_integrity')

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result

def retry_generation(user_question, failed_sql, error_message, schema_context):
    """
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Parameters:
    - user_question (str): The original user question.
    - failed_sql (str): The SQL that failed validation.
    - error_message (str): The specific failure reason.
    - schema_context (str): Database schema description.

    Returns:
    - str: Revised SQL as a string.
    """

    retry_prompt = f"""
You are a senior credit-risk SQL analyst at Northbridge Bank. A previous SQL attempt for the question below
FAILED the validation gate. Write a corrected SQLite query.

### HOW TO FIX
- Read the validation error carefully and fix exactly that problem (unknown column, syntax error,
  forbidden keyword, missing filter, wrong aggregation, incomplete answer, ...).
- Keep the original intent of the user's question; do not narrow or broaden what is being asked.
- Do not repeat the same mistake: if a column does not exist, look it up in the schema and use the right one.

{SQL_RULES}

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### OUTPUT
Return ONLY the corrected SQL query - no markdown fences, no comments, no explanation.
"""

    revised_sql = llm.invoke(retry_prompt).content.strip()
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()
    return revised_sql

def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result

def generate_response(user_question, dataframe, route, query_id=None):
    """
    Generates a focused natural language response from the query result.

    Parameters:
    - user_question (str): The original user question.
    - dataframe (pd.DataFrame): The full query result.
    - route (str): 'verified' or 'generated'.
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - str: Natural language response focused on what the user asked.
    """

    source_note = (f"a pre-approved verified template ({query_id}) that returns the FULL result set - "
                   f"pick out only the rows relevant to the question"
                   if route == 'verified' else
                   "SQL generated specifically for this question")

    # Deterministic facts computed in Python, so the LLM never has to count or subtract by itself
    facts = [f"Rows returned: {len(dataframe)}"]
    numeric_cols = dataframe.select_dtypes(include='number').columns
    date_like = [c for c in dataframe.columns if 'date' in c.lower() or 'quarter' in c.lower()]
    for col in numeric_cols:
        values = dataframe[col].dropna()
        if values.empty or values.nunique() == 1:                           # constant columns add no information
            continue
        is_ratio = any(k in col.lower() for k in ['rate', 'avg', 'average', 'pct', 'percent', 'ratio', 'pd_'])
        if set(values.unique()) <= {0, 1} and len(values) > 2:               # 0/1 flag column
            facts.append(f"{col}: {int(values.sum())} of {len(values)} rows flagged "
                         f"({100 * values.mean():.1f}%)")
        elif is_ratio or date_like:                                          # summing ratios or periods is meaningless
            facts.append(f"{col}: lowest row={values.min():,.2f}, highest row={values.max():,.2f}")
        else:
            facts.append(f"{col}: total across ALL {len(values)} rows={values.sum():,.2f} "
                         f"(lowest row={values.min():,.2f}, highest row={values.max():,.2f})")
        if date_like and 1 < len(dataframe) <= 12:  # period-on-period movement
            labels = dataframe[date_like[0]].astype(str).tolist()
            changes = [f"{labels[i-1]}->{labels[i]}: {dataframe[col].iloc[i] - dataframe[col].iloc[i-1]:+,.2f}"
                       for i in range(1, len(dataframe))]
            facts.append(f"{col} change by period: " + "; ".join(changes) +
                         f" | first->last: {dataframe[col].iloc[-1] - dataframe[col].iloc[0]:+,.2f}")
    # Business rule: overdue = DPD > 0, i.e. every DPD bucket except '0 (Current)'
    if 'dpd_bucket' in dataframe.columns:
        overdue = dataframe[dataframe['dpd_bucket'] != '0 (Current)']
        for col in overdue.select_dtypes(include='number').columns:
            facts.append(f"OVERDUE buckets only (1-30, 31-60, 61-90, 90+): {col} total={overdue[col].sum():,.2f} "
                         f"({100 * overdue[col].sum() / dataframe[col].sum():.1f}% of all buckets)")
    computed_facts = "\n".join(facts)

    response_prompt = f"""
You are a credit-risk analyst at Northbridge Bank answering a business user (CRO office, Credit Committee,
risk or audit teams). Write the answer using ONLY the query result below.

### RULES
- Answer exactly what was asked. Start with one sentence that directly answers the question with the key figures.
- The data comes from {source_note}. Ignore rows and columns the question did not ask about.
- Follow with at most 4 short bullet points of supporting detail or a key risk observation drawn from the data.
- Never invent, estimate or recalculate numbers. For counts, totals, flagged shares and period-on-period changes
  use the COMPUTED FACTS block exactly as given - do not count rows or subtract numbers yourself.
- Only make a trend claim (rising, falling, largest increase) if the computed facts show it. For data by period,
  never add values across periods.
- If the question is about a subset (e.g. "overdue", "non-performing", one sector), lead with that subset and
  cover all of its rows; mention the rest only as context.
- Every bullet must state a fact from the data; no generic risk commentary.
- The computed totals and lowest/highest values cover ALL rows. Never present them as a property of a single row
  or of the subset the user asked about. Only quote lowest/highest values if the question asks about extremes.
- Never add up or subtract numbers yourself; if a needed total is not in the computed facts, list the rows instead.
- Amounts in columns ending in _mn or _million_usd are USD millions: write them like $1,195.3M. Other amount columns are in USD:
  convert them to millions when writing. Percentages to 1 decimal place.
- If the result has many rows (more than 15), summarise (count, totals, the most important few) instead of listing all.
- Do not mention SQL, tables, templates or column names. Plain business English, under 150 words.
- If the result is empty, say that no matching records were found.

### USER QUESTION
{user_question}

### COMPUTED FACTS (exact, pre-calculated)
{computed_facts}

### QUERY RESULT ({len(dataframe)} rows)
{dataframe.to_string()}

"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative

# ----------------------------------------------------------------------------------------------
# Pipeline orchestration with audit trail
# ----------------------------------------------------------------------------------------------
# Audit trail: every pipeline run is appended here and to an append-only JSONL file
if 'audit_trail' not in st.session_state:
    st.session_state['audit_trail'] = []
AUDIT_TRAIL = st.session_state['audit_trail']
AUDIT_FILE = 'query_engine_audit_log.jsonl'


def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True):
    """
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query template library.
    - schema_context (str): Database schema description.
    - verbose (bool): If True, prints intermediate pipeline stages.

    Returns:
    - dict: Complete pipeline output including narrative, SQL, data, and log.
    """

    log = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'first_attempt_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'warnings': [],
        'confidence': None,
        'narrative': None,
        'generator_model': GENERATOR_MODEL,
        'evaluator_model': EVALUATOR_MODEL,
        'duration_sec': None
    }
    start = datetime.now()

    def _audit(df=None):
        """Store the run in the audit trail (in memory + JSONL file) before returning."""
        log['duration_sec'] = round((datetime.now() - start).total_seconds(), 1)
        AUDIT_TRAIL.append(dict(log))
        with open(AUDIT_FILE, 'a') as f:
            f.write(json.dumps(log, default=str) + '\n')
        return {'log': log, 'dataframe': df, **log}

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    if verbose:
        print(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
        print(f"    Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql'].strip()
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log['candidate_sql'] = candidate_sql
    log['first_attempt_sql'] = candidate_sql

    if verbose:
        print(f"[2] Query Construction: {'loaded from library' if log['route']=='verified' else 'generated fresh SQL'}")

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate

    if verbose:
        print(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        print(f"    Checks passed: {gate.get('checks_passed')}")
        if not gate['passed']:
            print(f"    Failed check: {gate.get('failed_check')}")
            print(f"    Details: {gate.get('details')}")

    # Step 4: Retry once on generated track if validation fails
    if not gate['passed'] and log['route'] == 'generated':
        if verbose:
            print(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

        if verbose:
            print(f"    Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
            if not gate['passed']:
                print(f"    Retry failed check: {gate.get('failed_check')}")
                print(f"    Retry details: {gate.get('details')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        if verbose:
            print(f"[!] Escalated to human: {gate['details']}")
        return _audit(None)

    # Step 6: Execute
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['warnings'] = exec_result['warnings']

    if verbose:
        print(f"[4] Execute: {len(df)} rows returned")
        if exec_result['warnings']:
            print(f"    Warnings: {exec_result['warnings']}")

    # Step 7: Response generation
    narrative = generate_response(user_question, df, log['route'], log['query_id'])
    log['narrative'] = narrative

    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')

    if verbose:
        print(f"[5] Response Generation: confidence={log['confidence']}, time={round((datetime.now()-start).total_seconds(),1)}s")

    return _audit(df)

# ----------------------------------------------------------------------------------------------
# Streamlit user interface
# ----------------------------------------------------------------------------------------------
SAMPLE_QUESTIONS = [
    "How much of our book is in real estate, and how much of that is non-performing?",
    "Show me how our overdue book is distributed across DPD buckets.",
    "List every restructured loan, flag which are impaired, and show the overall impaired percentage.",
    "Show me the average interest rate by sector, sorted from highest to lowest.",
    "How has the Stage 3 book size and its expected credit loss moved over the last four quarters?",
]

st.title("🏦 Northbridge Bank - Credit Risk Query Engine")
st.caption("Ask a commercial lending portfolio question in plain English. Every answer shows the route taken, "
           "the SQL executed, the raw data, a confidence score and is written to the audit trail. "
           "The database is opened in read-only mode.")

with st.sidebar:
    st.header("Test case questions")
    for i, q in enumerate(SAMPLE_QUESTIONS, start=1):
        if st.button(f"TC-0{i}: {q[:55]}...", key=f"tc{i}", width='stretch'):
            st.session_state['question'] = q
    st.divider()
    st.header("Verified templates")
    for qid, entry in verified_query_library.items():
        st.markdown(f"**{qid}** - {entry['description']}")
    st.divider()
    st.caption(f"Generator LLM: {GENERATOR_MODEL} | Evaluator LLM: {EVALUATOR_MODEL}")

question = st.text_area("Your question", key='question', height=80,
                        placeholder="e.g. Which sectors have the highest NPA exposure?")
run = st.button("Get answer", type="primary")

if run and question.strip():
    with st.spinner("Routing, validating and executing your question..."):
        result = run_pipeline(question.strip(), conn, verified_query_library, database_schema, verbose=False)
    st.session_state['last_result'] = result

result = st.session_state.get('last_result')
if result:
    gate = result['gate_result'] or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", result['route'].title())
    c2.metric("Template", result['query_id'] or "Generated SQL")
    conf = result['confidence']
    c3.metric("Confidence", f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf))
    c4.metric("Gate", "Passed" if gate.get('passed') else "Escalated")

    if result['escalated']:
        st.error(result['narrative'])
    else:
        st.subheader("Answer")
        st.markdown(result['narrative'])

    st.subheader("Trace")
    st.markdown(f"**Question:** {result['user_question']}")
    st.markdown(f"**Route decision:** {result['route']} ({result['query_id'] or 'no template'}) - {result['match_reason']}")
    st.markdown(f"**Gate outcome:** passed={gate.get('passed')} | checks passed: {', '.join(gate.get('checks_passed', []))}"
                f"{' | failed: ' + str(gate.get('failed_check')) if gate.get('failed_check') else ''}")
    st.markdown(f"**Reviewer note:** {gate.get('relevance_reason', gate.get('details'))}")
    st.markdown(f"**Retry used:** {result['retry_used']} | **Escalated:** {result['escalated']} | "
                f"**Rows:** {result['row_count']} | **Time:** {result['duration_sec']}s")
    if result['route'] == 'generated' and result['first_attempt_sql'] != result['candidate_sql']:
        with st.expander("First attempt SQL (failed validation)"):
            st.code(result['first_attempt_sql'], language='sql')
    st.markdown("**Executed SQL**")
    st.code(result['executed_sql'] or result['candidate_sql'], language='sql')

    if result['dataframe'] is not None:
        st.subheader("Raw data returned")
        st.dataframe(result['dataframe'], width='stretch')
        st.download_button("Download result as CSV", result['dataframe'].to_csv(index=False),
                           file_name="query_result.csv", mime="text/csv")

if st.session_state.get('audit_trail'):
    with st.expander(f"Audit trail ({len(st.session_state['audit_trail'])} questions this session)"):
        audit_df = pd.DataFrame(st.session_state['audit_trail'])
        st.dataframe(audit_df[['timestamp', 'user_question', 'route', 'query_id', 'retry_used', 'escalated',
                               'row_count', 'confidence', 'duration_sec', 'executed_sql']], width='stretch')
        st.download_button("Download audit log (JSON)", json.dumps(st.session_state['audit_trail'], default=str, indent=2),
                           file_name="audit_log.json", mime="application/json")
