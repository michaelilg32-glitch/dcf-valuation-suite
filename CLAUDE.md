# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a website project that provides DCF (Discounted Cash Flow) valuation analysis. The backend consists of three Python scripts that perform comprehensive financial analysis for equity valuation. The code was originally developed as Jupyter notebooks in Google Colab and exported to Python scripts.

**Project Purpose**: Web application for running DCF valuations on publicly traded companies.

## Code Architecture

### Three-Part Sequential Analysis Pipeline

The DCF model is structured as three separate, sequential Python scripts that build upon each other:

1. **dcf1_wacc_v2_ilg_michael.py** - WACC Calculation
   - Computes weighted average cost of capital using CAPM
   - Fetches market data via yfinance for stock/index prices
   - Retrieves risk-free rate from FRED API
   - Performs OLS regression to calculate beta
   - Uses credit spread lookup table (Damodaran data)
   - Outputs: WACC estimate with 95% confidence interval

2. **dcf2_historical_analysis_ilg_michael.py** - Historical Financial Analysis
   - Analyzes 4 years of historical financial statements
   - Extracts and computes key metrics: revenue/EBIT growth, margins, reinvestment rate
   - Calculates Non-Cash NWC and its changes
   - Derives NOPAT and reinvestment rates
   - Outputs: Historical trends DataFrame for projection basis

3. **dcf3_dcf_model_ilg_michael.py** - Full DCF Valuation Model
   - Uses LTM (Last Twelve Months) data as starting point
   - Projects future cash flows using hardcoded growth/margin assumptions
   - Discounts FCF to present value using WACC
   - Computes terminal value via Gordon Growth Model
   - Converts enterprise value to equity value and per-share price
   - Includes sensitivity analysis across WACC confidence interval
   - Visualizes results against 1-year historical stock prices

### Key Design Patterns

**Notebook-Style Structure**: Each script follows Colab notebook conventions:
- Imports and API keys at top
- Assumptions/parameters section (hardcoded inputs)
- Sequential calculation sections with print statements
- All code executes top-to-bottom without functions (except small helpers)

**Data Flow**: Scripts are designed to be run independently but use consistent patterns:
- Same ticker symbol and company name defined in each
- Financial data fetched fresh from yfinance each run
- Scale factor of 1,000,000 (millions) used throughout
- Pandas display formatting set to 2 decimal places

**No Modularity**: Code intentionally avoids abstraction:
- Minimal functions (only `get_credit_spread()` in dcf1)
- Direct variable assignments rather than classes/modules
- Repeated data fetching rather than saved state between scripts

## Running the Code

### Requirements

Install dependencies:
```bash
pip install pandas numpy matplotlib statsmodels yfinance fredapi
```

### API Keys

**FRED API**: dcf1 requires FRED API key for Treasury yield data. In Google Colab, this was stored via:
```python
from google.colab import userdata
fred = fredapi.Fred(api_key=userdata.get('FRED_APIKey'))
```

Outside Colab, modify dcf1 to set API key directly:
```python
fred = fredapi.Fred(api_key='YOUR_API_KEY_HERE')
```

### Execution

Run scripts sequentially:
```bash
python dcf1_wacc_v2_ilg_michael.py  # Outputs WACC estimate
python dcf2_historical_analysis_ilg_michael.py  # Outputs historical metrics
python dcf3_dcf_model_ilg_michael.py  # Outputs valuation and chart
```

Each script is self-contained but dcf3 contains hardcoded WACC values that should match dcf1 output.

### Configuring Analysis Target

To analyze a different company, modify these variables at the top of each script:
```python
ticker_symbol = 'MSFT'  # Change to desired ticker
company_name = "Microsoft"  # Change to company name
firm_rating = "Aaa/AAA"  # Update credit rating (dcf1 only)
```

### Adjusting Projections

In dcf3, modify these assumption lists (must be same length):
```python
growth_pattern = [.20, .15, .15, ...]  # Revenue growth rates
ebit_margin = [0.46, 0.46, ...]  # EBIT margins
reinv_rate_pattern = [0.4, 0.4, ...]  # Reinvestment rates
ss_growth = 0.03  # Terminal growth rate
```

## Important Technical Details

**Tax Rates**: Two different rates used:
- `eff_tax_rate = 0.19` - for NOPAT calculations (dcf2, dcf3)
- `marg_tax_rate = 0.25` - for WACC calculation (dcf1)

**Data Sources**:
- yfinance: Stock prices, financial statements, shares outstanding
- FRED API: Risk-free rate (10-year Treasury)
- Hardcoded: Credit spreads (Damodaran), EMRP (0.05)

**Financial Calculations**:
- WACC formula: `w_E * k_E + w_D * k_D * (1-t)`
- CAPM: `k_E = r_f + beta * EMRP`
- Beta: OLS regression of 5 years monthly returns vs S&P 500
- NWC: `(Current Assets - Cash) - (Current Liabilities - Current Debt)`
- Reinvestment: `CapEx - D&A + Change in NWC`
- FCF: `NOPAT - Reinvestment`

**Date Handling in dcf3**: Complex logic generates annual projection dates matching the fiscal year-end month of the most recent quarterly data using pandas `date_range` with custom frequency codes.

## Web Integration Considerations

### Refactoring for Web Use

The existing Python scripts are designed as standalone executables with print statements and global variables. To integrate into a web application, consider:

**Backend Options**:
- Flask/FastAPI: Create API endpoints that execute the analysis scripts
- Django: Full-featured framework if adding user accounts, database storage
- Streamlit: Rapid prototyping for interactive financial dashboards

**Key Refactoring Needs**:
1. **Convert to Functions**: Wrap script logic in callable functions that return data structures instead of printing
2. **API Key Management**: Move FRED API key to environment variables (`.env` file with `python-dotenv`)
3. **User Inputs**: Replace hardcoded parameters (`ticker_symbol`, `growth_pattern`, etc.) with function parameters from web forms
4. **Output Format**: Return JSON/dictionaries instead of printing DataFrames
5. **Chart Generation**: Replace `plt.show()` with `plt.savefig()` or return plot data as JSON for frontend charting libraries
6. **Error Handling**: Add try/except blocks for invalid tickers, API failures, network issues
7. **Caching**: Consider caching yfinance API results to reduce redundant calls

**Data Flow for Web App**:
```
User Input (ticker, assumptions)
  → Backend API endpoint
  → Execute DCF scripts with parameters
  → Return results as JSON
  → Frontend displays tables/charts
```

**Security Considerations**:
- Validate ticker symbols (alphanumeric only, max length)
- Rate limit API calls to prevent abuse
- Never expose FRED API key in frontend code
- Sanitize user inputs for projection assumptions

**Performance Considerations**:
- Each script fetches data from external APIs (yfinance, FRED) - expect 3-10 second response times
- Consider async execution for long-running calculations
- Implement loading states in frontend
- Cache historical data that doesn't change frequently

### Dependencies for Web Deployment

In addition to the analysis dependencies, web deployment requires:
```bash
# For Flask API
pip install flask flask-cors python-dotenv

# For FastAPI (async alternative)
pip install fastapi uvicorn python-dotenv

# For Streamlit (quickest deployment)
pip install streamlit
```
