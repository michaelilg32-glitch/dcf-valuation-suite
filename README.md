# DCF Valuation Suite

A comprehensive web application for financial analysis and company valuation using Discounted Cash Flow (DCF) methodology.

## Features

### 📊 WACC Calculator
- Calculates Weighted Average Cost of Capital using CAPM
- Performs OLS regression to estimate beta from 5 years of historical data
- Fetches real-time market data via Yahoo Finance
- Provides 95% confidence intervals for beta and WACC estimates
- Interactive regression visualization

### 📈 Historical Financial Analysis
- Analyzes 4 years of historical financial statements
- Calculates key metrics:
  - Revenue and EBIT growth rates
  - Operating margins
  - Reinvestment rates
  - Non-Cash Net Working Capital
  - Return on Capital (ROC)
- Comprehensive financial data tables

### 💰 Full DCF Valuation Model
- LTM (Last Twelve Months) revenue baseline
- 10-year financial projections with customizable assumptions
- Free Cash Flow calculations
- Terminal value using Gordon Growth Model
- Enterprise value to equity value conversion
- DCF-implied share price calculation
- Sensitivity analysis across WACC confidence intervals
- Historical price comparison charts

## Technology Stack

- **Frontend/Backend**: Streamlit
- **Data Sources**: Yahoo Finance (yfinance)
- **Financial Analysis**: pandas, numpy, statsmodels
- **Visualization**: matplotlib

## Installation

```bash
pip install streamlit pandas numpy matplotlib statsmodels yfinance
```

## Usage

```bash
streamlit run app.py
```

Then navigate to `http://localhost:8501` in your browser.

## How to Use

1. **WACC Calculator Tab**: Enter a ticker symbol and configure risk-free rate, equity market risk premium, credit rating, and tax rate. Calculate to get WACC estimate.

2. **Historical Analysis Tab**: Enter a ticker to analyze 4 years of financial history and identify trends.

3. **DCF Valuation Tab**: Configure 10-year projection assumptions (growth rates, margins, reinvestment rates) and calculate the DCF-implied share price. WACC from Tab 1 auto-fills if available.

## Key Assumptions

- **Scale Factor**: All monetary values in millions
- **Default Projection Period**: 10 years
- **Beta Calculation**: 5 years of monthly returns vs market index
- **Default Market Index**: S&P 500 (^GSPC)
- **Credit Spreads**: Based on Damodaran data (November 2025)

## Limitations

- Requires active internet connection for real-time data
- Data quality depends on Yahoo Finance availability
- Projections are based on user assumptions and should be validated
- Not financial advice - for educational purposes only

## Project Structure

- `app.py` - Main Streamlit application
- `requirements.txt` - Python dependencies
- `CLAUDE.md` - Development documentation
- Original analysis scripts:
  - `dcf1_wacc_v2_ilg_michael.py` - Original WACC calculator
  - `dcf2_historical_analysis_ilg_michael.py` - Original historical analysis
  - `dcf3_dcf_model_ilg_michael.py` - Original DCF model

## License

This project is for educational purposes.

## Credits

Built with Claude Code by Anthropic.
