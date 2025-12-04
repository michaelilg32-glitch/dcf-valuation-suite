import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import yfinance as yf
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="DCF Valuation Suite",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for data sharing
if 'wacc_result' not in st.session_state:
    st.session_state.wacc_result = None
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None

# Credit spreads table
CREDIT_SPREADS = [
    {"GreaterThan": -100000, "LessThan": 0.199999, "Rating": "D2/D", "Spread": 19.00},
    {"GreaterThan": 0.2, "LessThan": 0.649999, "Rating": "C2/C", "Spread": 15.50},
    {"GreaterThan": 0.65, "LessThan": 0.799999, "Rating": "Ca2/CC", "Spread": 10.10},
    {"GreaterThan": 0.8, "LessThan": 1.249999, "Rating": "Caa/CCC", "Spread": 7.28},
    {"GreaterThan": 1.25, "LessThan": 1.499999, "Rating": "B3/B-", "Spread": 4.42},
    {"GreaterThan": 1.5, "LessThan": 1.749999, "Rating": "B2/B", "Spread": 3.00},
    {"GreaterThan": 1.75, "LessThan": 1.999999, "Rating": "B1/B+", "Spread": 2.61},
    {"GreaterThan": 2, "LessThan": 2.249999, "Rating": "Ba2/BB", "Spread": 1.83},
    {"GreaterThan": 2.25, "LessThan": 2.499999, "Rating": "Ba1/BB+", "Spread": 1.55},
    {"GreaterThan": 2.5, "LessThan": 2.999999, "Rating": "Baa2/BBB", "Spread": 1.20},
    {"GreaterThan": 3, "LessThan": 4.249999, "Rating": "A3/A-", "Spread": 0.95},
    {"GreaterThan": 4.25, "LessThan": 5.499999, "Rating": "A2/A", "Spread": 0.85},
    {"GreaterThan": 5.5, "LessThan": 6.499999, "Rating": "A1/A+", "Spread": 0.77},
    {"GreaterThan": 6.5, "LessThan": 8.499999, "Rating": "Aa2/AA", "Spread": 0.60},
    {"GreaterThan": 8.5, "LessThan": 100000, "Rating": "Aaa/AAA", "Spread": 0.45}
]

# ================== UTILITY FUNCTIONS ==================

def get_credit_spread(rating):
    """Look up credit spread based on rating"""
    for entry in CREDIT_SPREADS:
        if entry["Rating"].lower() == rating.lower():
            return entry["Spread"] / 100
    return None

def calculate_wacc(ticker_symbol, rf, emrp, firm_rating, marg_tax_rate, index_symbol='^GSPC'):
    """Calculate WACC for a given ticker"""
    try:
        scale_factor = 1000000
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info
        company_name = info.get('longName', ticker_symbol)

        market_cap = info.get("marketCap", None)
        total_debt = info.get("totalDebt", None)

        if market_cap is None or total_debt is None:
            return {"error": f"Could not retrieve financial data for {ticker_symbol}"}

        market_cap_m = market_cap / scale_factor
        total_debt_m = total_debt / scale_factor

        w_E = market_cap / (market_cap + total_debt)
        w_D = total_debt / (market_cap + total_debt)

        stock_data = yf.download(ticker_symbol, period="5y", interval="1mo", auto_adjust=True, progress=False)
        index_data = yf.download(index_symbol, period="5y", interval="1mo", auto_adjust=True, progress=False)

        if stock_data.empty or index_data.empty:
            return {"error": f"Could not retrieve historical price data"}

        if isinstance(stock_data, pd.DataFrame):
            stock_prices = stock_data["Close"] if "Close" in stock_data.columns else stock_data.iloc[:, 3]
        else:
            stock_prices = stock_data

        if isinstance(index_data, pd.DataFrame):
            index_prices = index_data["Close"] if "Close" in index_data.columns else index_data.iloc[:, 3]
        else:
            index_prices = index_data

        stock_returns = stock_prices.pct_change().dropna() - rf
        index_returns = index_prices.pct_change().dropna() - rf

        stock_returns_series = pd.Series(np.array(stock_returns).flatten(), index=stock_returns.index, name='stock')
        index_returns_series = pd.Series(np.array(index_returns).flatten(), index=index_returns.index, name='index')
        combined = pd.concat([stock_returns_series, index_returns_series], axis=1).dropna()

        if len(combined) < 10:
            return {"error": "Insufficient historical data"}

        X = sm.add_constant(combined['index'])
        y = combined['stock']
        model = sm.OLS(y, X).fit()

        beta_name = [name for name in model.params.index if name != 'const'][0]
        beta = model.params[beta_name]
        beta_ci = model.conf_int().loc[beta_name]
        beta_lower, beta_upper = beta_ci[0], beta_ci[1]

        cost_of_equity = rf + beta * emrp
        cost_of_equity_lower = rf + beta_lower * emrp
        cost_of_equity_upper = rf + beta_upper * emrp

        credit_spread = get_credit_spread(firm_rating)
        if credit_spread is None:
            return {"error": f"Invalid credit rating"}

        cost_of_debt = rf + credit_spread

        wacc = (w_E * cost_of_equity) + (w_D * cost_of_debt * (1 - marg_tax_rate))
        wacc_lower = (w_E * cost_of_equity_lower) + (w_D * cost_of_debt * (1 - marg_tax_rate))
        wacc_upper = (w_E * cost_of_equity_upper) + (w_D * cost_of_debt * (1 - marg_tax_rate))

        return {
            "success": True,
            "company_name": company_name,
            "ticker": ticker_symbol,
            "market_cap": market_cap_m,
            "total_debt": total_debt_m,
            "w_E": w_E,
            "w_D": w_D,
            "beta": beta,
            "beta_lower": beta_lower,
            "beta_upper": beta_upper,
            "cost_of_equity": cost_of_equity,
            "cost_of_debt": cost_of_debt,
            "credit_spread": credit_spread,
            "wacc": wacc,
            "wacc_lower": wacc_lower,
            "wacc_upper": wacc_upper,
            "model": model,
            "regression_data": combined
        }
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}

def analyze_historical_financials(ticker_symbol, eff_tax_rate):
    """Analyze historical financial data for a company"""
    try:
        scale_factor = 1000000
        ticker = yf.Ticker(ticker_symbol)

        # Get financial statements
        income_statement = ticker.financials.T.sort_index()
        balance_sheet = ticker.balance_sheet.T.sort_index()
        cash_flow = ticker.cashflow.T.sort_index()

        if income_statement.empty or balance_sheet.empty or cash_flow.empty:
            return {"error": "Could not retrieve financial statements"}

        # Income Statement Analysis
        income_statement['Gross Margin'] = income_statement['Gross Profit'] / income_statement['Total Revenue']
        income_statement['EBIT Margin'] = income_statement['EBIT'] / income_statement['Total Revenue']
        income_statement['Revenue Growth'] = income_statement['Total Revenue'].pct_change()
        income_statement['EBIT Growth'] = income_statement['EBIT'].pct_change()
        income_statement['Tax Rate'] = income_statement['Tax Rate For Calcs']

        # Balance Sheet Analysis - NWC
        balance_sheet['Adj CA'] = balance_sheet['Current Assets'] - balance_sheet['Cash Cash Equivalents And Short Term Investments']
        balance_sheet['Adj CL'] = balance_sheet['Current Liabilities'] - balance_sheet['Current Debt And Capital Lease Obligation']
        balance_sheet['NWC'] = (balance_sheet['Adj CA'] - balance_sheet['Adj CL']) / scale_factor
        balance_sheet['Ch in NWC'] = balance_sheet['NWC'].diff()

        # Cash Flow Analysis
        cash_flow['Capital Expenditure(2)'] = -cash_flow['Capital Expenditure']

        # Merge data
        merged_df = pd.merge(
            cash_flow[['Capital Expenditure(2)', 'Depreciation And Amortization']],
            balance_sheet[['NWC', 'Ch in NWC']],
            left_index=True,
            right_index=True
        )

        # Calculate Reinvestment
        merged_df['Reinvestment'] = (
            merged_df['Capital Expenditure(2)'] -
            merged_df['Depreciation And Amortization'] +
            merged_df['Ch in NWC']
        )

        # Calculate NOPAT
        income_statement['NOPAT'] = income_statement['EBIT'] * (1 - eff_tax_rate) / scale_factor
        merged_df['NOPAT'] = income_statement['NOPAT']

        # Calculate Reinvestment Rate
        merged_df['Reinv Rate'] = merged_df['Reinvestment'] / merged_df['NOPAT']

        # Create final stats dataframe
        df_stats = income_statement[['Revenue Growth', 'EBIT Growth', 'Gross Margin', 'EBIT Margin', 'Tax Rate']].copy()
        df_stats = df_stats.merge(merged_df[['Reinv Rate']], left_index=True, right_index=True, how='left')

        # Calculate EBITDA Margin
        income_statement['EBITDA Margin'] = income_statement['EBITDA'] / income_statement['Total Revenue']

        return {
            "success": True,
            "ticker": ticker_symbol,
            "income_statement": income_statement,
            "balance_sheet": balance_sheet,
            "cash_flow": cash_flow,
            "df_stats": df_stats,
            "merged_df": merged_df,
            "scale_factor": scale_factor
        }
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}

# ================== HOME PAGE ==================

def show_home():
    st.title("📈 DCF Valuation Suite")
    st.markdown("### Professional Financial Analysis Tools")

    # Hero section
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    border-radius: 10px; color: white; margin: 1rem 0;'>
            <h2 style='margin: 0;'>Complete DCF Analysis Platform</h2>
            <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem;'>Calculate WACC • Analyze History • Value Companies</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Three columns for the three tools
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style='padding: 1.5rem; border: 2px solid #667eea; border-radius: 10px; height: 280px;'>
            <h3 style='color: #667eea;'>📊 WACC Calculator</h3>
            <p><strong>Calculate the weighted average cost of capital</strong></p>
            <ul style='font-size: 0.9rem;'>
                <li>Real-time market data</li>
                <li>Beta regression analysis</li>
                <li>Cost of equity & debt</li>
                <li>Confidence intervals</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style='padding: 1.5rem; border: 2px solid #f093fb; border-radius: 10px; height: 280px;'>
            <h3 style='color: #f093fb;'>📈 Historical Analysis</h3>
            <p><strong>Analyze past financial performance</strong></p>
            <ul style='font-size: 0.9rem;'>
                <li>4 years of financial data</li>
                <li>Growth rates & margins</li>
                <li>Reinvestment analysis</li>
                <li>Trend visualization</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style='padding: 1.5rem; border: 2px solid #4facfe; border-radius: 10px; height: 280px;'>
            <h3 style='color: #4facfe;'>💰 DCF Valuation</h3>
            <p><strong>Full discounted cash flow model</strong></p>
            <ul style='font-size: 0.9rem;'>
                <li>10-year projections</li>
                <li>Terminal value calculation</li>
                <li>Share price estimate</li>
                <li>Sensitivity analysis</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How it works section
    st.markdown("### 🚀 How It Works")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Independent Analysis**
        - Each tool works standalone
        - Use any tool individually
        - No sequential requirement

        **Data Sources**
        - Yahoo Finance for market data
        - Real-time financial statements
        - Historical price data
        """)

    with col2:
        st.markdown("""
        **Integrated Workflow**
        - Calculate WACC in Tab 1
        - Analyze history in Tab 2
        - Use both for DCF in Tab 3

        **Professional Features**
        - Statistical regression analysis
        - Confidence intervals
        - Interactive visualizations
        """)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick start
    st.info("👆 **Get Started:** Click on any tab above to begin your analysis")

    # Footer
    st.markdown("---")
    st.caption(f"DCF Valuation Suite • Powered by Yahoo Finance • {datetime.now().strftime('%Y-%m-%d')}")

# ================== TAB 1: WACC CALCULATOR ==================

def show_wacc_calculator():
    st.header("📊 WACC Calculator")
    st.markdown("Calculate the Weighted Average Cost of Capital for any publicly traded company")

    # Sidebar inputs
    with st.sidebar:
        st.subheader("Input Parameters")

        ticker_symbol = st.text_input("Ticker Symbol", value="MSFT", help="Enter stock ticker")
        ticker_symbol = ticker_symbol.upper().strip()

        rf = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=20.0, value=4.5, step=0.1)
        rf = rf / 100

        emrp = st.number_input("Equity Market Risk Premium (%)", min_value=0.0, max_value=20.0, value=5.0, step=0.1)
        emrp = emrp / 100

        rating_options = [entry["Rating"] for entry in CREDIT_SPREADS]
        firm_rating = st.selectbox("Firm Credit Rating", options=rating_options, index=rating_options.index("Aaa/AAA"))

        marg_tax_rate = st.number_input("Marginal Tax Rate (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
        marg_tax_rate = marg_tax_rate / 100

        index_symbol = st.selectbox("Market Index", options=["^GSPC", "^DJI", "^IXIC"], index=0)
        index_names = {"^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ"}

        calculate_button = st.button("Calculate WACC", type="primary", use_container_width=True)

    # Main content
    if calculate_button:
        if not ticker_symbol:
            st.error("Please enter a ticker symbol")
        else:
            with st.spinner(f"Fetching data and calculating WACC for {ticker_symbol}..."):
                result = calculate_wacc(ticker_symbol, rf, emrp, firm_rating, marg_tax_rate, index_symbol)

            if "error" in result:
                st.error(result["error"])
            else:
                # Save to session state
                st.session_state.wacc_result = result

                st.success(f"✅ Successfully calculated WACC for {result['company_name']} ({ticker_symbol})")

                # Key metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Market Cap", f"${result['market_cap']:,.2f}M")
                with col2:
                    st.metric("Total Debt", f"${result['total_debt']:,.2f}M")
                with col3:
                    st.metric("Equity Weight", f"{result['w_E']:.2%}")
                with col4:
                    st.metric("Debt Weight", f"{result['w_D']:.2%}")

                st.markdown("---")

                # WACC Results
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📈 Cost Components")
                    st.metric("Beta", f"{result['beta']:.4f}")
                    st.caption(f"95% CI: [{result['beta_lower']:.4f}, {result['beta_upper']:.4f}]")
                    st.metric("Cost of Equity", f"{result['cost_of_equity']:.2%}")
                    st.metric("Cost of Debt", f"{result['cost_of_debt']:.2%}")
                    st.caption(f"Credit Spread: {result['credit_spread']:.2%}")

                with col2:
                    st.subheader("🎯 WACC Results")
                    st.markdown(f"### **{result['wacc']:.2%}**")
                    st.caption("Weighted Average Cost of Capital")
                    st.markdown("**WACC Range (95% CI):**")
                    st.markdown(f"""
                    | | WACC |
                    |---------|---------|
                    | Lower CI | {result['wacc_lower']:.2%} |
                    | **Estimate** | **{result['wacc']:.2%}** |
                    | Upper CI | {result['wacc_upper']:.2%} |
                    """)

                st.markdown("---")

                # Regression plot
                st.subheader("📊 Beta Regression Analysis")
                st.caption(f"{ticker_symbol} Returns vs. {index_names[index_symbol]} Returns")

                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(result['regression_data']['index'], result['regression_data']['stock'],
                          alpha=0.5, label='Monthly Returns')
                x_line = np.linspace(result['regression_data']['index'].min(),
                                    result['regression_data']['index'].max(), 100)
                y_line = result['model'].params['const'] + result['model'].params.iloc[1] * x_line
                ax.plot(x_line, y_line, 'r-', linewidth=2, label=f'Regression Line (β={result["beta"]:.4f})')
                ax.set_xlabel(f'{index_names[index_symbol]} Excess Returns')
                ax.set_ylabel(f'{ticker_symbol} Excess Returns')
                ax.set_title(f'Beta Calculation: {ticker_symbol} vs. {index_names[index_symbol]}')
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)

                with st.expander("📋 Regression Statistics"):
                    st.text(result['model'].summary())

    else:
        st.info("👈 Enter your parameters in the sidebar and click 'Calculate WACC' to begin")
        st.markdown("""
        ### How to Use This Calculator
        1. **Enter Ticker Symbol**: Input the stock ticker
        2. **Set Risk-Free Rate**: Enter current risk-free rate
        3. **Configure Parameters**: Adjust EMRP, credit rating, tax rate
        4. **Calculate**: Click the button to run analysis

        ### What is WACC?
        WACC represents a firm's average cost of capital from all sources, weighted by their proportions.

        **Formula:** WACC = (E/V × Re) + (D/V × Rd × (1-Tc))
        """)

# ================== TAB 2: HISTORICAL ANALYSIS ==================

def show_historical_analysis():
    st.header("📈 Historical Financial Analysis")
    st.markdown("Analyze 4 years of historical financial performance")

    # Sidebar inputs
    with st.sidebar:
        st.subheader("Input Parameters")

        ticker_symbol = st.text_input("Ticker Symbol", value="MSFT", help="Enter stock ticker", key="hist_ticker")
        ticker_symbol = ticker_symbol.upper().strip()

        eff_tax_rate = st.number_input("Effective Tax Rate (%)", min_value=0.0, max_value=100.0, value=19.0, step=1.0)
        eff_tax_rate = eff_tax_rate / 100

        analyze_button = st.button("Analyze Historical Data", type="primary", use_container_width=True)

    # Main content
    if analyze_button:
        if not ticker_symbol:
            st.error("Please enter a ticker symbol")
        else:
            with st.spinner(f"Fetching and analyzing historical data for {ticker_symbol}..."):
                result = analyze_historical_financials(ticker_symbol, eff_tax_rate)

            if "error" in result:
                st.error(result["error"])
            else:
                # Save to session state
                st.session_state.historical_data = result

                st.success(f"✅ Successfully analyzed historical data for {ticker_symbol}")

                # Display key metrics over time
                st.subheader("📊 Key Financial Metrics (Last 4 Years)")

                # Format and display stats
                display_stats = result['df_stats'].copy()
                # Format as percentages manually
                for col in ['Revenue Growth', 'EBIT Growth', 'Gross Margin', 'EBIT Margin', 'Tax Rate', 'Reinv Rate']:
                    if col in display_stats.columns:
                        display_stats[col] = display_stats[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "N/A")
                # Convert to HTML to avoid pyarrow
                st.markdown(display_stats.to_html(), unsafe_allow_html=True)

                st.markdown("---")

                # Growth Rates
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📈 Growth Rates")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    dates = result['df_stats'].index
                    ax.plot(dates, result['df_stats']['Revenue Growth'] * 100, marker='o', label='Revenue Growth', linewidth=2)
                    ax.plot(dates, result['df_stats']['EBIT Growth'] * 100, marker='s', label='EBIT Growth', linewidth=2)
                    ax.set_xlabel('Year')
                    ax.set_ylabel('Growth Rate (%)')
                    ax.set_title('Historical Growth Rates')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

                with col2:
                    st.subheader("📊 Margins")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    ax.plot(dates, result['df_stats']['Gross Margin'] * 100, marker='o', label='Gross Margin', linewidth=2)
                    ax.plot(dates, result['df_stats']['EBIT Margin'] * 100, marker='s', label='EBIT Margin', linewidth=2)
                    ax.set_xlabel('Year')
                    ax.set_ylabel('Margin (%)')
                    ax.set_title('Historical Margins')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

                st.markdown("---")

                # Reinvestment Analysis
                st.subheader("💰 Reinvestment Analysis")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Reinvestment Components ($M):**")
                    reinv_display = result['merged_df'][['Capital Expenditure(2)', 'Depreciation And Amortization',
                                                          'Ch in NWC', 'Reinvestment']].copy()
                    # Format manually
                    for col in reinv_display.columns:
                        reinv_display[col] = reinv_display[col].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "N/A")
                    # Convert to HTML to avoid pyarrow
                    st.markdown(reinv_display.to_html(), unsafe_allow_html=True)

                with col2:
                    st.markdown("**NOPAT and Reinvestment Rate:**")
                    nopat_display = result['merged_df'][['NOPAT', 'Reinvestment', 'Reinv Rate']].copy()
                    # Format manually
                    nopat_display['NOPAT'] = nopat_display['NOPAT'].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "N/A")
                    nopat_display['Reinvestment'] = nopat_display['Reinvestment'].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "N/A")
                    nopat_display['Reinv Rate'] = nopat_display['Reinv Rate'].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "N/A")
                    # Convert to HTML to avoid pyarrow
                    st.markdown(nopat_display.to_html(), unsafe_allow_html=True)

                # Reinvestment Rate Chart
                st.subheader("📉 Reinvestment Rate Over Time")
                fig, ax = plt.subplots(figsize=(10, 5))
                reinv_dates = result['merged_df'].index
                ax.plot(reinv_dates, result['merged_df']['Reinv Rate'] * 100, marker='o', linewidth=2, color='#667eea')
                ax.set_xlabel('Year')
                ax.set_ylabel('Reinvestment Rate (%)')
                ax.set_title('Historical Reinvestment Rate')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                st.pyplot(fig)

    else:
        st.info("👈 Enter parameters in the sidebar and click 'Analyze Historical Data' to begin")
        st.markdown("""
        ### What You'll Get
        This analysis provides a comprehensive view of the company's historical financial performance:

        **Growth Analysis:**
        - Revenue and EBIT growth rates over 4 years
        - Trend identification and consistency

        **Profitability Metrics:**
        - Gross and EBIT margins
        - Margin stability and trends

        **Reinvestment Analysis:**
        - Capital expenditures and depreciation
        - Working capital changes
        - Reinvestment rates (crucial for DCF projections)

        ### How to Use
        1. Enter the ticker symbol
        2. Set the effective tax rate
        3. Click analyze to see 4 years of historical data
        4. Use these insights for your DCF projections
        """)

# ================== DCF CALCULATION FUNCTION ==================

def calculate_dcf_valuation(ticker_symbol, wacc, eff_tax_rate, ss_growth,
                            growth_pattern, ebit_margin_pattern, reinv_rate_pattern):
    """Calculate full DCF valuation"""
    try:
        scale_factor = 1000000
        ticker = yf.Ticker(ticker_symbol)

        # Get company info
        info = ticker.info
        company_name = info.get('longName', ticker_symbol)

        # Get shares outstanding
        shares_outstanding = info.get('sharesOutstanding', None)
        if not shares_outstanding:
            return {"error": "Could not retrieve shares outstanding data"}

        # Get LTM revenue from last 4 quarters
        ltm_data = ticker.quarterly_financials.T.sort_index()
        if ltm_data.empty or len(ltm_data) < 4:
            return {"error": "Insufficient quarterly data"}

        ltm_data = ltm_data.iloc[-4:]
        ltm_revenue = float(ltm_data["Total Revenue"].iloc[:4].sum()) / scale_factor
        most_recent_date = pd.to_datetime(ltm_data.index[-1]).date()

        # Project revenue
        revenues = [ltm_revenue]
        for g in growth_pattern:
            revenues.append(revenues[-1] * (1 + g))
        revenues = revenues[1:]  # Remove LTM base

        # Calculate EBIT, NOPAT, Reinvestment, FCF
        ebit = [rev * margin for rev, margin in zip(revenues, ebit_margin_pattern)]
        nopat = [e * (1 - eff_tax_rate) for e in ebit]
        reinvestment = [n * rate for n, rate in zip(nopat, reinv_rate_pattern)]
        fcf = [n - r for n, r in zip(nopat, reinvestment)]

        # Create projections dataframe
        years = list(range(1, len(growth_pattern) + 1))
        projections = pd.DataFrame({
            'Year': years,
            'Revenue': revenues,
            'Revenue Growth': growth_pattern,
            'EBIT': ebit,
            'EBIT Margin': ebit_margin_pattern,
            'NOPAT': nopat,
            'Reinvestment': reinvestment,
            'Reinv Rate': reinv_rate_pattern,
            'FCF': fcf
        })

        # Discount FCF to present
        projections['Discount Factor'] = [1 / ((1 + wacc) ** year) for year in years]
        projections['Discounted FCF'] = projections['FCF'] * projections['Discount Factor']

        # Terminal value
        fcf_last = projections['FCF'].iloc[-1]
        final_year = projections['Year'].iloc[-1]
        terminal_value = fcf_last * (1 + ss_growth) / (wacc - ss_growth)
        pv_terminal_value = terminal_value / ((1 + wacc) ** final_year)

        # Enterprise value
        pv_fcf_sum = projections['Discounted FCF'].sum()
        enterprise_value = pv_fcf_sum + pv_terminal_value

        # Get debt and cash
        balance_sheet = ticker.quarterly_balance_sheet.T.sort_index()
        total_debt = balance_sheet["Total Debt"].iloc[-1] if "Total Debt" in balance_sheet.columns else 0
        total_cash = balance_sheet["Cash And Cash Equivalents"].iloc[-1] if "Cash And Cash Equivalents" in balance_sheet.columns else 0

        # Equity value and share price
        equity_value = enterprise_value - (total_debt / scale_factor) + (total_cash / scale_factor)
        share_price = (equity_value * scale_factor) / shares_outstanding

        # Get current market price for comparison
        current_price = ticker.info.get('currentPrice', None)

        return {
            "success": True,
            "company_name": company_name,
            "ticker": ticker_symbol,
            "ltm_revenue": ltm_revenue,
            "most_recent_date": most_recent_date,
            "projections": projections,
            "terminal_value": terminal_value,
            "pv_terminal_value": pv_terminal_value,
            "pv_fcf_sum": pv_fcf_sum,
            "enterprise_value": enterprise_value,
            "total_debt": total_debt / scale_factor,
            "total_cash": total_cash / scale_factor,
            "equity_value": equity_value,
            "share_price": share_price,
            "shares_outstanding": shares_outstanding / scale_factor,
            "current_price": current_price,
            "scale_factor": scale_factor
        }
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}

# ================== TAB 3: DCF MODEL ==================

def show_dcf_model():
    st.header("💰 Full DCF Valuation Model")
    st.markdown("Complete discounted cash flow valuation with projections and sensitivity analysis")

    # Sidebar for inputs
    st.sidebar.header("DCF Model Inputs")

    # Auto-fill ticker and WACC from session state if available
    default_ticker = st.session_state.wacc_result['ticker'] if st.session_state.wacc_result else "MSFT"
    default_wacc = st.session_state.wacc_result['wacc'] * 100 if st.session_state.wacc_result else 10.0

    ticker_symbol = st.sidebar.text_input("Ticker Symbol", value=default_ticker, help="Enter stock ticker (e.g., MSFT, AAPL, GOOGL)")
    ticker_symbol = ticker_symbol.upper().strip()

    # Show WACC source
    if st.session_state.wacc_result and st.session_state.wacc_result['ticker'] == ticker_symbol:
        st.sidebar.success(f"✅ Using WACC from Tab 1: {default_wacc:.2f}%")

    wacc_input = st.sidebar.number_input("WACC (%)", min_value=0.0, max_value=50.0, value=default_wacc, step=0.1,
                                         help="Weighted Average Cost of Capital (auto-filled from Tab 1 if available)")
    wacc = wacc_input / 100

    eff_tax_rate = st.sidebar.number_input("Effective Tax Rate (%)", min_value=0.0, max_value=100.0, value=19.0, step=1.0,
                                           help="Effective tax rate for NOPAT calculation")
    eff_tax_rate = eff_tax_rate / 100

    ss_growth = st.sidebar.number_input("Terminal Growth Rate (%)", min_value=0.0, max_value=10.0, value=3.0, step=0.1,
                                        help="Perpetual growth rate for terminal value")
    ss_growth = ss_growth / 100

    st.sidebar.markdown("---")
    st.sidebar.subheader("10-Year Projection Assumptions")

    # Growth pattern
    st.sidebar.markdown("**Revenue Growth Rates (%)**")
    growth_cols = st.sidebar.columns(5)
    growth_pattern = []
    default_growth = [20, 15, 15, 12, 10, 8, 6, 5, 4, 3]
    for i in range(10):
        col_idx = i % 5
        with growth_cols[col_idx]:
            g = st.number_input(f"Y{i+1}", min_value=-50.0, max_value=100.0, value=float(default_growth[i]),
                               step=1.0, key=f"growth_{i}", label_visibility="visible")
            growth_pattern.append(g / 100)

    # EBIT margin pattern
    st.sidebar.markdown("**EBIT Margins (%)**")
    margin_cols = st.sidebar.columns(5)
    ebit_margin_pattern = []
    default_margins = [46, 46, 46, 45, 44, 43, 42, 41, 40, 40]
    for i in range(10):
        col_idx = i % 5
        with margin_cols[col_idx]:
            m = st.number_input(f"Y{i+1}", min_value=0.0, max_value=100.0, value=float(default_margins[i]),
                               step=1.0, key=f"margin_{i}", label_visibility="visible")
            ebit_margin_pattern.append(m / 100)

    # Reinvestment rate pattern
    st.sidebar.markdown("**Reinvestment Rates (%)**")
    reinv_cols = st.sidebar.columns(5)
    reinv_rate_pattern = []
    default_reinv = [40, 40, 38, 35, 33, 30, 28, 25, 23, 20]
    for i in range(10):
        col_idx = i % 5
        with reinv_cols[col_idx]:
            r = st.number_input(f"Y{i+1}", min_value=0.0, max_value=100.0, value=float(default_reinv[i]),
                               step=1.0, key=f"reinv_{i}", label_visibility="visible")
            reinv_rate_pattern.append(r / 100)

    calculate_button = st.sidebar.button("Calculate DCF Valuation", type="primary", use_container_width=True)

    # Main content
    if calculate_button:
        if not ticker_symbol:
            st.error("Please enter a ticker symbol")
        else:
            with st.spinner(f"Calculating DCF valuation for {ticker_symbol}..."):
                result = calculate_dcf_valuation(ticker_symbol, wacc, eff_tax_rate, ss_growth,
                                                 growth_pattern, ebit_margin_pattern, reinv_rate_pattern)

            if "error" in result:
                st.error(result["error"])
            else:
                # Display results
                st.success(f"✅ Successfully calculated DCF valuation for {result['company_name']} ({ticker_symbol})")

                # Key valuation metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("DCF Share Price", f"${result['share_price']:.2f}")
                with col2:
                    st.metric("Current Price", f"${result['current_price']:.2f}")
                with col3:
                    upside = ((result['share_price'] - result['current_price']) / result['current_price']) * 100
                    st.metric("Upside/Downside", f"{upside:+.1f}%")
                with col4:
                    st.metric("Equity Value", f"${result['equity_value']:,.2f}M")

                st.markdown("---")

                # LTM Starting Point
                st.subheader("📍 Starting Point")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("LTM Revenue", f"${result['ltm_revenue']:,.2f}M")
                with col2:
                    st.metric("Total Shares", f"{result['shares_outstanding']:,.0f}")

                st.markdown("---")

                # Projections Table
                st.subheader("📊 10-Year Financial Projections")

                # Format projections DataFrame for display
                display_proj = result['projections'].copy()
                display_proj['Year'] = display_proj['Year'].astype(int)

                # Format all numeric columns
                for col in ['Revenue', 'EBIT', 'NOPAT', 'Reinvestment', 'FCF', 'Discount Factor', 'Discounted FCF']:
                    if col == 'Discount Factor':
                        display_proj[col] = display_proj[col].apply(lambda x: f"{x:.4f}")
                    else:
                        display_proj[col] = display_proj[col].apply(lambda x: f"${x:,.2f}M")

                for col in ['Revenue Growth', 'EBIT Margin', 'Reinv Rate']:
                    display_proj[col] = display_proj[col].apply(lambda x: f"{x:.1%}")

                # Display as HTML table (avoid pyarrow)
                st.markdown(display_proj.to_html(index=False), unsafe_allow_html=True)

                st.markdown("---")

                # Valuation Breakdown
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("💵 Valuation Components")

                    valuation_data = {
                        "Component": [
                            "PV of Projected FCF",
                            "Terminal Value",
                            "PV of Terminal Value",
                            "Enterprise Value",
                            "Less: Total Debt",
                            "Plus: Cash & Equivalents",
                            "Equity Value"
                        ],
                        "Value ($M)": [
                            f"${result['pv_fcf_sum']:,.2f}",
                            f"${result['terminal_value']:,.2f}",
                            f"${result['pv_terminal_value']:,.2f}",
                            f"${result['enterprise_value']:,.2f}",
                            f"$({result['total_debt']:,.2f})",
                            f"${result['total_cash']:,.2f}",
                            f"${result['equity_value']:,.2f}"
                        ]
                    }

                    val_df = pd.DataFrame(valuation_data)
                    st.markdown(val_df.to_html(index=False), unsafe_allow_html=True)

                with col2:
                    st.subheader("🎯 Per Share Analysis")

                    st.markdown(f"""
                    | Metric | Value |
                    |--------|-------|
                    | Equity Value | ${result['equity_value']:,.2f}M |
                    | Shares Outstanding | {result['shares_outstanding']:,.0f} |
                    | **DCF Share Price** | **${result['share_price']:.2f}** |
                    | Current Market Price | ${result['current_price']:.2f} |
                    | **Upside/(Downside)** | **{upside:+.1f}%** |
                    """)

                    if upside > 0:
                        st.success(f"📈 Stock appears {upside:.1f}% undervalued")
                    else:
                        st.warning(f"📉 Stock appears {abs(upside):.1f}% overvalued")

                st.markdown("---")

                # Sensitivity Analysis
                if st.session_state.wacc_result and st.session_state.wacc_result['ticker'] == ticker_symbol:
                    st.subheader("🔬 Sensitivity Analysis")
                    st.caption("Share price sensitivity across WACC confidence interval")

                    # Calculate valuations at different WACCs
                    wacc_lower = st.session_state.wacc_result['wacc_lower']
                    wacc_upper = st.session_state.wacc_result['wacc_upper']

                    result_lower = calculate_dcf_valuation(ticker_symbol, wacc_lower, eff_tax_rate, ss_growth,
                                                          growth_pattern, ebit_margin_pattern, reinv_rate_pattern)
                    result_upper = calculate_dcf_valuation(ticker_symbol, wacc_upper, eff_tax_rate, ss_growth,
                                                          growth_pattern, ebit_margin_pattern, reinv_rate_pattern)

                    if "error" not in result_lower and "error" not in result_upper:
                        sensitivity_data = {
                            "Scenario": ["Lower WACC (95% CI)", "Base Case", "Upper WACC (95% CI)"],
                            "WACC": [f"{wacc_lower:.2%}", f"{wacc:.2%}", f"{wacc_upper:.2%}"],
                            "Share Price": [f"${result_lower['share_price']:.2f}",
                                          f"${result['share_price']:.2f}",
                                          f"${result_upper['share_price']:.2f}"],
                            "vs Current Price": [
                                f"{((result_lower['share_price'] - result['current_price']) / result['current_price'] * 100):+.1f}%",
                                f"{upside:+.1f}%",
                                f"{((result_upper['share_price'] - result['current_price']) / result['current_price'] * 100):+.1f}%"
                            ]
                        }

                        sens_df = pd.DataFrame(sensitivity_data)
                        st.markdown(sens_df.to_html(index=False), unsafe_allow_html=True)

                        st.caption(f"Valuation range: ${result_upper['share_price']:.2f} - ${result_lower['share_price']:.2f}")

                # Historical Price Chart
                st.markdown("---")
                st.subheader("📈 Price Comparison")
                st.caption(f"{ticker_symbol} Historical Price vs. DCF Valuation")

                # Get 1-year price history
                ticker_obj = yf.Ticker(ticker_symbol)
                hist_data = ticker_obj.history(period="1y")

                if not hist_data.empty:
                    fig, ax = plt.subplots(figsize=(10, 6))

                    # Plot historical prices
                    ax.plot(hist_data.index, hist_data['Close'], label='Historical Price', linewidth=2)

                    # Plot DCF valuation line
                    ax.axhline(y=result['share_price'], color='g', linestyle='--', linewidth=2,
                              label=f'DCF Valuation: ${result["share_price"]:.2f}')

                    # Add sensitivity range if available
                    if st.session_state.wacc_result and st.session_state.wacc_result['ticker'] == ticker_symbol:
                        if "error" not in result_lower and "error" not in result_upper:
                            ax.axhline(y=result_lower['share_price'], color='g', linestyle=':', alpha=0.5,
                                      label=f'DCF Range: ${result_upper["share_price"]:.2f} - ${result_lower["share_price"]:.2f}')
                            ax.axhline(y=result_upper['share_price'], color='g', linestyle=':', alpha=0.5)
                            ax.fill_between(hist_data.index, result_lower['share_price'], result_upper['share_price'],
                                          alpha=0.2, color='green')

                    ax.set_xlabel('Date')
                    ax.set_ylabel('Price ($)')
                    ax.set_title(f'{ticker_symbol} Historical Price vs. DCF Valuation')
                    ax.legend()
                    ax.grid(True, alpha=0.3)

                    st.pyplot(fig)

    else:
        # Welcome message
        st.info("👈 Configure your DCF assumptions in the sidebar and click 'Calculate DCF Valuation' to begin")

        # Show integration status
        if st.session_state.wacc_result:
            st.success(f"✅ WACC data available from Tab 1: {st.session_state.wacc_result['ticker']} - WACC: {st.session_state.wacc_result['wacc']:.2%}")

        if st.session_state.historical_data:
            st.success(f"✅ Historical data available from Tab 2: {st.session_state.historical_data['ticker']}")

        st.markdown("""
        ### How to Use This Calculator

        1. **Enter Ticker Symbol**: Input the stock ticker of the company to value
        2. **Set WACC**: Use auto-filled WACC from Tab 1 or enter manually
        3. **Configure Projections**: Adjust 10-year growth, margin, and reinvestment assumptions
        4. **Set Terminal Growth**: Enter perpetual growth rate for terminal value
        5. **Calculate**: Click the button to run the DCF analysis

        ### DCF Methodology

        The DCF model calculates intrinsic equity value by:

        1. **LTM Starting Point**: Uses last twelve months revenue as baseline
        2. **Project Cash Flows**: Forecasts 10 years of Free Cash Flow (FCF)
        3. **Discount to Present**: Applies WACC discount rate to future cash flows
        4. **Terminal Value**: Calculates perpetuity value using Gordon Growth Model
        5. **Equity Value**: Adjusts enterprise value for debt and cash
        6. **Share Price**: Divides equity value by shares outstanding

        **Formula:** Equity Value = PV(FCF₁₋₁₀) + PV(Terminal Value) - Debt + Cash
        """)


# ================== MAIN APP ==================

def main():
    # Create tabs
    tab_home, tab_wacc, tab_historical, tab_dcf = st.tabs([
        "🏠 Home",
        "📊 WACC Calculator",
        "📈 Historical Analysis",
        "💰 DCF Valuation"
    ])

    with tab_home:
        show_home()

    with tab_wacc:
        show_wacc_calculator()

    with tab_historical:
        show_historical_analysis()

    with tab_dcf:
        show_dcf_model()

if __name__ == "__main__":
    main()
