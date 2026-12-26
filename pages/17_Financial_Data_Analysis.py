from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DATA = Path(__file__).resolve().parents[1] / "data" / "financial_selected_stocks.csv"

@st.cache_data
def load_data(path, modified_ns):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values(["Name","date"])
    if df.duplicated(["Name","date"]).any():
        raise ValueError("Duplicate date/ticker records.")
    if df["close"].isna().any() or (df["close"] <= 0).any():
        raise ValueError("Positive closing prices are required.")
    return df

def analyze(prices):
    # All stocks must have observed prices on a common date grid.
    prices = prices.dropna()
    if prices.empty:
        raise ValueError("No common observations.")
    returns = prices.pct_change(fill_method=None)
    cumulative = prices.div(prices.iloc[0]).sub(1)
    summary = pd.DataFrame({
        "Average daily return": returns.mean(),
        "Daily volatility": returns.std(),
        "Min daily return": returns.min(),
        "Max daily return": returns.max(),
        "Cumulative price return": cumulative.iloc[-1],
    })
    return returns, cumulative, summary

def main():
    st.set_page_config(page_title="Financial Data Analysis", page_icon="📊",layout="wide")
    st.title("Financial Data Analysis")
    st.caption("Historical daily price analytics · AAPL, AMZN, MSFT · 2013–2018")
    st.info("Educational historical analysis, not live market data or investment advice. Price returns exclude separately calculated dividends, fees and taxes; corporate actions and price adjustments may affect comparisons.")
    try:
        raw = load_data(DATA, DATA.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Data unavailable: {exc}")
        st.stop()
    ticks = sorted(raw.Name.unique())
    with st.sidebar:
        st.header("Filters")
        chosen = st.multiselect("Tickers", ticks, default=ticks)
        start, end = raw.date.min().date(), raw.date.max().date()
        date_range = st.date_input("Date range", value=(start,end),min_value=start,max_value=end)
    if not chosen or len(date_range)!=2:
        st.warning("Select at least one ticker and both dates.")
        st.stop()
    a,b = map(pd.Timestamp,date_range)
    if a>b:
        st.warning("Select a valid date range.")
        st.stop()
    filtered = raw[raw.Name.isin(chosen) & raw.date.between(a,b)]
    prices = filtered.pivot(index="date",columns="Name",values="close").sort_index().reindex(columns=chosen)
    if len(prices.dropna()) < 2:
        st.warning("At least two common trading dates are required.")
        st.stop()
    if prices.isna().any().any():
        st.warning("Dates without a price for every selected ticker are excluded; changes may span multiple sessions.")
    prices = prices.dropna()
    returns,cumulative,summary = analyze(prices)
    a,b,c=st.columns(3)
    a.metric("Selected tickers",len(chosen))
    b.metric("Common trading dates",len(prices))
    c.metric("Date coverage",f"{prices.index[0].date()} – {prices.index[-1].date()}")
    st.subheader("Price performance comparison")
    st.dataframe(summary.style.format("{:.2%}"),use_container_width=True)
    prices_tab,returns_tab,risk_tab=st.tabs(["Prices & moving averages","Returns","Risk & correlation"])
    with prices_tab:
        st.subheader("Closing prices (USD)")
        st.line_chart(prices)
        ticker = st.selectbox("Moving averages for",chosen)
        series = prices[ticker]
        ma=pd.DataFrame({"Close":series,"MA 20":series.rolling(20).mean(),"MA 50":series.rolling(50).mean()})
        st.subheader(f"{ticker} price and moving averages (within selected dates)")
        st.line_chart(ma)
    with returns_tab:
        st.subheader("Cumulative price returns (%)")
        st.line_chart(cumulative*100)
        st.subheader("Daily price return distribution")
        fig,ax=plt.subplots(figsize=(9,4))
        for ticker in chosen:
            ax.hist(returns[ticker].dropna(),bins=50,alpha=.45,label=ticker)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Observations");ax.legend();fig.tight_layout()
        st.pyplot(fig);plt.close(fig)
    with risk_tab:
        st.subheader("Daily volatility versus average return")
        fig,ax=plt.subplots(figsize=(8,4))
        for ticker,row in summary.iterrows():
            ax.scatter(row["Daily volatility"],row["Average daily return"],s=100,label=ticker)
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Daily volatility");ax.set_ylabel("Average daily return");ax.legend();fig.tight_layout()
        st.pyplot(fig);plt.close(fig)
        st.subheader("Daily return correlation")
        st.dataframe(returns.corr().round(3),use_container_width=True)
    st.download_button("Download selected price and return statistics", summary.to_csv().encode("utf-8"),"financial_summary.csv","text/csv")
    st.caption("Source: [S&P 500 Stock Data — Kaggle](https://www.kaggle.com/datasets/camnugent/sandp500).")
if __name__=="__main__":
    main()
