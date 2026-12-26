from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data" / "supply_chain_data.csv"

@st.cache_data
def load_data(path, modified_ns):
    return pd.read_csv(path)

def summarize(df):
    return {
        "revenue": df["Revenue generated"].sum(),
        "units": df["Number of products sold"].sum(),
        "skus": df["SKU"].nunique(),
        "suppliers": df["Supplier name"].nunique(),
        "stock": df["Stock levels"].sum(),
    }

def mean_by(df, group, cols):
    return df.groupby(group)[cols].mean()

def main():
    st.set_page_config(page_title="Supply Chain Analysis", page_icon="📦", layout="wide")
    st.title("📦 Supply Chain Analysis")
    st.caption("Sales, inventory, procurement, quality and logistics")
    st.info("Educational sample; not a live operational dashboard. Currency and time units are unspecified. Averages are unweighted across records.")
    try:
        raw = load_data(DATA, DATA.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Data unavailable: {exc}")
        st.stop()
    with st.sidebar:
        st.header("Filters")
        product_options = sorted(raw["Product type"].unique())
        supplier_options = sorted(raw["Supplier name"].unique())
        mode_options = sorted(raw["Transportation modes"].unique())
        products = st.multiselect("Product categories", product_options, default=product_options)
        suppliers = st.multiselect("Suppliers", supplier_options, default=supplier_options)
        modes = st.multiselect("Transportation modes", mode_options, default=mode_options)
    df = raw[raw["Product type"].isin(products) & raw["Supplier name"].isin(suppliers) & raw["Transportation modes"].isin(modes)]
    if df.empty:
        st.warning("No records match the selected filters.")
        st.stop()
    m = summarize(df)
    cols = st.columns(5)
    cols[0].metric("Revenue", f'{m["revenue"]:,.2f}')
    cols[1].metric("Units sold", f'{m["units"]:,}')
    cols[2].metric("Unique SKUs", m["skus"])
    cols[3].metric("Suppliers", m["suppliers"])
    cols[4].metric("Stock units", f'{m["stock"]:,}')
    sales, inventory, supplier, quality, logistics = st.tabs(["Sales", "Inventory", "Suppliers", "Production & Quality", "Logistics"])
    with sales:
        cat = df.groupby("Product type")[["Revenue generated", "Number of products sold"]].sum()
        a,b = st.columns(2)
        with a:
            st.subheader("Revenue by category")
            st.bar_chart(cat["Revenue generated"])
        with b:
            st.subheader("Units sold by category")
            st.bar_chart(cat["Number of products sold"])
        st.subheader("Top 10 SKUs by revenue")
        st.dataframe(df[["SKU", "Product type", "Revenue generated"]].nlargest(10, "Revenue generated").round(2), hide_index=True, use_container_width=True)
    with inventory:
        st.subheader("Stock by category")
        st.bar_chart(df.groupby("Product type")["Stock levels"].sum())
        st.metric("Zero-stock SKUs", int(df.loc[df["Stock levels"] == 0, "SKU"].nunique()))
        st.subheader("Low-stock SKUs")
        st.dataframe(df[["SKU", "Product type", "Stock levels", "Number of products sold"]].nsmallest(10, "Stock levels"), hide_index=True, use_container_width=True)
        st.caption("Stock levels alone do not establish replenishment urgency.")
    with supplier:
        perf = mean_by(df, "Supplier name", ["Lead time", "Defect rates", "Manufacturing costs"])
        st.subheader("Supplier KPI comparison")
        a,b,c = st.columns(3)
        for col,metric in zip([a,b,c],perf.columns):
            with col:
                st.write(f"Average {metric.lower()}")
                st.bar_chart(perf[metric])
        st.dataframe(perf.round(2), use_container_width=True)
        st.caption("Compare only similar products and operating conditions. Cost fields are not verified as supplier-specific invoices.")
    with quality:
        prod = df.groupby("Product type").agg({"Production volumes":"sum", "Manufacturing costs":"mean", "Defect rates":"mean"})
        st.subheader("Manufacturing by category")
        st.dataframe(prod.round(2), use_container_width=True)
        q = df["Inspection results"].value_counts().reindex(["Pass","Fail","Pending"], fill_value=0)
        st.subheader("Inspection results")
        st.bar_chart(q)
        completed = int(q["Pass"] + q["Fail"])
        if completed:
            st.metric("Failed completed inspections", f'{q["Fail"] / completed:.1%}')
        else:
            st.caption("No completed inspections in the selection.")
    with logistics:
        t = mean_by(df, "Transportation modes", ["Shipping costs","Shipping times","Costs"])
        a,b = st.columns(2)
        with a:
            st.subheader("Average shipping cost")
            st.bar_chart(t["Shipping costs"])
        with b:
            st.subheader("Average shipping time")
            st.bar_chart(t["Shipping times"])
        st.dataframe(t.round(2), use_container_width=True)
        st.caption("The separate Costs and Shipping costs fields are not assumed additive. Differences may reflect routes, product mix or load sizes.")
    st.divider()
    st.subheader("Filtered source records")
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Download filtered CSV", df.to_csv(index=False).encode("utf-8"), "supply_chain_filtered.csv", "text/csv")
    st.caption("Source: [Supply Chain Analysis — Kaggle](https://www.kaggle.com/datasets/harshsingh2209/supply-chain-analysis).")

if __name__ == "__main__":
    main()
