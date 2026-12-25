"""Customer segmentation (RFM) and churn-risk modelling on the UCI Online Retail dataset.

Outputs Power BI-ready tables in data/processed/, charts in reports/figures/
and metrics in reports/metrics.json.
"""
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def load_transactions() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    xlsx = RAW / "Online Retail.xlsx"
    if not xlsx.exists():
        archive = RAW / "online_retail.zip"
        urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW)
    df = pd.read_excel(xlsx)
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]  # cancellations
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df.sort_values("InvoiceDate")


def rfm_table(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    grouped = df.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        frequency=("InvoiceNo", "nunique"),
        monetary=("Revenue", "sum"),
        items=("Quantity", "sum"),
        country=("Country", lambda s: s.mode().iat[0]),
    )
    grouped["recency_days"] = (snapshot - grouped["last_purchase"]).dt.days
    for col, ascending in [("recency_days", False), ("frequency", True), ("monetary", True)]:
        grouped[col[0].upper() + "_score"] = pd.qcut(
            grouped[col].rank(method="first"), 5, labels=range(1, 6)
        ).astype(int) if ascending else pd.qcut(
            grouped[col].rank(method="first"), 5, labels=range(5, 0, -1)
        ).astype(int)
    grouped["rfm_score"] = grouped[["R_score", "F_score", "M_score"]].sum(axis=1)

    def segment(row):
        if row.R_score >= 4 and row.F_score >= 4:
            return "Champions"
        if row.F_score >= 4:
            return "Loyal"
        if row.R_score >= 4 and row.F_score <= 2:
            return "New / promising"
        if row.R_score <= 2 and row.F_score >= 3:
            return "At risk"
        if row.R_score <= 2:
            return "Lost / hibernating"
        return "Needs attention"

    grouped["segment"] = grouped.apply(segment, axis=1)
    return grouped.reset_index()


def churn_model(df: pd.DataFrame) -> dict:
    """Features from Dec 2010-Aug 2011 predict no purchase Sep-Nov 2011.

    Splitting by time (not randomly over rows) avoids leaking the future
    into the features.
    """
    cutoff = pd.Timestamp("2011-09-01")
    history = df[df.InvoiceDate < cutoff]
    # Label window is exactly Sep-Nov 2011; December rows are excluded so
    # the label matches the documented 3-month churn definition.
    future = df[(df.InvoiceDate >= cutoff) & (df.InvoiceDate < "2011-12-01")]
    features = rfm_table(history, cutoff)
    active = set(future.CustomerID.unique())
    features["churned"] = (~features.CustomerID.isin(active)).astype(int)
    X = features[["recency_days", "frequency", "monetary", "items", "rfm_score"]]
    y = features["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "report": classification_report(y_test, pred, output_dict=True),
        }
        if name == "random_forest":
            ConfusionMatrixDisplay.from_predictions(y_test, pred)
            plt.title("Churn model - confusion matrix (Random Forest)")
            plt.tight_layout()
            plt.savefig(FIGURES / "churn_confusion_matrix.png", dpi=160)
            plt.close()
            importances = pd.Series(model.feature_importances_, index=X.columns)
            importances.sort_values().plot.barh(color="#2a7f62")
            plt.title("What drives churn risk?")
            plt.tight_layout()
            plt.savefig(FIGURES / "churn_feature_importance.png", dpi=160)
            plt.close()
    results["churn_rate"] = round(float(y.mean()), 4)
    results["customers_modelled"] = int(len(features))
    return results


def charts(df: pd.DataFrame, rfm: pd.DataFrame) -> None:
    monthly = (df.set_index("InvoiceDate").resample("ME")["Revenue"].sum())
    monthly.plot(color="#2456a6", marker="o")
    plt.title("Monthly revenue (GBP)")
    plt.ylabel("Revenue")
    plt.tight_layout(); plt.savefig(FIGURES / "monthly_revenue.png", dpi=160); plt.close()

    seg = rfm.groupby("segment").agg(customers=("CustomerID", "count"),
                                     revenue=("monetary", "sum"))
    seg.sort_values("revenue").plot.barh(y="revenue", color="#e07a3f", legend=False)
    plt.title("Revenue by RFM segment (GBP)")
    plt.xlabel("Revenue")
    plt.tight_layout(); plt.savefig(FIGURES / "revenue_by_segment.png", dpi=160); plt.close()

    rfm["recency_days"].plot.hist(bins=30, color="#5b8e7d")
    plt.title("Days since last purchase")
    plt.xlabel("Recency (days)")
    plt.tight_layout(); plt.savefig(FIGURES / "recency_distribution.png", dpi=160); plt.close()
    # Composite dashboard (the image shown in the README) - generated here
    # so a fresh run reproduces every figure in reports/figures/.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    monthly.plot(ax=axes[0, 0], color="#2456a6", marker="o")
    axes[0, 0].set_title("Monthly revenue (GBP)")
    seg.sort_values("revenue").plot.barh(y="revenue", ax=axes[0, 1],
                                         color="#e07a3f", legend=False)
    axes[0, 1].set_title("Revenue by RFM segment (GBP)")
    rfm["recency_days"].plot.hist(bins=30, ax=axes[1, 0], color="#5b8e7d")
    axes[1, 0].set_title("Days since last purchase")
    seg.sort_values("customers").plot.barh(y="customers", ax=axes[1, 1],
                                           color="#2456a6", legend=False)
    axes[1, 1].set_title("Customers by RFM segment")
    fig.tight_layout()
    fig.savefig(FIGURES / "dashboard.png", dpi=140)
    plt.close(fig)

    seg.reset_index().to_csv(PROCESSED / "segment_summary.csv", index=False)
    monthly.rename("revenue_gbp").reset_index().to_csv(
        PROCESSED / "monthly_sales.csv", index=False)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_transactions()
    snapshot = df.InvoiceDate.max() + pd.Timedelta(days=1)
    rfm = rfm_table(df, snapshot)
    rfm.to_csv(PROCESSED / "customers_rfm.csv", index=False)
    charts(df, rfm)
    metrics = churn_model(df)
    metrics.update({
        "transactions_clean": int(len(df)),
        "customers": int(df.CustomerID.nunique()),
        "total_revenue_gbp": round(float(df.Revenue.sum()), 2),
        "period": [str(df.InvoiceDate.min().date()), str(df.InvoiceDate.max().date())],
        "segments": rfm.segment.value_counts().to_dict(),
    })
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
