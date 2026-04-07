import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import zipfile
import io

def get_fama_french_daily():
    """Downloads Fama-French data directly from the source, bypassing pandas_datareader."""
    print("Downloading Fama-French data directly from Kenneth French's website...")
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    
    # Pretend to be a web browser to prevent the website from blocking our download
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    response = urllib.request.urlopen(req)
    
    # Unzip the downloaded file in memory
    with zipfile.ZipFile(io.BytesIO(response.read())) as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f:
            # Fama-French CSVs have a 4-line text header we need to skip
            df = pd.read_csv(f, skiprows=4, skipfooter=1, engine='python')
            
    # Rename the first unnamed column to 'date_formatted'
    df = df.rename(columns={df.columns[0]: 'date_formatted'})
    df = df.dropna()
    
    # Convert dates from 'YYYYMMDD' (e.g. 20260205) to a proper Date format
    df['date_formatted'] = pd.to_datetime(df['date_formatted'].astype(int).astype(str), format='%Y%m%d')
    df['date_only'] = df['date_formatted'].dt.date
    
    # Convert FF percentages (e.g., 1.5%) to decimals (0.015) to match your return data
    for col in ['Mkt-RF', 'SMB', 'HML', 'RF']:
        df[col] = pd.to_numeric(df[col], errors='coerce') / 100.0
        
    # Rename market column to match our regression formula
    df = df.rename(columns={'Mkt-RF': 'mkt_excess'})
    return df

def analyze_portfolios():
    # 1. Load your class data
    print("Loading class data...")
    df = pd.read_csv('daily_portfolio_returns.csv')
    
    df['date_formatted'] = pd.to_datetime(df['date_formatted'])
    df['date_only'] = df['date_formatted'].dt.date
    df = df.dropna(subset=['ret'])
    
    # 2. Get Fama-French Data Directly
    try:
        ff_daily = get_fama_french_daily()
    except Exception as e:
        print(f"Failed to download Fama-French Data: {e}")
        return

    # 3. Merge Data (Aligns student daily returns with the market return that day)
    merged_data = pd.merge(df, ff_daily, on='date_only', how='inner')
    merged_data['ret_excess'] = merged_data['ret'] - merged_data['RF']
    
    print(f"Successfully matched {len(merged_data)} days of trading data!")

    # 4. Define Regression Logic
    def run_regression(group_df):
        if len(group_df) < 5: 
            return pd.Series({"Alpha": np.nan, "Market Beta": np.nan, "Size (SMB)": np.nan, "Value (HML)": np.nan})
        try:
            model = smf.ols("ret_excess ~ mkt_excess + SMB + HML", data=group_df).fit()
            return pd.Series({
                "Alpha": model.params.get("Intercept", 0),
                "Market Beta": model.params.get("mkt_excess", 0),
                "Size (SMB)": model.params.get("SMB", 0),
                "Value (HML)": model.params.get("HML", 0)
            })
        except:
            return pd.Series({"Alpha": np.nan, "Market Beta": np.nan, "Size (SMB)": np.nan, "Value (HML)": np.nan})

    # 5. Apply Regression
    print("Running regressions for each student...")
    results = merged_data.groupby('display_name').apply(run_regression).reset_index()
    results.to_csv('final_class_results.csv', index=False)
    print("Data saved to final_class_results.csv")

    # 6. Generate Charts
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.barplot(data=results.sort_values('Market Beta'), x='display_name', y='Market Beta', ax=axes[0], color='skyblue')
    axes[0].set_title('Market Beta (Market Exposure)')
    axes[0].tick_params(axis='x', rotation=45)

    sns.barplot(data=results.sort_values('Size (SMB)'), x='display_name', y='Size (SMB)', ax=axes[1], color='lightgreen')
    axes[1].set_title('Size (Small vs Large Cap)')
    axes[1].tick_params(axis='x', rotation=45)

    sns.barplot(data=results.sort_values('Value (HML)'), x='display_name', y='Value (HML)', ax=axes[2], color='salmon')
    axes[2].set_title('Value (Value vs Growth)')
    axes[2].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('class_portfolio_chart.png')
    print("Charts saved to class_portfolio_chart.png")

if __name__ == "__main__":
    analyze_portfolios()