import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("covid_data.csv")

print("Columns detected:\n", df.columns)

# Handle both old and new dataset versions
if 'location' in df.columns:
    country_col = 'location'
elif 'country' in df.columns:
    country_col = 'country'
else:
    raise Exception("Country column not found")

# Required columns check
required_cols = [country_col, 'date', 'new_cases']
for col in required_cols:
    if col not in df.columns:
        raise Exception(f"Missing required column: {col}")

# Select countries
countries = ['Kenya', 'India', 'United States']
df = df[df[country_col].isin(countries)]

# Convert date
df['date'] = pd.to_datetime(df['date'])

# Weekly cases rolling sum
df['weekly_cases'] = df.groupby(country_col)['new_cases'] \
                       .transform(lambda x: x.rolling(7).sum())

# Growth rate (wave detection)
df['growth_rate'] = df.groupby(country_col)['weekly_cases'] \
                      .pct_change()

# Plot
plt.figure(figsize=(12,6))
for c in countries:
    subset = df[df[country_col] == c]
    plt.plot(subset['date'], subset['weekly_cases'], label=c)

plt.legend()
plt.title("Weekly COVID Cases Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("weekly_cases.png")
plt.show()

# Peak detection
print("\nPeak Growth Rates:")
print(df.groupby(country_col)['growth_rate'].max())


