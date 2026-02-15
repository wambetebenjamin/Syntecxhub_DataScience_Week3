import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("netflix_titles.csv")

df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
df['year_added'] = df['date_added'].dt.year

# Growth rate
growth = df['year_added'].value_counts().sort_index()
growth.plot(marker='o')
plt.title("Platform Expansion Rate")
plt.savefig("growth_rate.png")

# Country dominance
top_country = df['country'].str.split(',').explode().value_counts().head(10)
top_country.plot(kind='bar')
plt.title("Top Producing Countries")
plt.savefig("top_countries.png")

# Duration analysis
movies = df[df['type']=='Movie']
movies['duration'] = movies['duration'].str.replace(' min','').astype(float)

sns.histplot(movies['duration'], bins=30)
plt.title("Movie Duration Distribution")
plt.savefig("duration_distribution.png")

plt.show()
