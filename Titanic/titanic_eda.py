import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("titanic.csv")

# ----- Cleaning -----
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# ----- Feature Engineering -----
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Age groups
df['AgeGroup'] = pd.cut(df['Age'], bins=[0,12,18,35,60,100],
                        labels=['Child','Teen','Young Adult','Adult','Senior'])

# ----- Correlation Heatmap -----
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("correlation_heatmap.png")

# ----- Survival vs Family -----
plt.figure()
sns.barplot(x='FamilySize', y='Survived', data=df)
plt.title("Survival vs Family Size")
plt.savefig("family_survival.png")

# ----- Survival Probability Table -----
survival_table = pd.pivot_table(df, values='Survived',
                                index='Sex',
                                columns='Pclass')
print("\nSurvival Probability Table:\n", survival_table)

plt.show()
