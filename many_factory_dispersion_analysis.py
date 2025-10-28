import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
import seaborn as sns
import matplotlib.pyplot as plt


path = "./data/atherosclerosis.csv"

data = pd.read_csv("./data/atherosclerosis.csv")

print(data.head(100))

model = ols("expr ~ C(age) * C(dose)", data=data).fit()

result_analysis = sm.stats.anova_lm(model, typ=2)

print(result_analysis)

sns.pointplot(x="age", y="expr", hue="dose", data=data,
              ci=95, dodge=True, capsize=0.1)
plt.title("Box Plot по возрасту и дозировке")
plt.show()
