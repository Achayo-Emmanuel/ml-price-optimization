# %%
# importing dataset
import pandas as pd
df = pd.read_excel(r"C:\ml_price_optimization\Data\Raw_data\Online_Retail.xlsx")

df.head()

# Quality checks and data schema inspection
df.info()
df.describe()
df.isnull().sum()
df[df["InvoiceNo"].astype(str).str.startswith("C")].head()
df[df["Quantity"] < 0].head()
df["UnitPrice"].describe()

# Cleaning data
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]
df = df.dropna(subset=["CustomerID"])
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

# Checks
df.info()
df.head()




# %%
# Exploratory data analysis
import seaborn as sns
import matplotlib.pyplot as plt

import os
os.makedirs("C:/ml_price_optimization/outputs/figures", exist_ok=True)

#1. Price distribution
price_subset = df[df["UnitPrice"] <= 10]
sns.histplot(price_subset["UnitPrice"], bins=50)
plt.title("Price Distribution (<=10)")
plt.savefig("C:/ml_price_optimization/outputs/figures/price_distribution.png")
plt.show()

#2. Quantity distribution
quantity_subset = df[df["Quantity"] <= 10]
sns.histplot(quantity_subset["Quantity"], bins=50)
plt.title("Quantity Distribution (<=10)")
plt.savefig("C:/ml_price_optimization/outputs/figures/quantity_distribution.png")
plt.show()

#3 Revenue distribution
rev_subset = df[df["Revenue"] <= 10]
sns.histplot(rev_subset["Revenue"], bins=50)
plt.title("Revenue Distribution (<=10)")
plt.savefig("C:/ml_price_optimization/outputs/figures/revenue_distribution.png")
plt.show()

#4 Price vs Quantity
subset = df[(df["UnitPrice"] <= 10) & (df["Quantity"] <= 50)]
sns.scatterplot(x="UnitPrice", y="Quantity", data=subset)
plt.title("Price vs Quantity (Filtered)")
plt.savefig("C:/ml_price_optimization/outputs/figures/price_vs_quantity.png")
plt.show()

#5 Top selling products
top_products = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)
top_products.plot(kind="bar")
plt.title("Top Selling Products")
plt.ylabel("Total Quantity Sold")
plt.savefig("C:/ml_price_optimization/outputs/figures/top_products.png")
plt.show()

#6 Revenue by country
country_rev = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(10)
country_rev.plot(kind="bar")
plt.title("Revenue by Country")
plt.ylabel("Total Revenue")
plt.savefig("C:/ml_price_optimization/outputs/figures/country_revenue.png")
plt.show()

#7 Monthly sales trend
df["month"] = df["InvoiceDate"].dt.to_period("M")
monthly_sales = df.groupby("month")["Revenue"].sum()
monthly_sales.plot()
plt.title("Monthly Revenue Trend")
plt.ylabel("Revenue")
plt.savefig("C:/ml_price_optimization/outputs/figures/monthly_sales.png")
plt.show()



# %%
# determining if SKU has price variation to know whether to include it in the price optimization model
df.groupby("StockCode")["UnitPrice"].nunique().describe()
(df.groupby("StockCode")["UnitPrice"].nunique() >= 3).sum()

# %%
# Filter dataset to only include SKUs with price variation
price_variation = df.groupby("StockCode")["UnitPrice"].nunique()

valid_skus = price_variation[price_variation >= 3].index

df_model = df[df["StockCode"].isin(valid_skus)]
df_model.head()


# %%
# Feature engineering
# Creating week variable for time series forecasting
df_model = df_model.copy()
df_model["week"] = df_model["InvoiceDate"].dt.to_period("W")

# Aggregate to SKu week
sku_week = df_model.groupby(["StockCode", "week"]).agg(
    avg_price=("UnitPrice", "mean"),
    total_quantity=("Quantity", "sum"),
    total_revenue=("Revenue", "sum")
).reset_index()

sku_week.head()

# %%
# Feature EncodingWarning Seasonality

sku_week["week_start"] = sku_week["week"].dt.start_time

sku_week["year"] = sku_week["week_start"].dt.year
sku_week["month"] = sku_week["week_start"].dt.month
sku_week["week_of_year"] = sku_week["week_start"].dt.isocalendar().week.astype(int)
sku_week["quarter"] = sku_week["week_start"].dt.quarter

sku_week = sku_week.sort_values(["StockCode","week"])

sku_week["last_week_sales"] = sku_week.groupby("StockCode")["total_quantity"].shift(1)
sku_week["two_week_sales"] = sku_week.groupby("StockCode")["total_quantity"].shift(2)
sku_week["four_week_sales"] = sku_week.groupby("StockCode")["total_quantity"].shift(4)

# 4 week rolling average sales
sku_week["rolling_4_week_avg_sales"] = (
    sku_week.groupby("StockCode")["total_quantity"]
    .transform(lambda x: x.rolling(4).mean())
)

# drop NA AFTER creating features
sku_week = sku_week.dropna()



sku_week.head()

# %%
sku_week = sku_week.dropna()
sku_week.isnull().sum()
sku_week.head()

# %%
# -----------------------------
# Creating segmentations
# -----------------------------

# 1️Country mode for each SKU-week
sku_week = sku_week.drop(columns=["Country"], errors="ignore")

country_week = df_model.groupby(["StockCode","week"])["Country"].agg(
    lambda x: x.mode().iloc[0] if not x.mode().empty else None
).reset_index()

sku_week = sku_week.merge(country_week, on=["StockCode","week"], how="left")


# 2 Wholesale vs retail indicator
df_model["buyer_type"] = df_model["Quantity"].apply(
    lambda x: "wholesale" if x >= 20 else "retail"
)

sku_week = sku_week.drop(columns=["buyer_type"], errors="ignore")

buyer_type_week = df_model.groupby(["StockCode","week"])["buyer_type"].agg(
    lambda x: x.mode().iloc[0] if not x.mode().empty else None
).reset_index()

sku_week = sku_week.merge(buyer_type_week, on=["StockCode","week"], how="left")


#  Basket size per invoice
basket_size = df_model.groupby("InvoiceNo")["Quantity"].sum().reset_index(name="basket_size")

# Remove old basket_size if script reruns
df_model = df_model.drop(columns=["basket_size"], errors="ignore")

df_model = df_model.merge(basket_size, on="InvoiceNo", how="left")


#  Basket category
df_model["basket_category"] = pd.cut(
    df_model["basket_size"],
    bins=[0,5,20,1000],
    labels=["small","medium","large"]
)


#  Aggregate basket category to SKU-week
sku_week = sku_week.drop(columns=["basket_category"], errors="ignore")

basket_week = df_model.groupby(["StockCode","week"])["basket_category"].agg(
    lambda x: x.mode().iloc[0] if not x.mode().empty else None
).reset_index()

sku_week = sku_week.merge(basket_week, on=["StockCode","week"], how="left")
sku_week.head()

# %%
print(sku_week.columns.tolist())

# %%
# defining target (y) and features (X). one hot encoding for categorical features.
X = sku_week[
    [
        "avg_price",
        "month",
        "week_of_year",
        "quarter",
        "last_week_sales",
        "two_week_sales",
        "four_week_sales",
        "rolling_4_week_avg_sales",
        "Country",
        "buyer_type",
        "basket_category"
    ]
]

X = pd.get_dummies(X, drop_first=True) # onehot encoding for categorical features
y = sku_week["total_quantity"]
X.head()
y.head()

# %%
# Split data into train and test based on time to avoid data leakage. We will use the last 3 months as test set and rest as training set.
from sklearn.model_selection import train_test_split

cutoff_date = sku_week["week_start"].max() - pd.DateOffset(months=3)

train_idx = sku_week["week_start"] <= cutoff_date
test_idx = sku_week["week_start"] > cutoff_date

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]

y_train = y.loc[train_idx]
y_test = y.loc[test_idx]

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

# %%
# Training the demand model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Generating predictions and evaluating model performance
y_pred = model.predict(X_test)

# %%
import pandas as pd

importance = pd.Series(model.feature_importances_, index=X_train.columns)
importance.sort_values(ascending=False).head(10)

# %%
# Model Validation and evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)

# %%
# Sanity check on predictions(MAe and RMSE should be reasonable compared to average sales volume.)
sku_week["total_quantity"].describe()

# %%
# selecting eligible skus for price optimization (skus with at least 3 price points and reasonable sales volume)
sku_stats = sku_week.groupby("StockCode").agg(
    weeks=("week", "count"),
    avg_sales=("total_quantity", "mean"),
    total_revenue=("total_revenue", "sum")
).reset_index()

eligible_skus = sku_stats[
    (sku_stats["weeks"] >= 20) &     # enough history
    (sku_stats["avg_sales"] >= 5)    # avoid extremely low volume
]["StockCode"]

sku_opt_data = sku_week[sku_week["StockCode"].isin(eligible_skus)]

print("Eligible SKUs:", sku_opt_data["StockCode"].nunique())

# %%
# Price Simulation
current_price = sku_opt_data.groupby("StockCode")["avg_price"].last().reset_index()
current_price.columns = ["StockCode", "current_price"]

# Creating price scenarios (±5%)
price_grid = []

for _, row in current_price.iterrows():
    sku = row["StockCode"]
    price = row["current_price"]

    prices = np.linspace(price * 0.95, price * 1.05, 10)

    for p in prices:
        price_grid.append([sku, price, p])

price_grid = pd.DataFrame(price_grid, columns=["StockCode", "current_price", "simulated_price"])

price_grid.head()

# %%
# Take the latest feature snapshot for each SKU
sku_features = sku_opt_data.sort_values("week_start").groupby("StockCode").tail(1)

# Merge features with price grid
simulation_df = price_grid.merge(
    sku_features,
    on="StockCode",
    how="left"
)

# Replace price with simulated price
simulation_df["avg_price"] = simulation_df["simulated_price"]

# Recreate the feature matrix exactly like training
X_sim = simulation_df[
    [
        "avg_price",
        "month",
        "week_of_year",
        "quarter",
        "last_week_sales",
        "two_week_sales",
        "four_week_sales",
        "rolling_4_week_avg_sales",
        "Country",
        "buyer_type",
        "basket_category"
    ]
]

# Apply the same encoding
X_sim = pd.get_dummies(X_sim, drop_first=True)

# Align with training columns
X_sim = X_sim.reindex(columns=X_train.columns, fill_value=0)

# Predict demand
simulation_df["predicted_demand"] = model.predict(X_sim)

# predicted revenue
simulation_df["predicted_revenue"] = (
    simulation_df["predicted_demand"] * simulation_df["simulated_price"]
)


# %%
# Compute predicted revenue

simulation_df["predicted_revenue"] = (
    simulation_df["simulated_price"] * simulation_df["predicted_demand"]
)
simulation_df = simulation_df.dropna(subset=["predicted_revenue"])

simulation_df[[
    "StockCode",
    "simulated_price",
    "predicted_demand",
    "predicted_revenue"
]].head()

# %%
# revenue-maximizing price for each SKU
optimal_prices = (
    simulation_df
    .sort_values(["StockCode", "predicted_revenue"], ascending=[True, False])
    .groupby("StockCode")
    .head(1)
    .reset_index(drop=True)
)

optimal_prices[[
    "StockCode",
    "current_price",
    "simulated_price",
    "predicted_demand",
    "predicted_revenue"
]].head()

# %%
# Baseline revenue sku
baseline = sku_opt_data.sort_values("week_start").groupby("StockCode").tail(1)

baseline_revenue = baseline[["StockCode", "total_revenue", "avg_price"]].rename(
    columns={
        "total_revenue": "current_revenue",
        "avg_price": "current_price"
    }
)

# %%
# Rename simulated price
optimal_prices = optimal_prices.rename(columns={"simulated_price": "recommended_price"})

# Merge baseline revenue
price_recommendations = optimal_prices.merge(
    baseline_revenue,
    on="StockCode",
    how="left"
)

# Revenue lift
price_recommendations["revenue_lift_pct"] = (
    (price_recommendations["predicted_revenue"] - price_recommendations["current_revenue"])
    / price_recommendations["current_revenue"]
) * 100


# Clean price columns AFTER merge
price_recommendations = price_recommendations.rename(
    columns={"current_price_x": "recommended_base_price",
             "current_price_y": "current_price"}
)

price_recommendations = price_recommendations.drop(columns=["recommended_base_price"])


# Results
results = price_recommendations[
    [
        "StockCode",
        "current_price",
        "recommended_price",
        "current_revenue",
        "predicted_revenue",
        "revenue_lift_pct"
    ]
]

results.head()


# %%
# Visualization
# •	price vs demand
# •	price vs revenue
# •	actual vs predicted demand
# •	elasticity distribution
# •	feature importance

import seaborn as sns
import matplotlib.pyplot as plt


# price vs demand
sku_example = simulation_df["StockCode"].iloc[0]

plot_df = simulation_df[simulation_df["StockCode"] == sku_example]

plt.figure(figsize=(8,5))
sns.lineplot(x="simulated_price", y="predicted_demand", data=plot_df)

plt.title(f"Price vs Predicted Demand — SKU {sku_example}")
plt.xlabel("Price")
plt.ylabel("Predicted Demand")

plt.show()

# Price Vs revenue
plt.figure(figsize=(8,5))

sns.lineplot(
    x="simulated_price",
    y="predicted_revenue",
    data=plot_df
)

plt.title(f"Price vs Revenue — SKU {sku_example}")
plt.xlabel("Price")
plt.ylabel("Predicted Revenue")

plt.show()

# actual vs predicted demand - computing elasticity
simulation_df["price_change"] = (
    simulation_df["simulated_price"] - simulation_df["current_price"]
) / simulation_df["current_price"]

simulation_df["demand_change"] = (
    simulation_df["predicted_demand"] - simulation_df["predicted_demand"].mean()
) / simulation_df["predicted_demand"].mean()

simulation_df["elasticity"] = simulation_df["demand_change"] / simulation_df["price_change"]



plt.figure(figsize=(8,5))

sns.histplot(
    simulation_df["elasticity"].replace([float("inf"), -float("inf")], None).dropna(),
    bins=50
)

plt.title("Elasticity Distribution")
plt.xlabel("Elasticity")
plt.ylabel("Count")

plt.show()


# elasticity distribution

simulation_df["price_change"] = (
    simulation_df["simulated_price"] - simulation_df["current_price"]
) / simulation_df["current_price"]

simulation_df["demand_change"] = (
    simulation_df["predicted_demand"] - simulation_df["predicted_demand"].mean()
) / simulation_df["predicted_demand"].mean()

simulation_df["elasticity"] = simulation_df["demand_change"] / simulation_df["price_change"]

# %%
# Feature Importance
# Extract Feature Importance
import pandas as pd

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

feature_importance.head(10)


# Visualize Feature importamnce
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10,6))

sns.barplot(
    x="importance",
    y="feature",
    data=feature_importance.head(10)
)

plt.title("Top 10 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.show()

# %%
# SHAP values for interpretability. SHAP ANALYSIS
import shap

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test)

# %%
# Output recommendation table
# Price recommendation
results.to_csv(
    "C:/ml_price_optimization/outputs/price_recommendations.csv",
    index=False
)

# Top opportunity, bihggest revenue lift
results.sort_values(
    "revenue_lift_pct",
    ascending=False
).head(10)

# SKU where prices should decrease
results[results["revenue_lift_pct"] < 0].head()

# Revenue lift distribution
plt.figure(figsize=(8,5))

sns.histplot(results["revenue_lift_pct"], bins=40)

plt.title("Revenue Lift Distribution")
plt.xlabel("Revenue Lift %")
plt.ylabel("Number of SKUs")

plt.show()

# feature importance final explaanation
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

feature_importance.head(10)


# plot
plt.figure(figsize=(10,6))

sns.barplot(
    data=feature_importance.head(10),
    x="importance",
    y="feature"
)

plt.title("Top Feature Importance")
plt.show()

# Final table for stakeholders
results.sort_values("revenue_lift_pct", ascending=False)
#results = results.round(2)

# %%
results = results.round(2)

# %%
# Top revenue opportunities
results.sort_values(
    "revenue_lift_pct",
    ascending=False
).head(20)

# %%
# SKUs that are overpriced
results[results["revenue_lift_pct"] < 0].sort_values(
    "revenue_lift_pct"
).head(20)

# %%
# How many SKUs should chamge price
results[results["revenue_lift_pct"] < 0].sort_values(
    "revenue_lift_pct"
).head(20)

# %%
# Overall revenue lift opportunity
total_current_revenue = results["current_revenue"].sum()
total_predicted_revenue = results["predicted_revenue"].sum()

lift = (total_predicted_revenue - total_current_revenue) / total_current_revenue * 100

print("Total Current Revenue:", total_current_revenue)
print("Total Optimized Revenue:", total_predicted_revenue)
print("Total Revenue Lift %:", lift)

# %% [markdown]
# ng answers: Causal analysis can help us understand the true impact of price changes on demand by controlling for confounding factors like seasonality, promotions, and other external influences. By using techniques such as difference-in-differences, instrumental variables, or propensity score matching, we can isolate the effect of price on demand and estimate the price elasticity more accurately.
# 
# How much does demand change because of price, not because of seasonality or promotions?
# We use EconML from microsofCausal modelit for this
# 

# %%
# # Build Causal dataset

# from econml.dml import LinearDML
# from sklearn.ensemble import RandomForestRegressor

# Y = sku_week["total_quantity"]
# T = sku_week["avg_price"]

# X = sku_week[
#     [
#         "month",
#         "week_of_year",
#         "quarter",
#         "last_week_sales",
#         "two_week_sales",
#         "four_week_sales",
#         "rolling_4_week_avg_sales"
#     ]
# ]

# %%
# # Fit causal model
# causal_model = LinearDML(
#     model_y=RandomForestRegressor(),
#     model_t=RandomForestRegressor(),
#     random_state=42
# )

# causal_model.fit(Y, T, X=X)

# %%
# # Estimate elasticty effect
# price_effect = causal_model.effect(X)

# sku_week["causal_price_effect"] = price_effect

# %%
# # Visualize Causal elasticity distribution
# import seaborn as sns
# import matplotlib.pyplot as plt

# plt.figure(figsize=(8,5))

# sns.histplot(sku_week["causal_price_effect"], bins=50)

# plt.title("Causal Price Elasticity Distribution")
# plt.show()

# %%
# # Reinforcemnet learning for price optimization

# # Defining price action
# price_actions = [0.95, 0.97, 1.0, 1.03, 1.05]

# # Build reward function
# def revenue_reward(price, features):

#     features["avg_price"] = price

#     demand = model.predict(features)[0]

#     revenue = price * demand

#     return revenue

# # Simple RL Agent(Epsilon-greedy)
# import numpy as np

# epsilon = 0.2
# Q = {a:0 for a in price_actions}

# for _ in range(500):

#     if np.random.rand() < epsilon:
#         action = np.random.choice(price_actions)
#     else:
#         action = max(Q, key=Q.get)

#     price = current_price * action

#     reward = revenue_reward(price, X_sample.copy())

#     Q[action] = Q[action] + 0.1 * (reward - Q[action])

#     # Optimal price
#     best_action = max(Q, key=Q.get)

# optimal_price = current_price * best_action 

# %%
# # Bayesian Optimization for price optimization. Bayesian price optimization
# # prep dataset for bayesian model
# import numpy as np

# bayes_df = sku_week.copy()

# bayes_df = bayes_df[
#     ["avg_price","total_quantity"]
# ].dropna()

# bayes_df["log_price"] = np.log(bayes_df["avg_price"])
# bayes_df["log_demand"] = np.log(bayes_df["total_quantity"])

# # Bayesian regression model
# import pymc as pm

# with pm.Model() as elasticity_model:

#     beta0 = pm.Normal("beta0", mu=0, sigma=10)
#     beta1 = pm.Normal("beta1", mu=0, sigma=10)

#     sigma = pm.HalfNormal("sigma", sigma=1)

#     mu = beta0 + beta1 * bayes_df["log_price"]

#     demand_obs = pm.Normal(
#         "demand_obs",
#         mu=mu,
#         sigma=sigma,
#         observed=bayes_df["log_demand"]
#     )

#     trace = pm.sample(
#         1000,
#         tune=1000,
#         target_accept=0.9
#     )


#     # inspect elasticity distribution
#     import arviz as az

# az.summary(trace)



# # Plot elasticity posterior
# az.plot_posterior(trace, var_names=["beta1"])



# # Simulate bayesian price optimization
# elasticity = trace.posterior["beta1"].mean().values

# price_range = np.linspace(
#     bayes_df["avg_price"].min(),
#     bayes_df["avg_price"].max(),
#     50
# )

# demand_est = np.exp(trace.posterior["beta0"].mean()) * price_range**elasticity

# revenue = price_range * demand_est

# # Plot price revenue curve
# import matplotlib.pyplot as plt

# plt.plot(price_range, revenue)

# plt.title("Bayesian Price Optimization Curve")
# plt.xlabel("Price")
# plt.ylabel("Revenue")

# plt.show()


# #final price recommendation based on bayesian optimization
# optimal_price = price_range[np.argmax(revenue)]



