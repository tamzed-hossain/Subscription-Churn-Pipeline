import pandas as pd
from scipy import stats
import numpy as np

print("Running A/B Test Simulation...")

# 1. Load the high-risk customers your previous script found
df = pd.read_csv('high_risk_customers.csv')

# 2. Split into two groups randomly
np.random.seed(42)
df['Group'] = np.random.choice(['A_Control', 'B_Test'], size=len(df))

# 3. Simulate retention (Group B gets a discount, so they are more likely to stay)
def simulate_retention(group):
    if group == 'A_Control':
        return np.random.choice([0, 1], p=[0.8, 0.2]) # 20% stay naturally
    else:
        return np.random.choice([0, 1], p=[0.6, 0.4]) # 40% stay because of the discount

df['Retained'] = df['Group'].apply(simulate_retention)

# 4. The Math: Run a T-Test to prove the difference isn't just random luck
group_a = df[df['Group'] == 'A_Control']['Retained']
group_b = df[df['Group'] == 'B_Test']['Retained']

t_stat, p_value = stats.ttest_ind(group_b, group_a)

print(f"\nA/B Test P-Value: {p_value:.5f}")

if p_value < 0.05:
    print("Result: SUCCESS! The 20% discount significantly improved customer retention.")
else:
    print("Result: FAILED. The discount did not have a statistically significant impact.")
    
# 5. Save the final results for the Power BI Dashboard
df.to_csv('ab_test_results.csv', index=False)
print("Saved final results to 'ab_test_results.csv'")