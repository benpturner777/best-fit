#data input: 
#%%
import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 

# Data
df = pd.read_excel('/Users/bennyt/Documents/ALL PYTHON/hours_studied_to_score.xlsx')
print(df.columns)
x = df['Hours studied'].to_numpy()
y = df['Score'].to_numpy() *100 #df to array

# Design matrix: [1, x]
A = np.vstack([np.ones(len(x)), x]).T

# Least squares solution
solution, residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)
a0, a1 = np.round(solution, 2)

# Check rank and print equation
if rank == 2:
    rank_note = f'data valid: rank = 2'
else:
    rank_note = 'Invalid solution: rank ≠ 2'

# Residual sum of squares
RSS = residuals[0] if residuals.size > 0 else 0
print(f'RSS = {RSS:.2f}')

# Compute R² 
TSS = np.sum((y - np.mean(y)) ** 2)
R_squared = 1 - (RSS / TSS)
print(f'R² = {R_squared:.2f}')

# Plot data and best-fit line
plt.scatter(x, y, color='blue', label='Data points')
plt.plot(x, a0 + a1 * x, color='red', 
         label = (f'Fit: y = {a0}+{a1}x' 
                  f'\n R² = {R_squared:.2f}' 
                  f'\n {rank_note}'))
plt.xlabel('Hours studied')
plt.ylabel('Score')
plt.legend()
plt.label()
plt.title('Least Squares Fit')
plt.show()

# %%
