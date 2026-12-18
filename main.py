import numpy as np                                   
import pandas as pd                                  
import matplotlib.pyplot as plt                      
from itertools import combinations                   
from scipy.stats import wilcoxon                     
from sklearn.datasets import load_breast_cancer      
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline           
from sklearn.preprocessing import StandardScaler     
from sklearn.svm import SVC                          
from mealpy import FloatVar, Problem, get_all_optimizers  


# Apply the algorithms to the problem
X, y = load_breast_cancer(return_X_y=True)           # X: 569x30 features, y: 0/1 labels
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42) 
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  

class SVMTuning(Problem):                            # Mealpy problem: defines what is optimized
    def __init__(self, bounds, minmax, **kwargs):
        super().__init__(bounds, minmax, **kwargs)  

    def obj_func(self, x):                           
        p = self.decode_solution(x)                  
        C = 10 ** p["log10_C"]                       
        gamma = 10 ** p["log10_gamma"]               
        model = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf"))  
        acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()  
        return 1.0 - acc   

bounds = [
    FloatVar(lb=-2.0, ub=3.0, name="log10_C"),       
    FloatVar(lb=-5.0, ub=1.0, name="log10_gamma"),  
]
problem = SVMTuning(bounds=bounds, minmax="min", log_to=None) 

EPOCHS, POP_SIZE = 30, 20                            
registry = get_all_optimizers()                      
ALGO_NAMES = {"AOO": "OriginalAOO", "APO": "OriginalAPO", "BBOA": "OriginalBBOA",
              "EAO": "OriginalEAO", "SBOA": "OriginalSBOA"}   
missing = [c for c in ALGO_NAMES.values() if c not in registry]
assert not missing, f"Not found in your mealpy version: {missing}. Run: pip install -U mealpy"  
ALGOS = {acr: registry[cls] for acr, cls in ALGO_NAMES.items()} 



# Run with different random seeds
SEEDS = list(range(1, 11))                           
results = {n: [] for n in ALGOS}                    
curves = {n: [] for n in ALGOS}                     
best_params = {n: [] for n in ALGOS}                 
test_acc = {n: [] for n in ALGOS}                   

for name, Algo in ALGOS.items():                    
    for seed in SEEDS:                              
        optimizer = Algo(epoch=EPOCHS, pop_size=POP_SIZE)   
        g_best = optimizer.solve(problem, seed=seed)     
        results[name].append(g_best.target.fitness)        
        curves[name].append(optimizer.history.list_global_best_fit) 
        p = problem.decode_solution(g_best.solution)      
        C, gamma = 10 ** p["log10_C"], 10 ** p["log10_gamma"]
        best_params[name].append((C, gamma))               
        final = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma)).fit(X_train, y_train)  
        test_acc[name].append(final.score(X_test, y_test)) 
        print(f"{name} seed={seed} CV error={results[name][-1]:.5f} test acc={test_acc[name][-1]:.4f}")


# Compare by best, average, worst and standard deviation
rows = []
for name, vals in results.items():
    v = np.array(vals)                               
    rows.append({
        "Algorithm": name,
        "Best": v.min(),                            
        "Average": v.mean(),                         
        "Worst": v.max(),                           
        "Std": v.std(ddof=1),                       
        "Mean Test Acc": np.mean(test_acc[name]),    
    })
summary = pd.DataFrame(rows).sort_values("Average").reset_index(drop=True)  
summary["Rank"] = summary.index + 1
print(summary.round(5).to_string(index=False))


# Plot convergence curves
plt.figure(figsize=(9, 5))
for name, hist in curves.items():
    mean_curve = np.mean(hist, axis=0)              
    plt.plot(range(1, EPOCHS + 1), mean_curve, linewidth=2, label=name)
plt.xlabel("Iteration")
plt.ylabel("Mean best fitness (CV error, lower is better)")
plt.title("Convergence curves: SVM tuning on Breast Cancer Wisconsin")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("convergence.png", dpi=300)              
plt.show()


# Wilcoxon signed-rank test
names = list(ALGOS)
pairs = list(combinations(names, 2))                
rows = []
for a, b in pairs:
    x, z = np.array(results[a]), np.array(results[b]) 
    p = 1.0 if np.allclose(x, z) else wilcoxon(x, z).pvalue
    rows.append({"Pair": f"{a} vs {b}", "p-value": p,
                 "Mean A": x.mean(), "Mean B": z.mean()})
wil = pd.DataFrame(rows)

ALPHA = 0.05
wil["Significant (p<0.05)"] = np.where(wil["p-value"] < ALPHA, "Yes", "No")
wil["Significant (Bonferroni)"] = np.where(wil["p-value"] < ALPHA / len(pairs), "Yes", "No")  
wil["Better"] = np.where(wil["p-value"] < ALPHA,
                         np.where(wil["Mean A"] < wil["Mean B"], wil["Pair"].str.split(" vs ").str[0],
                                  wil["Pair"].str.split(" vs ").str[1]), "-")  
print(wil.round(5).to_string(index=False))


# Summarize results in tables
summary.to_csv("summary_table.csv", index=False)    
wil.to_csv("wilcoxon_table.csv", index=False)        
runs = pd.DataFrame(results, index=[f"seed {s}" for s in SEEDS])
runs.to_csv("all_runs.csv")                          

params_table = pd.DataFrame(                         
    {n: {"C (median)": np.median([c for c, _ in v]),
         "gamma (median)": np.median([g for _, g in v])} for n, v in best_params.items()}).T
params_table.to_csv("best_hyperparameters.csv")

print("\n=== Summary ===");        print(summary.round(5).to_string(index=False))
print("\n=== Wilcoxon ===");       print(wil.round(5).to_string(index=False))
print("\n=== Best hyperparameters ==="); print(params_table.round(5))