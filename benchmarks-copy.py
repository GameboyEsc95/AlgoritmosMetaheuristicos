import numpy as np

# Wrapper para contar evaluaciones (Criterio de paro)
class FunctionWrapper:
    def __init__(self, func):
        self.func = func
        self.count = 0
    
    def evaluate(self, x):
        self.count += 1
        return self.func(x)

# --- Definición de Funciones ---
def peaks(x):
    x1, x2 = x[0], x[1]
    return 3*(1-x1)**2*np.exp(-(x1**2) - (x2+1)**2) \
           - 10*(x1/5 - x1**3 - x2**5)*np.exp(-x1**2 - x2**2) \
           - 1/3*np.exp(-(x1+1)**2 - x2**2)

def sphere(x):
    return np.sum(x**2)

def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def schaffer_f6(x):
    x1, x2 = x[0], x[1]
    num = (np.sin(np.sqrt(x1**2 + x2**2)))**2 - 0.5
    den = (1 + 0.001 * (x1**2 + x2**2))**2
    return 0.5 + num / den

def shifted_sphere(x):
    shift = np.full(x.shape, 1.5) 
    return np.sum((x - shift)**2)

# Diccionario accesible desde otros archivos
functions_dict = {
    "Peaks": {"func": peaks, "bounds": [-3, 3]},
    "Sphere": {"func": sphere, "bounds": [-5, 5]},
    "Rastrigin": {"func": rastrigin, "bounds": [-5.12, 5.12]},
    "F6Schaffer": {"func": schaffer_f6, "bounds": [-10, 10]},
    "Trasladada": {"func": shifted_sphere, "bounds": [-5, 5]}
}