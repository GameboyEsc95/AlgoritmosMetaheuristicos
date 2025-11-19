import numpy as np

# Definir una tolerancia pequeña (Si la diferencia es menor a esto, consideramos que ya ganó)
TOLERANCIA = 1e-5  # 0.000001

# Wrapper Inteligente
class FunctionWrapper:
    def __init__(self, func, optimum, max_evals):
        self.func = func
        self.optimum = optimum
        self.max_evals = max_evals
        self.count = 0      # Contador que ve el algoritmo (se usa para frenar)
        self.real_count = 0 # Contador real para tus estadísticas
    
    def evaluate(self, x):
        # 1. Calcular valor real
        val = self.func(x)
        self.real_count += 1
        self.count += 1
        
        # 2. Verificar si ya llegamos a la meta (Criterio de Éxito)
        # Si la diferencia entre lo encontrado y el óptimo es diminuta...
        if abs(val - self.optimum) < TOLERANCIA:
            # ¡TRUCO! Forzamos el contador al máximo para que el algoritmo 
            # crea que se acabó el tiempo y se detenga en el siguiente 'if'.
            self.count = self.max_evals + 100 
            
        return val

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

# Diccionario actualizado con el VALOR ÓPTIMO conocido
# Peaks tiene un min global aprox de -6.5511. Los demás son 0.
functions_dict = {
    "Peaks":      {"func": peaks,          "bounds": [-3, 3],       "optimum": -6.551133},
    "Sphere":     {"func": sphere,         "bounds": [-5, 5],       "optimum": 0.0},
    "Rastrigin":  {"func": rastrigin,      "bounds": [-5.12, 5.12], "optimum": 0.0},
    "F6Schaffer": {"func": schaffer_f6,    "bounds": [-10, 10],     "optimum": 0.0}, # Aprox 0 si x=0,0
    "Trasladada": {"func": shifted_sphere, "bounds": [-5, 5],       "optimum": 0.0}
}