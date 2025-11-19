import numpy as np

def init_uniform(bounds, pop_size, dim):
    return np.random.uniform(bounds[0], bounds[1], (pop_size, dim))

def init_gaussian(bounds, pop_size, dim):
    lo, hi = bounds
    center = (lo + hi) / 2
    scale = (hi - lo) / 6 # Cubre el 99% del espacio en +/- 3 sigmas
    
    # Generar distribución normal
    pop = np.random.normal(loc=center, scale=scale, size=(pop_size, dim))
    
    # Importante: La normal puede salirse de los límites, hay que cortar (clip)
    return np.clip(pop, lo, hi)

# Diccionario de métodos
init_methods = {
    "Uniforme": init_uniform,
    "Gaussiana": init_gaussian  
}