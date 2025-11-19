## Oscar Alejandro Fernando Magaña
## Proyecto Final Algoritmos Metaheuristicos
import pandas as pd
import time
import numpy as np

## Importar Librerias ##
import benchmarks
import initializations
import algoritmos  

## Configuracion ##
DIMENSION = 3
RUNS = 30
MAX_EVALS = 250
CSV_FILENAME = "resultados_proyecto_final.csv"

## nombres funciones importadas ##
algorithms_map = {
    "ACO": algoritmos.run_aco,  
    "ABC": algoritmos.run_abc,
    "PSO": algoritmos.run_pso,
    "GA": algoritmos.run_ga,
    "FA": algoritmos.run_fa,
    "HS": algoritmos.run_hs,
    "DE": algoritmos.run_de,
    "SA": algoritmos.run_sa,
    "ZSO": algoritmos.run_zso
}

results_data = []

print(f" Proyecto Algoritmos Metaheuristicos ")

for algo_name, algo_func in algorithms_map.items():
    for init_name, init_func in initializations.init_methods.items():
        for func_name, func_info in benchmarks.functions_dict.items():
            if func_name == "Peaks" or func_name == "F6Schaffer":  #Solo 2 Dimensiones
                current_dim = 2  
            else:
                current_dim = DIMENSION #El resto del codigo sigue la variable global
            
            runs_results = []
            runs_evals = []
            exitos = 0  # Contador de cuántas veces llegó a 0
            
            TOLERANCIA = 1e-5 # Debe coincidir con benchmarks.py
            
            start_time = time.time()
            
            print(f"Procesando: {algo_name} | {init_name} | {func_name} (Dim: {current_dim})")
            
            for r in range(RUNS):
                func_obj = func_info["func"]
                bounds = func_info["bounds"]
                optimum = func_info["optimum"]
                
                fw = benchmarks.FunctionWrapper(func_obj, optimum, MAX_EVALS)
                run_start = time.time()
                
                best_val = algo_func(fw, bounds, MAX_EVALS, init_func, current_dim)
                
                run_duration = time.time() - run_start
                
                runs_results.append(best_val)
                runs_evals.append(fw.real_count)
                
                # Calculo de la diferencia
                diferencia = abs(best_val - optimum)
                if diferencia < TOLERANCIA:
                    exitos += 1
                    print(f"   --> [Corrida {r+1}] ¡ÉXITO! (Eval {fw.real_count}) Valor: {best_val:.6f}")
                else:
                    # Este ELSE es el que te faltaba para ver qué pasa cuando no gana
                    print(f"       [Corrida {r+1}]  Cerca: (Eval {fw.real_count}) Valor: {best_val:.6f} | Distancia: {diferencia:.6f}")

            total_time = time.time() - start_time
            
            # Estadísticas
            arr = np.array(runs_results)
            sorted_res = np.sort(arr)
            
            results_data.append({
                "Algoritmo": algo_name,
                "Inicialización": init_name,
                "Función": func_name,
                "Dimensión": current_dim,
                "Promedio": np.mean(arr),
                "Desviación Estandar": np.std(arr),
                "Mediana": np.median(arr),
                "Evals Promedio": np.mean(runs_evals),
                "Tasa de Éxito (%)": (exitos / RUNS) * 100, # <--- NUEVO DATO ÚTIL
                "Mejor Valor": np.min(arr),
                "Best1": sorted_res[0],
                "Best2": sorted_res[1],
                "Best3": sorted_res[2],
                "Tiempo Total": total_time
            })

# Exportar
df = pd.DataFrame(results_data)
df.to_csv(CSV_FILENAME, index=False)
print(f"¡Listo! Archivo guardado: {CSV_FILENAME}")