import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuración
CSV_FILE = "resultados_proyecto_final.csv"
OUTPUT_DIR = "graficas_resultados"

# Crear carpeta para guardar las imágenes si no existe
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def generar_graficas():
    # 1. Cargar datos
    try:
        df = pd.read_csv(CSV_FILE)
        print(f"Datos cargados: {len(df)} registros encontrados.")
    except FileNotFoundError:
        print(f"ERROR: No se encontró {CSV_FILE}. Ejecuta main.py primero.")
        return

    # Configurar estilo visual
    sns.set_theme(style="whitegrid")
    
    # Obtener lista de funciones únicas
    funciones = df["Función"].unique()

    # --- GRÁFICA 1: Comparativa de Desempeño por Función ---
    print("Generando gráficas de desempeño por función...")
    
    for func in funciones:
        plt.figure(figsize=(12, 6))
        
        # Filtramos datos solo para esta función
        data_func = df[df["Función"] == func]
        
        # Gráfica de barras
        # Nota: Aquí 'hue' ya se usaba correctamente ("Inicialización"), así que no daba error.
        ax = sns.barplot(
            data=data_func, 
            x="Algoritmo", 
            y="Promedio", 
            hue="Inicialización", 
            palette="viridis"
        )
        
        plt.title(f"Desempeño Promedio - Función: {func} (Menor es mejor)", fontsize=14)
        plt.ylabel("Valor Promedio de Fitness")
        plt.xlabel("Algoritmo")
        plt.legend(title="Inicialización")
        
        # Guardar
        filename = f"{OUTPUT_DIR}/comparativa_{func}.png"
        plt.savefig(filename)
        plt.close()
        print(f" -> Guardado: {filename}")

    # --- GRÁFICA 2: Tiempos de Ejecución ---
    print("Generando comparativa de tiempos...")
    plt.figure(figsize=(10, 6))
    
    # CORRECCIÓN APLICADA: Agregamos hue="Algoritmo" y legend=False
    sns.barplot(
        data=df, 
        x="Algoritmo", 
        y="Tiempo Total", 
        hue="Algoritmo",    # <--- Nuevo requisito de Seaborn
        legend=False,       # <--- Para evitar duplicar la leyenda
        estimator="mean", 
        errorbar=None, 
        palette="rocket"
    )
    
    plt.title("Tiempo Promedio de Ejecución por Algoritmo (30 corridas)", fontsize=14)
    plt.ylabel("Tiempo (segundos)")
    plt.xlabel("Algoritmo")
    
    filename_time = f"{OUTPUT_DIR}/comparativa_tiempos.png"
    plt.savefig(filename_time)
    plt.close()
    print(f" -> Guardado: {filename_time}")

    # --- GRÁFICA 3: Boxplot Global (Resumen de Estabilidad) ---
    
    print("Generando boxplot de estabilidad...")
    plt.figure(figsize=(12, 6))
    
    # CORRECCIÓN APLICADA: Agregamos hue="Algoritmo" y legend=False
    sns.boxplot(
        data=df, 
        x="Algoritmo", 
        y="Desviación Estandar", 
        hue="Algoritmo",    # <--- Nuevo requisito de Seaborn
        legend=False,       # <--- Para evitar duplicar la leyenda
        palette="pastel"
    )
    
    plt.title("Estabilidad de los Algoritmos (Desviación Estándar de las corridas)", fontsize=14)
    plt.ylabel("Desviación Estándar")
    plt.yscale("log") 
    
    filename_std = f"{OUTPUT_DIR}/comparativa_estabilidad.png"
    plt.savefig(filename_std)
    plt.close()
    print(f" -> Guardado: {filename_std}")
    
    print("\n¡Proceso terminado! Revisa la carpeta 'graficas_resultados'.")

if __name__ == "__main__":
    generar_graficas()