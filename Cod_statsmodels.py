import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import lilliefors
import seaborn as sns

# Configuración de estilo para gráficos
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ==========================
# 1. CREAR DATOS FICTICIOS (MEJORADO)
# ==========================
np.random.seed(42)
meses = pd.date_range(start="2022-01-01", periods=36, freq="M")  # Más datos para mejor análisis

# Variables independientes con relaciones más realistas
publicidad = np.random.randint(50, 300, size=len(meses))   # inversión en publicidad
precio = np.random.uniform(15, 35, size=len(meses))        # precio del producto (continuo)
estacionalidad = np.sin(np.arange(len(meses)) * 2*np.pi/12) * 30  # patrón estacional anual

# Variable dependiente (ventas) con ruido y relaciones no lineales
ventas = (200 + 1.8*publicidad - 8*precio + estacionalidad + 
          np.random.normal(0, 25, len(meses)))

df = pd.DataFrame({
    "mes": meses, 
    "ventas": ventas, 
    "publicidad": publicidad, 
    "precio": precio, 
    "estacionalidad": estacionalidad
})
df.set_index('mes', inplace=True)

# ==========================
# 2. ANÁLISIS DESCRIPTIVO MEJORADO
# ==========================
print("\n=== Estadísticas descriptivas ===")
print(df.describe().round(2))

# Matriz de correlación
print("\n=== Matriz de correlación ===")
corr_matrix = df.corr()
print(corr_matrix.round(3))

# Prueba de normalidad
stat, pval = lilliefors(df["ventas"])
print(f"\nPrueba de normalidad (Lilliefors): p-valor = {pval:.4f}")

# ==========================
# 3. REGRESIÓN LINEAL MÚLTIPLE MEJORADA
# ==========================
X = sm.add_constant(df[["publicidad", "precio", "estacionalidad"]])
modelo_reg = sm.OLS(df["ventas"], X).fit()
print("\n=== Resultados Regresión Lineal ===")
print(modelo_reg.summary())

# ==========================
# 4. ANOVA MEJORADA
# ==========================
# Crear trimestres reales basados en fechas
df["trimestre"] = df.index.quarter
df["año"] = df.index.year

# ANOVA con interacción año-trimestre
modelo_anova = ols("ventas ~ C(año) + C(trimestre) + C(año):C(trimestre)", data=df).fit()
anova = anova_lm(modelo_anova)
print("\n=== ANOVA (Año + Trimestre + Interacción) ===")
print(anova)

# ==========================
# 5. SERIES TEMPORALES (ARIMA) MEJORADA
# ==========================
# Determinar mejor orden usando AIC
best_aic = float('inf')
best_order = None

# Probar diferentes órdenes ARIMA
for p in range(3):
    for d in range(2):
        for q in range(3):
            try:
                modelo = ARIMA(df["ventas"], order=(p,d,q)).fit()
                if modelo.aic < best_aic:
                    best_aic = modelo.aic
                    best_order = (p,d,q)
                    mejor_modelo = modelo
            except:
                continue

print(f"\nMejor orden ARIMA: {best_order} con AIC: {best_aic:.2f}")
print("\n=== ARIMA Óptimo ===")
print(mejor_modelo.summary())

# Predicciones a 12 meses
predicciones = mejor_modelo.get_forecast(steps=12)
pred_ci = predicciones.conf_int()
meses_pred = pd.date_range(start=df.index[-1] + pd.offsets.MonthEnd(1), periods=12, freq="M")

# ==========================
# 6. VISUALIZACIONES MEJORADAS
# ==========================

# Figura 1: Serie temporal con predicciones
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# Serie temporal completa
ax1.plot(df.index, df["ventas"], 'b-', label="Ventas reales", linewidth=2)
ax1.plot(meses_pred, predicciones.predicted_mean, 'r--', 
         label="Predicciones ARIMA", linewidth=2)
ax1.fill_between(meses_pred, pred_ci.iloc[:, 0], pred_ci.iloc[:, 1], 
                color='red', alpha=0.1, label="Intervalo de confianza 95%")
ax1.set_title("Serie Temporal de Ventas y Predicciones ARIMA")
ax1.set_xlabel("Fecha")
ax1.set_ylabel("Ventas")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Relación publicidad-ventas
scatter = ax2.scatter(df["publicidad"], df["ventas"], c=df["precio"], 
                     cmap='viridis', alpha=0.7, s=60)
ax2.plot(df["publicidad"], modelo_reg.fittedvalues, 'r-', 
        label="Ajuste regresión", linewidth=2)
ax2.set_title("Relación Publicidad vs Ventas\n(Color: Precio)")
ax2.set_xlabel("Inversión en publicidad")
ax2.set_ylabel("Ventas")
plt.colorbar(scatter, ax=ax2, label="Precio")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Distribución de residuos
residuos = modelo_reg.resid
ax3.hist(residuos, bins=15, alpha=0.7, edgecolor='black', density=True)
ax3.set_title("Distribución de Residuos del Modelo de Regresión")
ax3.set_xlabel("Residuos")
ax3.set_ylabel("Densidad")
# Superponer distribución normal
x = np.linspace(residuos.min(), residuos.max(), 100)
ax3.plot(x, 1/(residuos.std()*np.sqrt(2*np.pi)) * 
         np.exp(-0.5*((x-residuos.mean())/residuos.std())**2), 
         'r-', lw=2)
ax3.grid(True, alpha=0.3)

# Componentes estacionales
trimestre_means = df.groupby('trimestre')['ventas'].mean()
ax4.bar(trimestre_means.index.astype(str), trimestre_means.values, 
        alpha=0.7, color=['#FF9999', '#66B2FF', '#99FF99', '#FFCC99'])
ax4.set_title("Ventas Promedio por Trimestre")
ax4.set_xlabel("Trimestre")
ax4.set_ylabel("Ventas Promedio")
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Figura 2: Matriz de correlación
plt.figure(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, mask=mask, fmt='.2f')
plt.title("Matriz de Correlación")
plt.tight_layout()
plt.show()

# Figura 3: Análisis de residuos vs variables
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(df["publicidad"], residuos, alpha=0.6)
axes[0].axhline(y=0, color='r', linestyle='--')
axes[0].set_title("Residuos vs Publicidad")
axes[0].set_xlabel("Publicidad")
axes[0].set_ylabel("Residuos")

axes[1].scatter(df["precio"], residuos, alpha=0.6)
axes[1].axhline(y=0, color='r', linestyle='--')
axes[1].set_title("Residuos vs Precio")
axes[1].set_xlabel("Precio")

axes[2].scatter(modelo_reg.fittedvalues, residuos, alpha=0.6)
axes[2].axhline(y=0, color='r', linestyle='--')
axes[2].set_title("Residuos vs Valores Ajustados")
axes[2].set_xlabel("Valores Ajustados")

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==========================
# 7. PREDICCIONES CON INTERVALOS DE CONFIANZA
# ==========================
print("\n=== Predicciones para los próximos 6 meses ===")
pred_6m = predicciones.predicted_mean.head(6)
pred_ci_6m = pred_ci.head(6)

predicciones_df = pd.DataFrame({
    'Mes': meses_pred[:6],
    'Predicción': pred_6m.values,
    'Límite Inferior': pred_ci_6m.iloc[:, 0].values,
    'Límite Superior': pred_ci_6m.iloc[:, 1].values
})
print(predicciones_df.round(2))