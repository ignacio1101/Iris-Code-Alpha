# ==========================================
# 1. IMPORTAR LIBRERÍAS
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 2. CARGAR Y LIMPIAR DATOS
# ==========================================
# Ruta exacta con la carpeta de OneDrive integrada
ruta_dataset = r'C:\Users\valen\OneDrive\Desktop\Iris.csv'

# Cargar el dataset
df = pd.read_csv(ruta_dataset)

print("--- Primeras filas del dataset ---")
print(df.head())

# Eliminar la columna 'Id' si existe, ya que no aporta información al modelo
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

print("\n--- Verificación de valores nulos ---")
print(df.isnull().sum())

# ==========================================
# 3. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ==========================================
# Gráfico de pares (Pairplot) para ver la distribución de las especies
sns.pairplot(df, hue='Species', palette='Set2')
plt.suptitle("Análisis de Características por Especie", y=1.02)
plt.show()

# Gráfico de calor (Heatmap) de correlación
plt.figure(figsize=(8, 5))
sns.heatmap(df.drop(columns=['Species']).corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Matriz de Correlación")
plt.show()

# ==========================================
# 4. CONSTRUCCIÓN Y ENTRENAMIENTO DEL MODELO
# ==========================================
# Separamos las características (X) de la variable objetivo (y)
X = df.drop(columns=['Species']) 
y = df['Species']

# Dividimos los datos: 80% para entrenamiento y 20% para prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Inicializamos el modelo de Regresión Logística
model = LogisticRegression(max_iter=200)

# Entrenamos el modelo
model.fit(X_train, y_train)
print("\n¡Modelo entrenado con éxito usando el archivo de OneDrive!")

# ==========================================
# 5. EVALUACIÓN DESDE EL SET DE PRUEBA
# ==========================================
# Realizamos las predicciones con los datos de prueba
y_pred = model.predict(X_test)

# Calcular la precisión general
accuracy = accuracy_score(y_test, y_pred)
print(f"\nPrecisión del modelo (Accuracy): {accuracy * 100:.2f}%")

# Reporte detallado de precisión por cada especie
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))

# Matriz de Confusión para el video explicativo
plt.figure(figsize=(6, 4))
clases = df['Species'].unique()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, xticklabels=clases, yticklabels=clases, cmap='Blues')
plt.xlabel('Predicción del Modelo')
plt.ylabel('Clase Real')
plt.title('Matriz de Confusión')
plt.show()
