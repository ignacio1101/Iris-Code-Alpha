# CodeAlpha Data Science Internship - Task 1: Iris Flower Classification

¡Primer proyecto completado como Data Science Intern en CodeAlpha! 🚀

En este desafío me enfoqué en desarrollar un flujo completo de aprendizaje supervisado utilizando el clásico dataset de la **Flor Iris**. El objetivo principal fue analizar las características morfológicas de las flores y entrenar un modelo capaz de clasificarlas automáticamente en sus tres especies correspondientes.

## 📊 ¿Qué nos dijeron los datos? (Análisis Exploratorio)
Haciendo el análisis exploratorio con `Seaborn` (usando un *Pairplot* y un *Mapa de Calor de Correlación*), lo primero que saltó a la vista es que las dimensiones del pétalo son la clave de todo:
* La especie **Iris-setosa** se corta sola; tiene características únicas, es notablemente más chica y se diferencia al toque de forma lineal.
* Las otras dos especies (**versicolor** y **virginica**) se parecen un poco más en tamaño, pero el mapa de calor nos mostró que tienen una correlación tremenda de **0.96**. Eso nos dio la pauta de que el modelo la iba a tener fácil para encontrar el límite matemático entre una y otra.

## 🤖 El Modelo de IA y Resultados
Separé los datos de forma estratégica utilizando un 80% para la etapa de entrenamiento y el 20% restante para testeo. Implementé un algoritmo de **Regresión Logística** a través de `Scikit-learn`.

Cuando llegó la hora de la verdad y evalué el modelo con las 30 flores del set de prueba (datos totalmente nuevos que la IA jamás había visto), el resultado fue perfecto:
* **Precisión General (Accuracy):** 100% (`1.00`)
* **Métricas por clase (F1-Score):** `1.00` perfecto para las tres especies.

La *Matriz de Confusión* arrojó cero errores: clasificó de forma exacta las 10 setosas, las 9 versicolor y las 11 virginica en su lugar correspondiente, sin pifiarle a ninguna.

**Conclusión:** Con un modelo matemático simple y eficiente, y prestando atención al tamaño del pétalo, se puede automatizar esta clasificación biológica con un éxito rotundo.

## 🛠️ Tecnologías Utilizadas
* Python 3
* Pandas & NumPy (Manipulación de datos)
* Matplotlib & Seaborn (Visualización de datos)
* Scikit-learn (Machine Learning & Métricas)