# Nombre del Proyecto: Análisis de Churn de Clientes con Múltiples Modelos de Machine Learning
# significa que el proyecto está dedicado a evaluar y comparar varios algoritmos de Machine Learning (Multimodelo) 
# para predecir qué clientes tienen mayor probabilidad de abandonar

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Creación de un conjunto de datos de ejemplo (simulando datos de clientes)
# Características: [Duración de la suscripción (meses), Gasto mensual, Reclamaciones en el último año]
X = np.array([
    [12, 50, 1], [24, 80, 0], [6, 30, 3], [36, 90, 0], [3, 20, 5],
    [48, 100, 1], [18, 60, 2], [1, 15, 8], [30, 75, 1], [9, 40, 4],
    [5, 25, 6], [40, 95, 0], [15, 55, 2], [2, 22, 7], [28, 65, 1]
])

# Etiqueta: 1 si el cliente abandonó (churn), 0 si no
y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0])
print("--- Datos de Clientes (Simulados) ---")
print("Características (X):")
print(X)
print("\nEtiquetas (y) - 1 es Churn:")
print(y)
print("\n" + "="*40 + "\n")

# 2. División de los datos en conjuntos de entrenamiento y prueba
# Usamos train_test_split para dividir los datos (80% para entrenamiento, 20% para prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("--- División de Datos (train_test_split) ---")
print(f"Tamaño del conjunto de entrenamiento: {X_train.shape[0]} clientes")
print(f"Tamaño del conjunto de prueba: {X_test.shape[0]} clientes")
print("\n" + "="*40 + "\n")

# 3. Inicialización y Entrenamiento de los Modelos

# a) Regresión Logística (LogisticRegression)
print("--- 1. Regresión Logística ---")
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train, y_train)
y_pred_log_reg = log_reg.predict(X_test)
acc_log_reg = accuracy_score(y_test, y_pred_log_reg)
print(f"Precisión del modelo: {acc_log_reg:.2f}")

# b) Árbol de Decisión (DecisionTreeClassifier)
print("\n--- 2. Árbol de Decisión ---")
tree_clf = DecisionTreeClassifier(random_state=42)
tree_clf.fit(X_train, y_train)
y_pred_tree = tree_clf.predict(X_test)
acc_tree = accuracy_score(y_test, y_pred_tree)
print(f"Precisión del modelo: {acc_tree:.2f}")

# c) Bosque Aleatorio (RandomForestClassifier)
print("\n--- 3. Bosque Aleatorio ---")
forest_clf = RandomForestClassifier(random_state=42)
forest_clf.fit(X_train, y_train)
y_pred_forest = forest_clf.predict(X_test)
acc_forest = accuracy_score(y_test, y_pred_forest)
print(f"Precisión del modelo: {acc_forest:.2f}")

# d) K-Vecinos más Cercanos (KNeighborsClassifier)
print("\n--- 4. K-Vecinos más Cercanos ---")
knn_clf = KNeighborsClassifier(n_neighbors=3)
knn_clf.fit(X_train, y_train)
y_pred_knn = knn_clf.predict(X_test)
acc_knn = accuracy_score(y_test, y_pred_knn)
print(f"Precisión del modelo: {acc_knn:.2f}")

# e) Máquinas de Vectores de Soporte (SVC)
print("\n--- 5. Máquinas de Vectores de Soporte (SVC) ---")
svm_clf = SVC(kernel='linear', random_state=42)
svm_clf.fit(X_train, y_train)
y_pred_svm = svm_clf.predict(X_test)
acc_svm = accuracy_score(y_test, y_pred_svm)
print(f"Precisión del modelo: {acc_svm:.2f}")

print("\n" + "="*40 + "\n")

# 4. Resumen y uso de un modelo para una nueva predicción
print("--- Resumen de Precisión de Modelos ---")
print(f"Regresión Logística: {acc_log_reg:.2f}")
print(f"Árbol de Decisión: {acc_tree:.2f}")
print(f"Bosque Aleatorio: {acc_forest:.2f}")
print(f"K-Vecinos: {acc_knn:.2f}")
print(f"SVC: {acc_svm:.2f}")
print("\n" + "="*40 + "\n")


# 5. Predicción para un nuevo cliente
# Supongamos que el Bosque Aleatorio fue el mejor modelo y lo usamos.
print("--- Predicción Detallada para un Nuevo Cliente ---")
# Características del nuevo cliente:
duracion = 8  # meses
gasto = 35    # mensual
reclamaciones = 5 # en el último año

nuevo_cliente = np.array([[duracion, gasto, reclamaciones]])

# Usar el modelo para predecir la probabilidad de cada clase (0: No abandona, 1: Abandona)
prediccion_proba = forest_clf.predict_proba(nuevo_cliente)
prediccion = forest_clf.predict(nuevo_cliente)

print(f"Cliente con las siguientes características:")
print(f"  - Duración de la suscripción: {duracion} meses")
print(f"  - Gasto mensual: ${gasto}")
print(f"  - Reclamaciones en el último año: {reclamaciones}\n")

print(f"Probabilidades calculadas por el modelo (Bosque Aleatorio):")
print(f"  - Probabilidad de NO abandonar: {prediccion_proba[0][0]:.2%}")
print(f"  - Probabilidad de SÍ abandonar (Churn): {prediccion_proba[0][1]:.2%}\n")

if prediccion[0] == 1:
    print("Resultado final: El modelo predice que el cliente SÍ abandonará el servicio.")
else:
    print("Resultado final: El modelo predice que el cliente NO abandonará el servicio.")
