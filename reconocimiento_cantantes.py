import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import numpy as np
import os 
from typing import Tuple, List



def cargar_dataset_cantantes(base_path: str = "cantantes_dataset", target_size: Tuple[int, int] = (50, 97)) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    Carga imágenes reales de rostros desde subdirectorios (una clase por subdirectorio).
    """
    X: List[np.ndarray] = []
    y: List[int] = []
    target_names: List[str] = []

    if not os.path.exists(base_path):
        print(f" ERROR: El directorio base '{base_path}' no existe.")
        print(" Asegúrate de crearlo y llenarlo con subcarpetas de cantantes.")
        return np.array([]), np.array([]), np.array([]), (0, 0)

    person_dirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    if not person_dirs:
        print(f" ERROR: No se encontraron subcarpetas en '{base_path}'.")
        return np.array([]), np.array([]), np.array([]), (0, 0)
        
    for i, name in enumerate(person_dirs):
        person_path = os.path.join(base_path, name)
        target_names.append(name) 

        for filename in os.listdir(person_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(person_path, filename)
                
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is not None:
                    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                    
                    img_vector = img_resized.flatten()
                    
                    X.append(img_vector)
                    y.append(i)

    img_shape = (target_size[1], target_size[0]) 
    print(f" Carga finalizada. Se encontraron {len(X)} imágenes de {len(target_names)} personas.")
    
    return np.array(X), np.array(y), np.array(target_names), img_shape


def predecir_cara(model: SVC, X_test: np.ndarray, y_test: np.ndarray, target_names: np.ndarray, img_shape: Tuple[int, int], imagen_index: int):
    """Realiza y visualiza una predicción individual."""
    if imagen_index >= len(X_test):
        print(f" Índice fuera de rango. El máximo es {len(X_test) - 1}.")
        return

    cara = X_test[imagen_index].reshape(1, -1)
    
    prediccion = model.predict(cara)[0]
    confianza = np.max(model.predict_proba(cara))

    plt.figure(figsize=(8, 4))
    
    plt.subplot(1, 2, 1)
    plt.imshow(X_test[imagen_index].reshape(img_shape).astype(np.uint8), cmap='gray')
    plt.title('Cara a predecir')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.text(0.5, 0.5, f'Cantante:\n{target_names[prediccion]}\n\nConfianza:\n{confianza:.2f}',
             ha='center', va='center', fontsize=16)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    print(f" Resultado: {target_names[prediccion]} (confianza: {confianza:.2f})")


if __name__ == "__main__":
    
    print(" 🎬 Proyecto de Reconocimiento Facial de Cantantes")
    print(" Cargando dataset de cantantes desde el directorio 'cantantes_dataset'...")
    X, y, target_names, img_shape = cargar_dataset_cantantes()

    if len(X) == 0:
        print(" ¡Proceso detenido! No se pudo continuar sin imágenes.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        model = SVC(kernel='linear', random_state=42, probability=True)
        print("\n Iniciando entrenamiento del modelo SVC...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n Precisión: {accuracy:.2f}")

        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        
        for i in range(10):
            ax = axes[i//5, i%5]
            if i < len(X_test):
                ax.imshow(X_test[i].reshape(img_shape).astype(np.uint8), cmap='gray')
                
                real = target_names[y_test[i]]
                pred = target_names[y_pred[i]]

                color = 'green' if real == pred else 'red'
                ax.set_title(f'Real: {real}\nPred: {pred}', color=color, fontsize=10)
                ax.axis('off')
            else:
                ax.axis('off') 
                
        plt.suptitle(f'Reconocimiento Facial - Precisión: {accuracy:.2f}', fontsize=16)
        plt.tight_layout()
        plt.show()

        predecir_cara(model, X_test, y_test, target_names, img_shape, 0)
        predecir_cara(model, X_test, y_test, target_names, img_shape, 5)

        print(f"\n Cantantes en el dataset:")
        for i, nombre in enumerate(target_names):
            print(f"   {i+1}. {nombre}")