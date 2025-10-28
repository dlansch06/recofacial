import cv2
import os
import numpy as np
from matplotlib import pyplot as plt

class ReconocimientoFacial:
    def __init__(self, ruta_datos='cantantes_dataset/'): 
        """
        Inicializa el sistema de reconocimiento facial
        ruta_datos: carpeta que contiene subcarpetas con imágenes de cada persona
        """
        self.ruta_datos = ruta_datos
        self.detector_rostros = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.reconocedor = cv2.face.LBPHFaceRecognizer_create()
        self.etiquetas = {} 
        self.rostros = []
        self.ids = []
    
    def preprocesar_imagen(self, imagen):
        """
        Pre-procesa una imagen (a gris, ecualización de histograma y desenfoque)
        """
        
        if len(imagen.shape) == 3:
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        else:
            gris = imagen
        
        gris = cv2.equalizeHist(gris)
        
        gris = cv2.GaussianBlur(gris, (5, 5), 0)
        
        return gris
    
    def cargar_datos(self):
        """
        Carga las imágenes de entrenamiento desde carpetas (cantantes_dataset/...)
        """
        print("Cargando datos de entrenamiento...")
        id_actual = 0
        
        if not os.path.exists(self.ruta_datos):
            print(f"ERROR: No se encontró la carpeta de datos: {self.ruta_datos}")
            return False
            
        for persona in os.listdir(self.ruta_datos):
            ruta_persona = os.path.join(self.ruta_datos, persona)
            
            if not os.path.isdir(ruta_persona):
                continue
            
            self.etiquetas[id_actual] = persona
            print(f"Cargando imágenes de: {persona}")
            
            for archivo in os.listdir(ruta_persona):
                if archivo.lower().endswith(('.jpg', '.jpeg', '.png')): 
                    ruta_imagen = os.path.join(ruta_persona, archivo)
                    imagen = cv2.imread(ruta_imagen)
                    
                    if imagen is None:
                        print(f"ERROR: No se pudo cargar la imagen: {ruta_imagen}")
                        continue
                    
                    gris = self.preprocesar_imagen(imagen)
                    
                    rostros = self.detector_rostros.detectMultiScale(
                        gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                    )
                    
                    for (x, y, w, h) in rostros:
                        rostro = gris[y:y+h, x:x+w]
                        rostro = cv2.resize(rostro, (200, 200)) 
                        self.rostros.append(rostro)
                        self.ids.append(id_actual)
            
            id_actual += 1
        
        print(f"\nTotal de rostros cargados: {len(self.rostros)} de {len(self.etiquetas)} personas.")
        return len(self.rostros) > 0
    
    def entrenar(self):
        """
        Entrena el modelo con los datos cargados
        """
        if len(self.rostros) == 0:
            print("No hay datos para entrenar")
            return False
        
        if len(np.unique(self.ids)) < 2:
             print("ADVERTENCIA: Se recomienda tener al menos imágenes de dos personas distintas para un entrenamiento significativo.")
        
        print("Entrenando modelo...")
        self.reconocedor.train(self.rostros, np.array(self.ids))
        print("¡Entrenamiento completado!")
        return True
    
    def reconocer_rostro(self, imagen):
        """
        Reconoce rostros en una imagen
        Retorna: lista de (nombre, confianza, coordenadas)
        """
        gris = self.preprocesar_imagen(imagen)
        rostros = self.detector_rostros.detectMultiScale(
            gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        resultados = []
        for (x, y, w, h) in rostros:
            rostro = gris[y:y+h, x:x+w]
            rostro = cv2.resize(rostro, (200, 200))
            
            id_predicho, confianza = self.reconocedor.predict(rostro)
            nombre = self.etiquetas.get(id_predicho, "Desconocido")
            
            resultados.append((nombre, confianza, (x, y, w, h)))
        
        return resultados
    
    def visualizar_resultado(self, imagen, resultados):
        """
        Visualiza la imagen con los rostros detectados usando matplotlib
        """
        imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(imagen_rgb)
        plt.axis('off')
        
        for nombre, confianza, (x, y, w, h) in resultados:
            
            color = 'green' if confianza < 80 else 'red' 
            
            rect = plt.Rectangle((x, y), w, h, fill=False, 
                                 edgecolor=color, linewidth=2)
            plt.gca().add_patch(rect)
            
            
            similitud = max(0, 100 - confianza * 0.5) 
            texto = f"{nombre} ({similitud:.1f}%)"
            plt.text(x, y-10, texto, color='white', fontsize=12,
                     bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))
        
        plt.title('Reconocimiento Facial de Cantantes', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    
    sistema = ReconocimientoFacial(ruta_datos='cantantes_dataset/') 
    
    if sistema.cargar_datos():
        sistema.entrenar()
 
        NOMBRE_CANTANTE_PRUEBA = 'duki'
        NOMBRE_ARCHIVO_PRUEBA = 'duki1.jpeg' 
        
        ruta_imagen_prueba = os.path.join(sistema.ruta_datos, NOMBRE_CANTANTE_PRUEBA, NOMBRE_ARCHIVO_PRUEBA)
        
        print(f"\n--- Probando reconocimiento con: {ruta_imagen_prueba} ---")
        imagen_prueba = cv2.imread(ruta_imagen_prueba)
        
        if imagen_prueba is not None:
            resultados = sistema.reconocer_rostro(imagen_prueba)
            
            
            if resultados:
                for nombre, confianza, coords in resultados:
                    similitud = max(0, 100 - confianza * 0.5) 
                    print(f" ROSTRO RECONOCIDO: {nombre.upper()}")
                    print(f"  Similitud (Estimada): {similitud:.2f}% (Distancia: {confianza:.2f})")
            else:
                print("NO SE DETECTARON ROSTROS EN LA IMAGEN DE PRUEBA.")
            
            
            if resultados:
                sistema.visualizar_resultado(imagen_prueba, resultados)

        else:
            print(f"\nERROR: No se encontró o cargó la imagen de prueba en la ruta: '{ruta_imagen_prueba}'.")
            print("Verifica que el archivo exista y que no sea el archivo '.avif'.")
    else:
        print("\nNo se pudieron cargar los datos. Verifica la estructura de la carpeta 'cantantes_dataset/'.")