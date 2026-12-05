# Procesamiento de imágenes con Python y OpenCV

Recursos del material didáctico intermodular **«Procesamiento de imágenes con Python y OpenCV»** para el Curso de especialización en Inteligencia Artificial y Big Data (Real Decreto 279/2021). Módulo principal: 5073 Programación de Inteligencia Artificial. Módulos vinculados: 5072 Sistemas de Aprendizaje Automático y 5071 Modelos de Inteligencia Artificial.

IES Lomo de La Herradura · Departamento de Informática y Comunicaciones · Curso 2026/2027
Autor: Pedro Antonio Marín Reyes

## Contenido

```
img/costa.jpg                         Imagen de trabajo usada en todos los ejemplos
codigo/tema02_imagen_digital.py       Píxeles, canales, tipo uint8
codigo/tema03_leer_mostrar_guardar.py Ciclo básico: leer, mostrar y guardar
codigo/tema04_video_webcam.py         Webcam: fotograma y bordes unidos en horizontal
codigo/tema05_color_geometria.py      Espacios de color, redimensionar, recortar, rotar
codigo/tema06_filtrado.py             Filtros de suavizado, enfoque, ecualización y CLAHE
codigo/tema07_umbralizacion.py        Umbral simple, Otsu, adaptativo y segmentación por color
codigo/tema08_bordes_morfologia.py    Canny, Sobel, Laplaciano y operaciones morfológicas
codigo/tema09_contornos.py            Contornos, medidas y dibujo
codigo/tema10_detectar_avion.py       Ejemplo completo: detectar el avión en el cielo
codigo/tema11_preparar_para_ia.py     Preparar imágenes para un modelo de IA
codigo/tema12a_cnn_parches.py         Red convolucional propia (cielo, mar, roca) con Keras
codigo/tema12b_resnet50.py            Modelo preentrenado ResNet50 y aprendizaje por transferencia
cuaderno/procesamiento_imagenes.ipynb Todos los ejemplos en un cuaderno de Jupyter / Google Colab
```

## Cómo usarlo

```bash
git clone https://github.com/foumacray/procesamiento-imagenes-opencv.git
cd procesamiento-imagenes-opencv
pip install -r requirements.txt
python codigo/tema10_detectar_avion.py
```

Los scripts localizan la imagen en `img/costa.jpg` a partir de su propia ubicación, así que se pueden ejecutar desde cualquier carpeta. Los que guardan resultados lo hacen en la carpeta desde la que se ejecutan.

En **Google Colab**, abre `cuaderno/procesamiento_imagenes.ipynb` (Archivo > Abrir cuaderno > GitHub) y ejecuta la primera celda, que descarga la imagen de trabajo.

El script `tema12b_resnet50.py` descarga los pesos de ResNet50 (unos 100 MB) la primera vez que se ejecuta.

## Licencia

- Código: licencia MIT (archivo `LICENSE`).
- Imagen de trabajo y textos del material: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.es). La fotografía es propiedad del autor.
