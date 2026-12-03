import math
import cv2
import numpy as np

print("Alejandra Rivera Valenzuela NC = 0200")

# Cargar clasificadores en cascada pre-entrenados (Paso 3)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Lista explícita con la imagen solicitada
imagenes = ["yayoi_0200_k.JPG"]

for nombre_archivo in imagenes:
    base = nombre_archivo.rsplit(".", 1)[0]
    print(f"\n{'='*55}")
    print(f"[0200] INICIANDO PROCESAMIENTO DE IMAGEN: {nombre_archivo}")
    print(f"{'='*55}")

    # =====================================================
    # 1. CARGA DE IMÁGENES (Color y aislamiento de canales) 0200
    # =====================================================
    img_color = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)
    if img_color is None:
        print(
            f"[0200] ERROR: No se encontró el archivo '{nombre_archivo}' en la carpeta."
        )
        continue

    print(
        f"[0200] 1. Carga de imagen ({nombre_archivo}) -> Dimensiones: {img_color.shape}"
    )
    cv2.imshow(f"0200 - 1a. Original ({nombre_archivo})", img_color)
    cv2.waitKey(0)

    # 1b. Canal Azul (B) - Anulamos Verde (1) y Rojo (2)
    img_azul = img_color.copy()
    img_azul[:, :, 1] = 0
    img_azul[:, :, 2] = 0
    cv2.imwrite(f"{base}_1b_canal_azul.jpg", img_azul)
    cv2.imshow(f"0200 - 1b. Canal Azul ({nombre_archivo})", img_azul)
    cv2.waitKey(0)

    # 1c. Canal Verde (G) - Anulamos Azul (0) y Rojo (2)
    img_verde = img_color.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0
    cv2.imwrite(f"{base}_1c_canal_verde.jpg", img_verde)
    cv2.imshow(f"0200 - 1c. Canal Verde ({nombre_archivo})", img_verde)
    cv2.waitKey(0)

    # 1d. Canal Rojo (R) - Anulamos Azul (0) y Verde (1)
    img_rojo = img_color.copy()
    img_rojo[:, :, 0] = 0
    img_rojo[:, :, 1] = 0
    cv2.imwrite(f"{base}_1d_canal_rojo.jpg", img_rojo)
    cv2.imshow(f"0200 - 1d. Canal Rojo ({nombre_archivo})", img_rojo)
    cv2.waitKey(0)

    print(
        f"[0200] 1b-1d. Canales aislados ({nombre_archivo}) -> Guardados como azul, verde y rojo."
    )

    # =====================================================
    # 2. VERSIÓN EN ESCALA DE GRISES 0200
    # =====================================================
    img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)
    print(
        f"[0200] 2. Escala de grises ({nombre_archivo}) -> Dimensiones: {img_gray.shape}"
    )
    cv2.imwrite(f"{base}_2_gris.jpg", img_gray)
    cv2.imshow(f"0200 - 2. Escala de Grises ({nombre_archivo})", img_gray)
    cv2.waitKey(0)

    # =====================================================
    # 3. DETECCIÓN DE ROSTRO Y OJOS 0200
    # =====================================================
    img_deteccion = img_color.copy()
    faces_detected = face_cascade.detectMultiScale(
        img_gray, scaleFactor=1.1, minNeighbors=5
    )
    print(
        f"[0200] 3. Detección en {nombre_archivo} -> Rostros detectados: {len(faces_detected)}"
    )

    angulo = 0.0
    if len(faces_detected) > 0:
        (x, y, w, h) = faces_detected[0]
        cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Búsqueda de ojos dentro del rectángulo del rostro
        eyes = eyes_cascade.detectMultiScale(img_gray[y : y + h, x : x + w])
        print(f"[0200]   Ojos detectados en {nombre_archivo}: {len(eyes)}")

        centros_ojos = []
        for ex, ey, ew, eh in eyes:
            cv2.rectangle(
                img_deteccion,
                (x + ex, y + ey),
                (x + ex + ew, y + ey + eh),
                (255, 255, 255),
                2,
            )
            centros_ojos.append((x + ex + ew // 2, y + ey + eh // 2))

        if len(centros_ojos) >= 2:
            ojo1, ojo2 = centros_ojos[0], centros_ojos[1]
            if ojo1[0] > ojo2[0]:
                ojo1, ojo2 = ojo2, ojo1
            dy = ojo2[1] - ojo1[1]
            dx = ojo2[0] - ojo1[0]
            angulo = math.degrees(math.atan2(dy, dx))
    else:
        print(
            f"[0200]   Aviso en {nombre_archivo}: Haar Cascade no detectó rostro humano."
        )

    cv2.imwrite(f"{base}_3_deteccion.jpg", img_deteccion)
    cv2.imshow(f"0200 - 3. Deteccion ({nombre_archivo})", img_deteccion)
    cv2.waitKey(0)

    # =====================================================
    # 4. ENDEREZAR UNA IMAGEN (Rotación afín) 0200
    # =====================================================
    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    print(
        f"[0200] 4. Enderezado ({nombre_archivo}) -> Rotación aplicada: {angulo:.2f}°"
    )
    cv2.imwrite(f"{base}_4_enderezada.jpg", img_rotated)
    cv2.imshow(f"0200 - 4. Enderezada ({nombre_archivo})", img_rotated)
    cv2.waitKey(0)

    # 4b. Detección sobre la imagen rotada (rectángulo verde)
    img_rotada_deteccion = img_rotated.copy()
    faces_rotated_vis = face_cascade.detectMultiScale(
        cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY),
        scaleFactor=1.1,
        minNeighbors=5,
    )
    for rx, ry, rw, rh in faces_rotated_vis:
        cv2.rectangle(
            img_rotada_deteccion, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2
        )

    cv2.imwrite(f"{base}_4b_rotada_deteccion.jpg", img_rotada_deteccion)
    cv2.imshow(
        f"0200 - 4b. Rotada con Deteccion ({nombre_archivo})",
        img_rotada_deteccion,
    )
    cv2.waitKey(0)

    # =====================================================
    # 5. RECORTE DE LA CARA (Crop con padding)0200
    # =====================================================
    faces_rotated = face_cascade.detectMultiScale(
        cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY),
        scaleFactor=1.1,
        minNeighbors=5,
    )

    if len(faces_rotated) > 0:
        (x, y, w, h) = faces_rotated[0]
        p = 10
        y1 = max(0, y - p + 1)
        y2 = min(rows, y + h + p)
        x1 = max(0, x - p + 1)
        x2 = min(cols, x + w + p)
        img_crop = img_rotated[y1:y2, x1:x2]
        print(
            f"[0200] 5. Recorte ({nombre_archivo}) -> Área recortada con padding p={p}: {img_crop.shape}"
        )
    else:
        img_crop = img_rotated.copy()
        print(
            f"[0200] 5. Recorte ({nombre_archivo}) -> Sin coordenadas de rostro, se conserva completa."
        )

    cv2.imwrite(f"{base}_5_recorte.jpg", img_crop)
    cv2.imshow(f"0200 - 5. Recorte ({nombre_archivo})", img_crop)
    cv2.waitKey(0)

    # =====================================================
    # 6. REDIMENSIONAMIENTO DE IMÁGENES (Resize)0200
    # =====================================================
    tamano_objetivo = (300, 300)
    img_resized = cv2.resize(
        img_crop, tamano_objetivo, interpolation=cv2.INTER_LINEAR
    )
    print(
        f"[0200] 6. Redimensionamiento ({nombre_archivo}) -> Nuevo tamaño: {img_resized.shape}"
    )
    cv2.imwrite(f"{base}_6_redimensionada.jpg", img_resized)
    cv2.imshow(
        f"0200 - 6. Redimensionada 300x300 ({nombre_archivo})", img_resized
    )
    cv2.waitKey(0)

    # =====================================================
    # 7. NORMALIZACIÓN 0200
    # =====================================================
    # 7a. Normalización visual (Min-Max entre 0 y 255)
    norm_img = np.zeros((300, 300))
    norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(f"{base}_7_normalizada_visual.jpg", norm_img)
    cv2.imshow(f"0200 - 7. Normalizada Visual ({nombre_archivo})", norm_img)
    cv2.waitKey(0)

    # 7b. Normalización estadística para Red Neuronal (Media 0, Desviación estándar 1)
    img_float = img_resized.astype(np.float32)
    media = np.mean(img_float, axis=(0, 1))
    desv_std = np.std(img_float, axis=(0, 1))
    img_nn_ready = (img_float - media) / (desv_std + 1e-7)

    print(
        f"[0200] 7. Normalización ({nombre_archivo}) -> Visual guardada y tensor NN listo: {img_nn_ready.shape}"
    )

    # Cerrar las ventanas de la imagen actual antes de pasar a la siguiente
    cv2.destroyAllWindows()

print("\n[0200] Proceso finalizado para yayoi_0200_k.JPG.")
print("Alejandra Rivera Valenzuela NC = 0200")