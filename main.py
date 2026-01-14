"""import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from skimage import img_as_float, color
from retinex import MSRetinex

carpeta_imagenes = 'MINA IMAGES'
archivos_imagenes = sorted([f for f in os.listdir(carpeta_imagenes) if f.lower().endswith(('png', 'jpg', 'jpeg'))])

# Parámetros para MSRetinex
precision = 8
sigmaS2 = [80, 154, 250]
pixeles_saturados = [1, 1]

# Normalización de dimensiones
tamanio_objetivo = (512, 512)

# Inicializar SIFT
sift = cv2.SIFT_create()
emparejador = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)  # Brute-force matcher con L2 para SIFT

# Variables para almacenar los descriptores anteriores
keypoints_previos = None
descriptores_previos = None
imagen_previa = None

# Parámetro de iteraciones de RANSAC
iteraciones_ransac = 1000  # Número de iteraciones mínimo de RANSAC
umbral_distancia = 0.3  # Umbral para seleccionar las mejores coincidencias

# Iterar sobre las imágenes
for indice, nombre_imagen in enumerate(archivos_imagenes):
    # Cargar la imagen
    ruta_imagen = os.path.join(carpeta_imagenes, nombre_imagen)
    imagen = cv2.imread(ruta_imagen)
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    # Redimensionar la imagen
    imagen_redimensionada = cv2.resize(imagen, tamanio_objetivo, interpolation=cv2.INTER_AREA)

    # Extraer la luminancia y normalizar
    luminancia = np.max(imagen_redimensionada, axis=2)
    luminancia_normalizada = img_as_float(luminancia)

    # Aplicar MSRetinex
    imagen_retinex = MSRetinex(luminancia_normalizada, sigmaS2, pixeles_saturados, precision)

    # Convertir la imagen a espacio HSV y modificar el canal de valor
    imagen_hsv = color.rgb2hsv(imagen_redimensionada)
    imagen_hsv[:, :, 2] = img_as_float(imagen_retinex)
    imagen_procesada = color.hsv2rgb(imagen_hsv)

    # Ajustar la imagen procesada al rango [0,255] para OpenCV
    imagen_procesada_uint8 = (imagen_procesada * 255).astype(np.uint8)

    # Convertir a escala de grises para SIFT
    imagen_gris = cv2.cvtColor(imagen_procesada_uint8, cv2.COLOR_RGB2GRAY)

    # Detectar los puntos clave y descriptores
    keypoints, descriptores = sift.detectAndCompute(imagen_gris, None)

    # Dibujar los puntos clave en la imagen
    imagen_sift = cv2.drawKeypoints(imagen_procesada_uint8, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)



    if descriptores is not None and descriptores_previos is not None:
        # Emparejar descriptores con la imagen anterior
        coincidencias = emparejador.match(descriptores_previos, descriptores)

        # Filtrar las mejores coincidencias por distancia
        coincidencias = sorted(coincidencias, key=lambda x: x.distance)[:int(len(coincidencias) * umbral_distancia)]

        if len(coincidencias) > 4:  # al menos 4 coincidencias para RANSAC
            try:
                # Obtener puntos de correspondencia
                puntos_fuente = np.float32([keypoints_previos[m.queryIdx].pt for m in coincidencias]).reshape(-1, 1, 2)
                puntos_destino = np.float32([keypoints[m.trainIdx].pt for m in coincidencias]).reshape(-1, 1, 2)

                # Aplicar RANSAC con al menos 1000 iteraciones
                matriz_homografia, mascara = cv2.findHomography(puntos_fuente, puntos_destino, cv2.RANSAC, 5.0, maxIters=iteraciones_ransac)

                if mascara is not None:
                    inliers = mascara.ravel().sum()  # Contar inliers válidos
                    total_coincidencias = len(coincidencias)
                    porcentaje_validas = inliers / total_coincidencias

                    print(f'Imagen: {nombre_imagen} - Coincidencias válidas: {porcentaje_validas:.2%}')

                    # Si las coincidencias válidas son menores al 50%, descartar la imagen
                    if porcentaje_validas < 0.5:
                        print(f'Imagen {nombre_imagen} descartada por baja calidad de correspondencias.')
                        continue  # Saltar al siguiente ciclo

            except IndexError:
                print(f'Error en RANSAC con la imagen {nombre_imagen}, posiblemente por falta de keypoints suficientes.')
                continue  # Saltar la imagen si hay un problema con los índices


        imagen_emparejada = cv2.drawMatches(imagen_previa, keypoints_previos, imagen_redimensionada, keypoints, coincidencias, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

       # imagen con correspondencias después de RANSAC
        plt.figure(figsize=(12, 6))
        plt.imshow(imagen_emparejada)
        plt.title(f'Correspondencias después de RANSAC: {nombre_imagen}')
        plt.axis('off')
        plt.show()

    #imagen y descriptores para la siguiente iteración
    keypoints_previos = keypoints
    descriptores_previos = descriptores
    imagen_previa = imagen_redimensionada



"""
"""
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from skimage import img_as_float, color
from retinex import MSRetinex

# Carpeta de imágenes
carpeta_imagenes = 'MINA IMAGES'
archivos_imagenes = sorted([f for f in os.listdir(carpeta_imagenes) if f.lower().endswith(('png', 'jpg', 'jpeg'))])

# Parámetros para MSRetinex
precision = 8
sigmaS2 = [80, 154, 250]
pixeles_saturados = [1, 1]

# Normalización de dimensiones
tamanio_objetivo = (512, 512)

# Inicializar SIFT y emparejador
sift = cv2.SIFT_create()
emparejador = cv2.BFMatcher(cv2.NORM_L2)

# Variables para imágenes anteriores
keypoints_previos = None
descriptores_previos = None
imagen_previa = None

# Homografías relativas a la imagen 0
homografias_relativas = []

# Lienzo grande y traslación inicial
lienzo_ancho = 3000
lienzo_alto = 1500
lienzo = np.zeros((lienzo_alto, lienzo_ancho, 3), dtype=np.uint8)
traslacion = np.array([[1, 0, lienzo_ancho // 3],
                       [0, 1, lienzo_alto // 3],
                       [0, 0, 1]], dtype=np.float32)

# Parámetros de RANSAC
iteraciones_ransac = 1000
umbral_ratio = 0.75
umbral_inliers = 0.5

# Iterar sobre las imágenes
for indice, nombre_imagen in enumerate(archivos_imagenes):
    ruta_imagen = os.path.join(carpeta_imagenes, nombre_imagen)
    imagen = cv2.imread(ruta_imagen)
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    imagen_redimensionada = cv2.resize(imagen, tamanio_objetivo, interpolation=cv2.INTER_AREA)

    # Preprocesamiento con Retinex
    luminancia = np.max(imagen_redimensionada, axis=2)
    luminancia_normalizada = img_as_float(luminancia)
    imagen_retinex = MSRetinex(luminancia_normalizada, sigmaS2, pixeles_saturados, precision)

    imagen_hsv = color.rgb2hsv(imagen_redimensionada)
    imagen_hsv[:, :, 2] = img_as_float(imagen_retinex)
    imagen_procesada = color.hsv2rgb(imagen_hsv)
    imagen_procesada_uint8 = (imagen_procesada * 255).astype(np.uint8)
    imagen_gris = cv2.cvtColor(imagen_procesada_uint8, cv2.COLOR_RGB2GRAY)

    # SIFT
    keypoints, descriptores = sift.detectAndCompute(imagen_gris, None)

    if descriptores is not None and descriptores_previos is not None:
        # KNN matching
        matches_knn = emparejador.knnMatch(descriptores_previos, descriptores, k=2)

        # Ratio test
        buenas_coincidencias = []
        for m, n in matches_knn:
            if m.distance < umbral_ratio * n.distance:
                buenas_coincidencias.append(m)

        if len(buenas_coincidencias) >= 4:
            puntos_fuente = np.float32([keypoints_previos[m.queryIdx].pt for m in buenas_coincidencias]).reshape(-1, 1, 2)
            puntos_destino = np.float32([keypoints[m.trainIdx].pt for m in buenas_coincidencias]).reshape(-1, 1, 2)

            matriz_h, mascara = cv2.findHomography(puntos_fuente, puntos_destino, cv2.RANSAC, 5.0, maxIters=iteraciones_ransac)

            if matriz_h is not None and mascara is not None:
                inliers = mascara.ravel().sum()
                porcentaje_validas = inliers / len(buenas_coincidencias)

                print(f'Imagen: {nombre_imagen} - Inliers válidos: {porcentaje_validas:.2%}')
                if porcentaje_validas < umbral_inliers:
                    print(f'Imagen {nombre_imagen} descartada por baja calidad de correspondencias.')
                    continue

                # Calcular homografía relativa a la imagen 0
                if indice == 1:
                    homografias_relativas.append(matriz_h)
                else:
                    homografias_relativas.append(homografias_relativas[-1] @ matriz_h)

                # Warp con respecto a la imagen 0
                H_relativa = traslacion @ homografias_relativas[-1]
                warp = cv2.warpPerspective(imagen_redimensionada, H_relativa, (lienzo_ancho, lienzo_alto), flags=cv2.INTER_LINEAR)
                mask = (warp > 0)
                lienzo[mask] = warp[mask]

    elif indice == 0:
        # Insertar la primera imagen en el centro del lienzo
        warp = cv2.warpPerspective(imagen_redimensionada, traslacion, (lienzo_ancho, lienzo_alto), flags=cv2.INTER_LINEAR)
        mask = (warp > 0)
        lienzo[mask] = warp[mask]

    # Actualizar referencias
    keypoints_previos = keypoints
    descriptores_previos = descriptores
    imagen_previa = imagen_redimensionada

# Mostrar solo el mosaico final
plt.figure(figsize=(14, 7))
plt.imshow(lienzo)
plt.title('Mosaico centrado con homografías relativas')
plt.axis('off')
plt.show()
"""

# -*- coding: utf-8 -*-
import os, re, textwrap
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from skimage import img_as_float, color
from skimage.restoration import richardson_lucy
from retinex import MSRetinex
import sys
sys.path.insert(0, r"C:\Users\yesen\OneDrive\Escritorio\MSR")
# ========= CONFIG =========
carpeta_rgb   = Path(r'pull_20250922_133023\rgb')      # <-- ajusta si hace falta
carpeta_depth = Path(r'pull_20250922_133023\depth')    # <-- ajusta si hace falta
salida_base   = 'pull_20250922_133023_001'


# Ventana deslizante (pon 2 si quieres mosaico de a pare
# s)
group_size    = 2
paso          = 1

# Tamaños
PRE_W, PRE_H  = 640, 480
CANVAS_W, CANVAS_H = 3000, 1500
TX, TY        = CANVAS_W // 3, CANVAS_H // 3
OUT_W, OUT_H  = 1280, 720

# Matching/Homografía (NO es ORB-SLAM)
RATIO_TEST    = 0.8
RANSAC_REPROJ = 3.0
RANSAC_ITERS  = 8000
RANSAC_CONF   = 0.999

# Retinex (se mantiene)
ENABLE_RETINEX    = True
RETINEX_PRECISION = 8
RETINEX_SIGMAS    = [80, 154, 250]
RETINEX_SATPIX    = [1, 1]

# Intrínsecos reales de base (D435 640x480)
FX0, FY0, CX0, CY0 = 607.565308, 607.529480, 329.409027, 247.110123
W0, H0 = 640, 480

DEPTH_MAP_FACTOR = 1000.0
FALLBACK_FPS     = 30.0

# ========= timestamps uniformes =========
UNIFORM_TIMESTAMPS = True
OUTPUT_FPS         = 30.0
START_AT_FIRST_TS  = True

# Paralelización
NUM_WORKERS = max(1, os.cpu_count()-1)

# ========= Umbrales de robustez =========
# Nitidez
BLUR_THR           = 80.0     # var(Laplaciano) mínima para “nítido”
ALLOW_PERCENT_BLUR = 0.66     # hasta ~2/3 borrosos si ref es bueno
# Cobertura
MIN_INLIER_RATIO   = 0.50     # fracción de inliers en H
MIN_DEPTH_COVERAGE = 0.10     # % de píxeles depth > 0 en ROI

# ========= Baja iluminación (SOLO DESCARTE) =========
LOWLIGHT_ENABLE         = True
# Considera “totalmente oscura” si cumple TODOS estos umbrales:
LOWLIGHT_MEAN_THR_HARD  = 20.0   # media gris (0–255) muy baja
LOWLIGHT_BLACK_THR      = 35     # píxel <25 se considera “negro”
LOWLIGHT_BLACK_PCT_HARD = 0.60   # >80% píxeles “negros”
LOWLIGHT_STD_THR_HARD   = 6.0   # muy poca textura/contraste

# ========= Deblurring para matching (opcional) =========
DEBLUR_FOR_MATCHING       = True
DEBLUR_TRIGGER_BLUR       = 60.0     # si var(Laplace) < esto, intentar RL
DEBLUR_RL_ITERS           = 10       # 8–12 suele ir bien
DEBLUR_KERNEL_LENGTHS     = [7, 11]  # PSF lineal (px) a probar
DEBLUR_KERNEL_ANGLES_DEG  = list(range(0, 180, 15))
DEBLUR_MIN_IMPROVE_FACTOR = 1.10     # exigir ≥10% mejora de nitidez

# ========= Parámetros para el YAML (ORB-SLAM) =========
THDEPTH_YAML     = 30.0    # según tus pruebas
NFEATURES_YAML   = 5000    # según tus pruebas

# ========= Utilidades =========
def list_images(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"No existe la carpeta: {folder}")
    return sorted([f.name for f in folder.iterdir()
                   if f.suffix.lower() in ('.png','.jpg','.jpeg')])

def parse_ts_from_name(name):
    base = Path(name).stem
    m = re.search(r'(\d+\.\d+|\d+)', base)
    if m:
        try: return float(m.group(1))
        except: return None
    return None

def get_timestamp(folder: Path, filename, idx):
    t = parse_ts_from_name(filename)
    if t is not None: return t
    try: return (folder / filename).stat().st_mtime
    except: return idx / FALLBACK_FPS

def next_exploracion_folder(base):
    n = 0
    while Path(f"{base}_{n}").exists():
        n += 1
    root = Path(f"{base}_{n}")
    (root / "rgb").mkdir(parents=True, exist_ok=True)
    (root / "depth").mkdir(parents=True, exist_ok=True)
    return root

def green_cast_guard(img_rgb, ratio=1.04):
    ch_mean = img_rgb.reshape(-1,3).mean(axis=0)  # [R,G,B]
    R, G, B = ch_mean
    return (G > ratio*R) and (G > ratio*B)

# ========= Métrica de nitidez =========
def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ========= Baja iluminación =========
def lowlight_stats(gray_u8):
    mean = float(gray_u8.mean())
    std  = float(gray_u8.std())
    pct_black = float((gray_u8 < LOWLIGHT_BLACK_THR).sum()) / gray_u8.size
    return mean, std, pct_black

# ========= PSF y deblurring (RL) =========
def motion_psf(length, angle_deg):
    length = int(length)
    length = length if length % 2 == 1 else length + 1  # impar
    k = np.zeros((length, length), np.float32)
    cv2.line(k, (0, length//2), (length-1, length//2), 1, 1)
    M = cv2.getRotationMatrix2D((length/2, length/2), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = k.sum()
    if s > 0: k /= s
    return k

def try_rl_deblur_gray(gray_u8):
    base_score = blur_score(gray_u8)
    best_img, best_score = gray_u8, base_score
    g = (gray_u8.astype(np.float32) / 255.0).clip(0,1)
    for L in DEBLUR_KERNEL_LENGTHS:
        for ang in DEBLUR_KERNEL_ANGLES_DEG:
            psf = motion_psf(L, ang)
            debl = richardson_lucy(g, psf, num_iter=DEBLUR_RL_ITERS, clip=False)
            cand = np.clip(debl*255.0, 0, 255).astype(np.uint8)
            sc = blur_score(cand)
            if sc > best_score:
                best_img, best_score = cand, sc
    if best_score >= base_score * DEBLUR_MIN_IMPROVE_FACTOR:
        return best_img, best_score, True
    return gray_u8, base_score, False

# ========= Preprocesado =========
def preprocess_rgb(path: Path):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise ValueError(f"No se pudo leer RGB: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (PRE_W, PRE_H), interpolation=cv2.INTER_AREA)

    # gris para evaluar oscuridad (antes de Retinex)
    gray_probe = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    if LOWLIGHT_ENABLE:
        mean, std, pct_black = lowlight_stats(gray_probe)
        # --- SOLO DESCARTE HARD ---
        if (mean < LOWLIGHT_MEAN_THR_HARD and
            pct_black > LOWLIGHT_BLACK_PCT_HARD and
            std < LOWLIGHT_STD_THR_HARD):
            # “Totalmente oscura”: no procesar este frame
            return None, None, True, (mean, std, pct_black)
        # En preprocess_rgb(), tras leer y redimensionar:
        if green_cast_guard(img_rgb):
            print("[ColorGuard] DESCARTADO por dominante verde (AE inestable).")
            return None, None, True, ("dominante_verde",)
    # Retinex (si está activado)
    if ENABLE_RETINEX:
        L  = np.max(img_rgb, axis=2)
        Ln = img_as_float(L)
        Lr = MSRetinex(Ln, RETINEX_SIGMAS, RETINEX_SATPIX, RETINEX_PRECISION)
        hsv = color.rgb2hsv(img_rgb)
        hsv[:, :, 2] = img_as_float(Lr)
        img_rgb = (color.hsv2rgb(hsv) * 255).astype(np.uint8)

    # gris final para matching (SIFT/ECC)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Deblur por movimiento SOLO para el matching (opcional)
    if DEBLUR_FOR_MATCHING:
        score0 = blur_score(gray)
        if score0 < DEBLUR_TRIGGER_BLUR:
            debl, sc, ok = try_rl_deblur_gray(gray)
            if ok:
                gray = debl
                print(f"[Deblur] varL {score0:.1f} -> {sc:.1f}")

    return img_rgb, gray, False, None

def preprocess_depth(path: Path):
    dep = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if dep is None:
        raise ValueError(f"No se pudo leer depth: {path}")
    if dep.ndim == 3:
        dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
    dep = cv2.resize(dep, (PRE_W, PRE_H), interpolation=cv2.INTER_NEAREST)
    return dep

def clahe_gray(g, clip=3.0, tiles=(8,8)):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(g)

# ========= Geometría =========
def ecc_homography(src_gray, dst_gray, iters=200, eps=1e-5):
    srcf = src_gray.astype(np.float32)/255.0
    dstf = dst_gray.astype(np.float32)/255.0
    warp2x3 = np.eye(2,3, dtype=np.float32)
    try:
        _, warp2x3 = cv2.findTransformECC(
            dstf, srcf, warp2x3, cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, iters, eps),
            None, 5
        )
        return np.vstack([warp2x3,[0,0,1]]).astype(np.float32)
    except cv2.error:
        return None

def is_degenerate_H(H: np.ndarray) -> bool:
    if H is None or not np.all(np.isfinite(H)): return True
    det = np.linalg.det(H[:2,:2])
    if det == 0 or abs(det) < 1e-6 or abs(det) > 100.0: return True
    U,S,Vt = np.linalg.svd(H[:2,:2])
    cond = S[0]/max(S[1], 1e-12)
    if cond > 100.0: return True
    if abs(H[2,0]) > 1e-3 or abs(H[2,1]) > 1e-3: return True
    return False

def make_matcher_flann():
    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE = 1
    search_params = dict(checks=64)
    return cv2.FlannBasedMatcher(index_params, search_params)

def find_homography_robust(g1, g2, sift, flann):
    g1c, g2c = clahe_gray(g1), clahe_gray(g2)

    kp1, des1 = sift.detectAndCompute(g1c, None)
    kp2, des2 = sift.detectAndCompute(g2c, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return ecc_homography(g1c, g2c), 0.0

    # knn dos direcciones + ratio test + matches mutuos
    m12 = flann.knnMatch(des1, des2, k=2)
    good = [m for m,n in m12 if m.distance < RATIO_TEST*n.distance]
    m21 = flann.knnMatch(des2, des1, k=2)
    goodR = [m for m,n in m21 if m.distance < RATIO_TEST*n.distance]
    set_fwd = set((m.queryIdx, m.trainIdx) for m in good)
    set_rev = set((m.trainIdx, m.queryIdx) for m in goodR)
    mutual = list(set_fwd & set_rev)

    if len(mutual) < 8:
        return ecc_homography(g1c, g2c), 0.0

    pts1 = np.float32([kp1[i].pt for (i,j) in mutual]).reshape(-1,1,2)
    pts2 = np.float32([kp2[j].pt for (i,j) in mutual]).reshape(-1,1,2)

    method = getattr(cv2, 'USAC_MAGSAC', cv2.RANSAC)
    H, maskH = cv2.findHomography(
        pts1, pts2, method,
        ransacReprojThreshold=RANSAC_REPROJ,
        maxIters=RANSAC_ITERS, confidence=RANSAC_CONF
    )

    if H is None or maskH is None:
        return ecc_homography(g1c, g2c), 0.0

    inlier_ratio = float(maskH.sum())/len(pts1)

    if is_degenerate_H(H) or inlier_ratio < MIN_INLIER_RATIO:
        return ecc_homography(g1c, g2c), inlier_ratio

    # refinamiento ECC
    H_ecc = ecc_homography(g1c, g2c)
    if H_ecc is not None and not is_degenerate_H(H_ecc):
        H = H_ecc @ H

    return H, inlier_ratio

# ========= Blend RGB y fusión de depth =========
def alpha_feather(mask_bool, ksize=31):
    m = (mask_bool.astype(np.uint8)*255)
    if ksize % 2 == 0: ksize += 1
    a = cv2.GaussianBlur(m, (ksize, ksize), 0).astype(np.float32)/255.0
    return np.clip(a, 0.0, 1.0)

def blend_rgb(base, add, cov_base, cov_add, ksize=31):
    a_base, a_add = alpha_feather(cov_base, ksize), alpha_feather(cov_add, ksize)
    denom = (a_base + a_add + 1e-6)
    wa, wb = (a_add/denom)[...,None], (a_base/denom)[...,None]
    out = (add.astype(np.float32)*wa + base.astype(np.float32)*wb).astype(np.uint8)
    only_base = cov_base & (~cov_add)
    only_add  = cov_add  & (~cov_base)
    out[only_base] = base[only_base]
    out[only_add]  = add[only_add]
    return out

def fuse_depth_zbuffer(depth_canvas, depth_warp):
    if depth_canvas.dtype != np.uint16:
        depth_canvas = depth_canvas.astype(np.uint16)
    if depth_warp.dtype != np.uint16:
        depth_warp = depth_warp.astype(np.uint16)
    dc = depth_canvas
    dw = depth_warp
    take_warp = (dc == 0) & (dw > 0)
    dc[take_warp] = dw[take_warp]
    both = (dc > 0) & (dw > 0)
    dc[both] = np.minimum(dc[both], dw[both])
    return dc

def compute_virtual_K_from_roi(roi, out_size, fx_pre, fy_pre, cx_pre, cy_pre):
    x0,y0,w_roi,h_roi = roi
    cx_t, cy_t = cx_pre + TX, cy_pre + TY
    cx_roi, cy_roi = cx_t - x0, cy_t - y0
    Wout, Hout = out_size
    sx2, sy2 = Wout/float(w_roi), Hout/float(h_roi)
    fx_out, fy_out = fx_pre*sx2, fy_pre*sy2
    cx_out, cy_out = cx_roi*sx2, cy_roi*sy2
    return fx_out, fy_out, cx_out, cy_out

# ========= Worker por grupo =========
def process_group(args):
    """
    Devuelve:
      (base, ts_ref, png_rgb_bytes, png_depth_bytes, (fx,fy,cx,cy), (w,h))
    o None si el grupo falla (se loguea la causa).
    """
    (base, grp_rgb, grp_dep, carpeta_rgb_s, carpeta_depth_s,
     PRE_W, PRE_H, CANVAS_W, CANVAS_H, TX, TY,
     OUT_W, OUT_H, ENABLE_RETINEX) = args

    try: cv2.setNumThreads(1)
    except: pass

    sift  = cv2.SIFT_create()
    flann = make_matcher_flann()

    sx, sy  = PRE_W/float(W0), PRE_H/float(H0)
    fx_pre  = FX0*sx; fy_pre = FY0*sy
    cx_pre0 = CX0*sx; cy_pre0 = CY0*sy

    T_center = np.array([[1,0,TX],[0,1,TY],[0,0,1]], np.float32)

    # Cargar/preprocesar
    rgbs_all, grays_all, deps_all, tss_all, dark_mask = [], [], [], [], []
    for i, (fr, fd) in enumerate(zip(grp_rgb, grp_dep)):
        rgb, g, is_dark, stats = preprocess_rgb(Path(carpeta_rgb_s) / fr)
        if is_dark:
            mean, std, pct_black = stats
            print(f"[Grupo {base}] frame oscuro descartado: mean={mean:.1f}, std={std:.1f}, black={pct_black*100:.1f}% -> {fr}")
            dark_mask.append(True)
            continue
        dep = preprocess_depth(Path(carpeta_depth_s) / fd)
        rgbs_all.append(rgb); grays_all.append(g); deps_all.append(dep)
        tss_all.append(get_timestamp(Path(carpeta_rgb_s), fr, base+i))
        dark_mask.append(False)

    if len(rgbs_all) < 2:
        print(f"[Grupo {base}] sin resultado: demasiados frames oscuros ({sum(dark_mask)}/{len(grp_rgb)})")
        return None

    # Elegir referencia = imagen más nítida del grupo válido
    blur_vals = [blur_score(g) for g in grays_all]
    ref_idx   = int(np.argmax(blur_vals))
    if blur_vals[ref_idx] < BLUR_THR:
        print(f"[Grupo {base}] sin resultado: blur_ref={blur_vals[ref_idx]:.1f} < {BLUR_THR}")
        return None
    too_blurry = sum(b < BLUR_THR for b in blur_vals)
    if too_blurry > len(blur_vals)*ALLOW_PERCENT_BLUR:
        print(f"[Grupo {base}] sin resultado: {too_blurry}/{len(blur_vals)} borrosos (>{ALLOW_PERCENT_BLUR*100:.0f}%)")
        return None

    ts_ref  = tss_all[ref_idx]

    # Lienzos
    rgb_canvas   = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    depth_canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint16)
    cov_rgb      = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)

    # Pega referencia al centro
    Href = T_center.copy()
    ref_rgb_warp = cv2.warpPerspective(
        rgbs_all[ref_idx], Href, (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ref_dep_warp = cv2.warpPerspective(
        deps_all[ref_idx], Href, (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgb_canvas[...]   = ref_rgb_warp
    depth_canvas[...] = ref_dep_warp
    cov_rgb = (ref_rgb_warp.sum(axis=2) > 0)

    # Alinear resto → ref
    for k in range(len(rgbs_all)):
        if k == ref_idx: continue
        H, inl = find_homography_robust(grays_all[k], grays_all[ref_idx], sift, flann)
        if H is None or is_degenerate_H(H):
            print(f"[Grupo {base}] aviso: H inválida k={k} (inlier_ratio={inl:.2f})")
            continue
        Htot = T_center @ H

        # RGB
        warp_rgb = cv2.warpPerspective(
            rgbs_all[k], Htot, (CANVAS_W, CANVAS_H),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cov_k = (warp_rgb.sum(axis=2) > 0)
        rgb_canvas = blend_rgb(rgb_canvas, warp_rgb, cov_rgb, cov_k, ksize=31)
        cov_rgb |= cov_k

        # DEPTH
        warp_dep = cv2.warpPerspective(
            deps_all[k], Htot, (CANVAS_W, CANVAS_H),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        depth_canvas = fuse_depth_zbuffer(depth_canvas, warp_dep)

    # Chequeo cobertura RGB
    cov_u8 = (cov_rgb.astype(np.uint8)*255)
    cov_u8 = cv2.morphologyEx(cov_u8, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    cov_u8 = cv2.dilate(cov_u8, np.ones((5,5),np.uint8), 1)
    if cov_u8.sum() == 0:
        print(f"[Grupo {base}] sin resultado: sin cobertura RGB")
        return None

    x,y,w,h = cv2.boundingRect(cov_u8)
    roi = (x,y,w,h)

    # Recortes
    rgb_roi   = rgb_canvas[y:y+h, x:x+w]
    depth_roi = depth_canvas[y:y+h, x:x+w]

    # Cobertura depth
    depth_cov = float((depth_roi > 0).sum()) / float(depth_roi.size)
    if depth_cov < MIN_DEPTH_COVERAGE:
        print(f"[Grupo {base}] sin resultado: depth_cov={depth_cov:.2f} < {MIN_DEPTH_COVERAGE}")
        return None

    # Reescalados
    rgb_out   = cv2.resize(cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2BGR),
                           (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    depth_out = cv2.resize(depth_roi, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)

    # K virtual
    fx, fy, cx, cy = compute_virtual_K_from_roi(roi, (OUT_W, OUT_H), fx_pre, fy_pre, cx_pre0, cy_pre0)

    ok1, enc_rgb = cv2.imencode('.png', rgb_out)
    ok2, enc_dep = cv2.imencode('.png', depth_out)
    if not (ok1 and ok2):
        print(f"[Grupo {base}] sin resultado: error al codificar PNG")
        return None

    return (base, ts_ref, enc_rgb.tobytes(), enc_dep.tobytes(), (fx,fy,cx,cy), (w,h))

# ========= MAIN =========
def main():
    try: cv2.setNumThreads(max(1, os.cpu_count()//2))
    except: pass

    rgb_files = list_images(carpeta_rgb)
    dep_files = list_images(carpeta_depth)
    n = min(len(rgb_files), len(dep_files))
    assert n >= group_size, "No hay suficientes imágenes."

    tasks = []
    for base in range(0, n, paso):
        grp_rgb = rgb_files[base: base+group_size]
        grp_dep = dep_files[base: base+group_size]
        if len(grp_rgb) < group_size or len(grp_dep) < group_size:
            break
        tasks.append((
            base, grp_rgb, grp_dep, str(carpeta_rgb), str(carpeta_depth),
            PRE_W, PRE_H, CANVAS_W, CANVAS_H, TX, TY,
            OUT_W, OUT_H, ENABLE_RETINEX
        ))

    root_out  = next_exploracion_folder(salida_base)
    out_rgb   = root_out / 'rgb'
    out_depth = root_out / 'depth'
    assoc_path = root_out / 'associations.txt'

    results = []
    Ks = []

    print(f"==> Lanzando {len(tasks)} grupos con {NUM_WORKERS} procesos...")
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futures = {ex.submit(process_group, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            base_idx = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"[Grupo {base_idx}] ERROR: {e}")
                continue
            if res is None:
                continue
            results.append(res)

    results.sort(key=lambda r: r[0])

    pairs_raw = []
    idx_out = 0
    for (base, ts_ref, png_rgb, png_dep, Ktuple, roisz) in results:
        name = f"{idx_out:06d}.png"
        (out_rgb / name).write_bytes(png_rgb)
        (out_depth / name).write_bytes(png_dep)
        pairs_raw.append((ts_ref, f"rgb/{name}", ts_ref, f"depth/{name}"))
        Ks.append(Ktuple)
        idx_out += 1
        w,h = roisz
        print(f"[OK] base {base}: {name} (ROI {w}x{h})")

    # timestamps
    if UNIFORM_TIMESTAMPS and pairs_raw:
        dt = 1.0 / float(OUTPUT_FPS)
        t0 = (pairs_raw[0][0] if START_AT_FIRST_TS else 0.0)
        pairs_final = []
        for i, (_ts_r, rgb_rel, _ts_d, dep_rel) in enumerate(pairs_raw):
            t = t0 + i*dt
            pairs_final.append((t, rgb_rel, t, dep_rel))
    else:
        pairs_final = sorted(pairs_raw, key=lambda x: x[0])

    with open(assoc_path,'w') as fa:
        for ts_r, rgb_rel, ts_d, dep_rel in pairs_final:
            fa.write(f"{ts_r:.6f} {rgb_rel} {ts_d:.6f} {dep_rel}\n")

    # YAML (parametrizado según tus pruebas)
    if Ks:
        fx_m = float(np.mean([k[0] for k in Ks]))
        fy_m = float(np.mean([k[1] for k in Ks]))
        cx_m = float(np.mean([k[2] for k in Ks]))
        cy_m = float(np.mean([k[3] for k in Ks]))
    else:
        fx_m = fy_m = cx_m = cy_m = 0.0

    yaml = textwrap.dedent(f"""\
    %YAML:1.0
    Camera.fx: {fx_m:.6f}
    Camera.fy: {fy_m:.6f}
    Camera.cx: {cx_m:.6f}
    Camera.cy: {cy_m:.6f}
    Camera.k1: 0.0
    Camera.k2: 0.0
    Camera.p1: 0.0
    Camera.p2: 0.0
    Camera.k3: 0.0
    Camera.width: {OUT_W}
    Camera.height: {OUT_H}
    Camera.fps: 30.0
    Camera.bf: 30.378265
    Camera.RGB: 0
    ThDepth: {THDEPTH_YAML:.1f}
    DepthMapFactor: {DEPTH_MAP_FACTOR:.1f}
    ORBextractor.nFeatures: {NFEATURES_YAML}
    ORBextractor.scaleFactor: 1.2
    ORBextractor.nLevels: 10
    ORBextractor.iniThFAST: 12
    ORBextractor.minThFAST: 5
    Viewer.KeyFrameSize: 0.05
    Viewer.KeyFrameLineWidth: 1
    Viewer.GraphLineWidth: 0.9
    Viewer.PointSize: 2
    Viewer.CameraSize: 0.08
    Viewer.CameraLineWidth: 3
    Viewer.ViewpointX: 0
    Viewer.ViewpointY: -0.7
    Viewer.ViewpointZ: -1.8
    Viewer.ViewpointF: 500
    """)
    (root_out/'virtual.yaml').write_text(yaml, encoding='utf-8')

    print(f"\n Dataset mosaico TUM en: {root_out}")
    print(f"  - {len(pairs_final)} mosaicos")
    print("  - associations.txt y virtual.yaml generados")
    if UNIFORM_TIMESTAMPS and pairs_raw:
        t0 = (pairs_raw[0][0] if START_AT_FIRST_TS else 0.0)
        print(f"  - timestamps uniformes: {OUTPUT_FPS} Hz (t0 = {t0:.6f})")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
