import cv2
import numpy as np


def MSRetinex(im, sigmaS, saturatedpix, precision):

    # Convertir la imagen a la escala de precisión y agregar 1 para aplicar logaritmo
    im = np.floor((2 ** precision - 1) * (im - np.min(im)) / (np.max(im) - np.min(im))) + 1
    im = im.astype(np.float64)

    nscale = len(sigmaS)
    ret = np.zeros_like(im)

    for n in range(nscale):
        # Aplicar el filtro gaussiano
        ibl = cv2.GaussianBlur(im, (0, 0), sigmaS[n])
        if n == 0:
            ret = (np.log(im) - np.log(ibl)) / nscale
        else:
            ret = 0.5 * (ret + (np.log(im) - np.log(ibl)) / nscale)

    ret = np.exp(ret) - 1

    # Normalizar entre [0,1]
    ret = (ret - np.min(ret)) / (np.max(ret) - np.min(ret))

    # Aplicar ajuste de histograma basado en saturación
    s1 = saturatedpix[0] / 100
    s2 = (100 - saturatedpix[1]) / 100
    hist, bins = np.histogram(ret.flatten(), bins=256, range=(0, 1), density=True)
    cumhist = np.cumsum(hist) / np.sum(hist)

    lower_bound = bins[np.max(np.where(cumhist < s1)[0])] if np.any(cumhist < s1) else 0
    upper_bound = bins[np.min(np.where(cumhist > s2)[0])] if np.any(cumhist > s2) else 1

    ret = np.clip(ret, lower_bound, upper_bound)

    # Reescalar la imagen procesada a la escala de precisión
    ret = np.floor((2 ** precision - 1) * (ret - np.min(ret)) / (np.max(ret) - np.min(ret)))

    return ret.astype(np.uint8)
