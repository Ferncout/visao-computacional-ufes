# ==============================================================================
# ASSIGNMENT 3: 3D Reconstruction from a Rectified Stereo System
# NOME: Fernanda Coutinho Correa Calazans
# ANEXOS: left.ppm, right.ppm
# ==============================================================================

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from scipy import ndimage

np.set_printoptions(precision=3, suppress=True)

########################################################################################################################
# Plane sweeping com NCC (janela uniforme)
# Input: im_l, im_r (imagens retificadas esquerda e direita em tons de cinza)
#        start (disparidade inicial), steps (quantidade de disparidades testadas), wid (largura da janela)
# Output: best_map (mapa de disparidade, com x1 - x2 em pixels)

def plane_sweep_ncc(im_l, im_r, start, steps, wid):
    m, n = im_l.shape

    # Array para guardar o score NCC de cada disparidade testada (um "plano" por disparidade)
    dmaps = np.zeros((m, n, steps))

    # Subtrai a média local de cada imagem (janela wid x wid)
    mean_l = ndimage.uniform_filter(im_l, wid)
    mean_r = ndimage.uniform_filter(im_r, wid)
    norm_l = im_l - mean_l
    norm_r = im_r - mean_r

    # Termo do denominador que só depende da imagem esquerda (não muda com a disparidade)
    s_l = ndimage.uniform_filter(norm_l * norm_l, wid)

    for d in range(steps):
        # Desloca a imagem direita d+start pixels para a direita (x2 = x1 - disparidade)
        norm_r_shift = np.roll(norm_r, d + start, axis=1)

        s   = ndimage.uniform_filter(norm_l * norm_r_shift, wid)                # numerador
        s_r = ndimage.uniform_filter(norm_r_shift * norm_r_shift, wid)          # denominador (direita)

        # O 1e-9 evita divisão por zero em regiões sem textura
        dmaps[:, :, d] = s / np.sqrt(np.abs(s_l * s_r) + 1e-9)

    # Para cada pixel escolhe a disparidade com o maior NCC
    best_map = np.argmax(dmaps, axis=2) + start

    return best_map

########################################################################################################################
# Plane sweeping com NCC e vizinhança ponderada por gaussiana
# Input/Output: iguais ao da função anterior (wid agora é o desvio padrão da gaussiana)

def plane_sweep_gauss(im_l, im_r, start, steps, wid):
    m, n = im_l.shape
    dmaps = np.zeros((m, n, steps))

    mean_l = ndimage.gaussian_filter(im_l, wid)
    mean_r = ndimage.gaussian_filter(im_r, wid)
    norm_l = im_l - mean_l
    norm_r = im_r - mean_r

    s_l = ndimage.gaussian_filter(norm_l * norm_l, wid)

    for d in range(steps):
        norm_r_shift = np.roll(norm_r, d + start, axis=1)

        s   = ndimage.gaussian_filter(norm_l * norm_r_shift, wid)
        s_r = ndimage.gaussian_filter(norm_r_shift * norm_r_shift, wid)

        dmaps[:, :, d] = s / np.sqrt(np.abs(s_l * s_r) + 1e-9)

    best_map = np.argmax(dmaps, axis=2) + start

    return best_map

########################################################################################################################
# Reconstrução 3D a partir de um sistema retificado
# Z = f.sx.b / (x1 - x2)   e   P1 = Z . K^-1 . p1
# Input: disp (mapa de disparidade), K (matriz intrínseca da câmera esquerda), fm (f.sx em pixels),
#        bl (baseline em mm), cores (imagem esquerda RGB), zmin, zmax (faixa de profundidade aceita, em mm),
#        roi (máscara booleana m x n com os pixels que devem ser reconstruídos)
# Output: P (3 x N, pontos 3D no referencial da câmera esquerda), C (N x 3, cor RGB de cada ponto)

def reconstruct_rectified(disp, K, fm, bl, cores, zmin, zmax, roi):
    m, n = disp.shape

    # Profundidade de cada pixel (disparidade zero seria Z infinito, então é descartada depois)
    Z = fm * bl / np.maximum(disp.astype(float), 1e-9)

    # Pixels da imagem esquerda em coordenadas homogêneas p1 = (x1, y1, 1)
    u, v = np.meshgrid(np.arange(n), np.arange(m))
    p1 = np.vstack((u.ravel(), v.ravel(), np.ones(m * n)))

    # P1 = Z . K^-1 . p1
    P = np.linalg.inv(K) @ p1 * Z.ravel()

    # Cor de cada ponto = cor do pixel correspondente da imagem esquerda
    C = cores.reshape(-1, 3) / 255.0

    # Mantém só os pontos dentro da faixa de profundidade esperada
    valido = (P[2, :] >= zmin) & (P[2, :] <= zmax) & roi.ravel()

    return P[:, valido], C[valido, :]

########################################################################################################################
# Plot da nuvem de pontos colorida
# Input: P (3 x N), C (N x 3), views (lista de (elevação, azimute)), nome (prefixo dos arquivos salvos)

def plot_point_cloud(P, C, views, nome):
    for i, (elev, azim) in enumerate(views):
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection='3d')
        ax.scatter(P[0, :], P[1, :], P[2, :], c=C, marker='.', s=6)
        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.set_zlabel('Z Label')
        ax.set_zlim(1000, 2000)
        ax.view_init(elev=elev, azim=azim)
        plt.savefig(f'{nome}_view{i+1}.png', dpi=130)

########################################################################################################################
# MAIN

# Leitura das imagens retificadas
IL = cv.imread('left.ppm')
IR = cv.imread('right.ppm')

if IL is None or IR is None:
    raise FileNotFoundError("Não foi possível abrir left.ppm / right.ppm")

gray_l = cv.cvtColor(IL, cv.COLOR_BGR2GRAY).astype(np.float32)
gray_r = cv.cvtColor(IR, cv.COLOR_BGR2GRAY).astype(np.float32)
cores  = cv.cvtColor(IL, cv.COLOR_BGR2RGB)      # cores usadas na nuvem de pontos
m, n = gray_l.shape

# Parâmetros de calibração (box_data.py)
fm = 403.657593       # f.sx em pixels
cx = 161.644318       # ponto principal x (pixels)
cy = 124.202080       # ponto principal y (pixels)
bl = 119.929          # baseline (mm)

K = np.array([[fm, 0, cx],
              [0, fm, cy],
              [0,  0,  1]])

# ROI opcional: se True, seleciona com o mouse uma região da imagem esquerda (Enter para confirmar)
USAR_ROI = False
if USAR_ROI:
    x, y, w, h = cv.selectROI(IL)
    cv.destroyAllWindows()
    mascara_roi = np.zeros((m, n), dtype=bool)
    mascara_roi[y:y+h, x:x+w] = True
else:
    mascara_roi = np.ones((m, n), dtype=bool)

# Faixa de disparidade: Z entre ~1000 e ~2000 mm  ->  d = f.sx.b / Z  ~  24 a 48 pixels
start = 16
steps = 40

# Mapas de disparidade
wid_ncc   = 11     # janela do NCC
wid_gauss = 3      # sigma do NCC com gaussiana
disp_ncc   = plane_sweep_ncc(gray_l, gray_r, start, steps, wid_ncc)
disp_gauss = plane_sweep_gauss(gray_l, gray_r, start, steps, wid_gauss)

# Escolha do método (o gaussiano apresentou um mapa mais suave e com menos ruído)
disp = disp_gauss

# Reconstrução da coordenada Z e dos pontos 3D
P, C = reconstruct_rectified(disp, K, fm, bl, cores, zmin=1000, zmax=2000, roi=mascara_roi)

print('Número de pontos reconstruídos:', P.shape[1])

# Figura 1: imagens originais e mapas de disparidade
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.add_subplot(2, 2, 1)
plt.title('Left image')
plt.imshow(cv.cvtColor(IL, cv.COLOR_BGR2RGB))
fig.add_subplot(2, 2, 2)
plt.title('Right image')
plt.imshow(cv.cvtColor(IR, cv.COLOR_BGR2RGB))
fig.add_subplot(2, 2, 3)
plt.title('Disparity map - NCC (window = %d)' % wid_ncc)
plt.imshow(disp_ncc, 'gray')
fig.add_subplot(2, 2, 4)
plt.title('Disparity map - NCC with Gaussian (sigma = %d)' % wid_gauss)
plt.imshow(disp_gauss, 'gray')
plt.savefig('disparity_maps.png', dpi=130)

# Figura 2: nuvem de pontos colorida em diferentes pontos de vista
plot_point_cloud(P, C, views=[(-75, -90), (-120, -90), (-170, -80)], nome='point_cloud')
plt.show()

########################################################################################################################
