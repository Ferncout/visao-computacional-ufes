# ==============================================================================
# ASSIGNMENT 4: 3D Reconstruction from a Rectified Stereo System
# NOME: Fernanda Coutinho Correa Calazans
# ANEXOS: left.ppm, right.ppm
# ==============================================================================

import os
import numpy as np
import cv2
from PIL import Image
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import ndimage, misc

########################################################################################################################
# Rotinas de disparidade fornecidas (depth_map.py), usadas sem alteração

def plane_sweep_ncc(im_l,im_r,start,steps,wid):
    """ Find disparity image using normalized cross-correlation. """
    m,n = im_l.shape
    
    # arrays to hold the different sums
    mean_l = np.zeros((m,n))
    mean_r = np.zeros((m,n))
    s = np.zeros((m,n))
    s_l = np.zeros((m,n))
    s_r = np.zeros((m,n))
    # array to hold depth planes
    dmaps = np.zeros((m,n,steps))
    
    # compute mean of patch
    ndimage.uniform_filter(im_l,wid,mean_l)
    ndimage.uniform_filter(im_r,wid,mean_r)
    
    # normalized images
    norm_l = im_l - mean_l
    norm_r = im_r - mean_r
    
    # try different disparities
    for displ in range(steps):
      # move left image to the right, compute sums
      
      ndimage.uniform_filter(norm_l*np.roll(norm_r,displ+start),wid,s) # sum nominator
      ndimage.uniform_filter(norm_l*norm_l,wid,s_l)		
      ndimage.uniform_filter(np.roll(norm_r,displ+start)*np.roll(norm_r,displ+start),wid,s_r) # sum denominator
      # store ncc scores			
      dmaps[:,:,displ] = s/np.sqrt(np.absolute(s_l*s_r))
      
      
    # pick best depth for each pixel
    best_map = np.argmax(dmaps,axis=2) + start
    
    return best_map

	
def plane_sweep_gauss(im_l,im_r,start,steps,wid):
    """ Find disparity image using normalized cross-correlation
    with Gaussian weighted neigborhoods. """
    m,n = im_l.shape
    
    # arrays to hold the different sums
    mean_l = np.zeros((m,n))
    mean_r = np.zeros((m,n))
    s = np.zeros((m,n))
    s_l = np.zeros((m,n))
    s_r = np.zeros((m,n))
    
    # array to hold depth planes
    dmaps = np.zeros((m,n,steps))
    
    # compute mean
    ndimage.gaussian_filter(im_l,wid,0,mean_l)
    ndimage.gaussian_filter(im_r,wid,0,mean_r)
    
    # normalized images
    norm_l = im_l - mean_l
    norm_r = im_r - mean_r
    
    # try different disparities
    for displ in range(steps):
      # move left image to the right, compute sums
      ndimage.gaussian_filter(norm_l*np.roll(norm_r,displ+start),wid,0,s)  # sum nominator
      ndimage.gaussian_filter(norm_l*norm_l,wid,0,s_l)	
      ndimage.gaussian_filter(np.roll(norm_r,displ+start)*np.roll(norm_r,displ+start),wid,0,s_r) # sum denominator
      
      # store ncc scores
      dmaps[:,:,displ] = s/np.sqrt(s_l*s_r)

      # pick best depth for each pixel
      best_map = np.argmax(dmaps,axis=2)+ start
    
    
    return best_map

########################################################################################################################
# Leitura das imagens e parâmetros de calibração (box_data.py)

# Read images
# As imagens são procuradas na mesma pasta deste arquivo (e não na pasta de onde o VS Code executa)
pasta = os.path.dirname(os.path.abspath(__file__))
IL = cv2.imread(os.path.join(pasta, 'left.ppm'))   # left image
IR = cv2.imread(os.path.join(pasta, 'right.ppm'))  # right image

if IL is None or IR is None:
    raise FileNotFoundError('left.ppm e right.ppm precisam estar na mesma pasta que ' + os.path.basename(__file__))
gray1 = cv2.cvtColor(IL, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(IR, cv2.COLOR_BGR2GRAY)

# intrinsic parameter matrix
fm = 403.657593 # Focal distantce in pixels
cx = 161.644318 # Principal point - x-coordinate (pixels) 
cy = 124.202080 # Principal point - y-coordinate (pixels) 
bl = 119.929 # baseline (mm)

# para a câmera esquerda (a imagem de referência da reconstrução)
left_k = np.array([[fm, 0, cx],[0, fm, cy],[0, 0, 1.0000]])

# Extrinsic parameters
T = np.array([-bl, 0, 0]) 
R = np.array([[ 1,0,0],[ 0,1,0],[0,0,1]])

print('Intrinsic Paramenters')
print('Left_K:\n', left_k)
print('Extrinsic Paramenters')
print('R:\n', R)
print('T:\n', T)

########################################################################################################################
# Mapa de disparidade (mesmo formato do depth_map.py)

im_l = np.array(gray1,'f')
im_r = np.array(gray2,'f')
m,n = im_l.shape
print(m,n)

# starting displacement and steps
# Pela Aula 10: Z = f.sx.b/(x1-x2)  ->  x1-x2 = f.sx.b/Z
# A faixa de profundidade esperada da cena define a faixa de disparidades testadas
Z_ini = 1000    # profundidade mínima da cena (mm)
Z_final = 2000  # profundidade máxima da cena (mm)
start = int(np.floor(fm*bl/Z_final))
steps = int(np.ceil(fm*bl/Z_ini)) - start + 1
print('Disparidades testadas: de', start, 'até', start+steps-1)

# width for ncc
wid1 = 11
wid2 = 3
res1 = plane_sweep_ncc(im_l,im_r,start,steps,wid1)
res2 = plane_sweep_gauss(im_l,im_r,start,steps,wid2)

# O programa abre 5 janelas no total (2 de disparidade + 3 vistas da nuvem de pontos).
# Cada uma tem um título dentro da figura e na barra da janela dizendo o que ela mostra.

def titulo_janela(fig, texto):
    # Nome na barra da janela (alguns backends do matplotlib não permitem, por isso o try)
    try:
        fig.canvas.manager.set_window_title(texto)
    except Exception:
        pass

# Janela 1 de 5: mapa de disparidade calculado com NCC (janela uniforme wid1 x wid1).
# O enunciado pede para calcular e exibir o mapa de disparidade e para testar os dois métodos
# (NCC e NCC com gaussiana) antes de escolher qual usar na reconstrução.
fig = plt.figure()
titulo_janela(fig, 'Janela 1/5 - Disparidade (NCC)')
plt.title('Janela 1/5 - Mapa de disparidade (x1 - x2, em pixels)\nMétodo: NCC com janela uniforme %dx%d' % (wid1,wid1))
plt.imshow(res1,'gray')

# Janela 2 de 5: mesmo mapa, mas com NCC ponderado por gaussiana (sigma = wid2).
# Existe para comparar com a janela 1: tons mais claros = disparidade maior = objeto mais perto.
fig = plt.figure()
titulo_janela(fig, 'Janela 2/5 - Disparidade (NCC gaussiana)')
plt.title('Janela 2/5 - Mapa de disparidade (x1 - x2, em pixels)\nMétodo: NCC com gaussiana (sigma = %d)' % wid2)
plt.imshow(res2,'gray')

# Método escolhido para a reconstrução (res2: menos ruído nas regiões sem textura)
disp = res2

########################################################################################################################
# ROI (opcional): reconstruir só uma parte da imagem esquerda

USAR_ROI = False    # True para selecionar a região com o mouse (Enter para confirmar)

if USAR_ROI:
    roi = cv2.selectROI(IL)
    cv2.destroyAllWindows()
    x0, y0, w, h = roi
else:
    x0, y0, w, h = 0, 0, n, m   # imagem inteira

########################################################################################################################
# Reconstrução 3D pelo método do sistema retificado (Aula 10)
#   Z  = f.sx.b / (x1 - x2)
#   P1 = Z . K^-1 . p1

# Pixels da imagem esquerda: p1 = (x1, y1, 1)
X,Y = np.meshgrid(np.arange(n),np.arange(m))
xpL = np.reshape(X, m*n)
ypL = np.reshape(Y, m*n)
disp_v = np.reshape(disp, m*n)

# Calculate depths. Remember z = f*sx*b/disp
z = fm * bl / disp_v

# Filter erroneous depths: só profundidades positivas e dentro da ROI
dentro_roi = (xpL >= x0) & (xpL < x0+w) & (ypL >= y0) & (ypL < y0+h)
good = np.where((z>0) & (z<10000) & dentro_roi)

xpL = xpL[good]
ypL = ypL[good]
z3d = z[good]

# Calculate the other 3D coordinates: P1 = Z K^-1 p1
p1 = np.vstack((xpL, ypL, np.ones(xpL.shape[0])))
P1 = z3d * (np.linalg.inv(left_k) @ p1)
x3d = P1[0,:]
y3d = P1[1,:]
z3d = P1[2,:]

# Cor de cada ponto = cor do pixel correspondente na imagem esquerda
IL_rgb = cv2.cvtColor(IL, cv2.COLOR_BGR2RGB)
pixel_color = IL_rgb[ypL, xpL]

# Mantém só os pontos dentro dos limites mostrados no gráfico (como nos Results)
dentro = (np.abs(x3d) <= 500) & (np.abs(y3d) <= 500) & (z3d >= 1000) & (z3d <= 2000)
x3d = x3d[dentro]
y3d = y3d[dentro]
z3d = z3d[dentro]
pixel_color = pixel_color[dentro]

print('Número de pontos reconstruídos:', z3d.shape[0])

########################################################################################################################
# Nuvem de pontos colorida (três pontos de vista, parecidos com Result01, Result02 e Result03)

# O enunciado diz que a reconstrução deve ser parecida com Result01, Result02 e Result03, que são
# a MESMA nuvem de pontos vista de três ângulos diferentes. Por isso há uma janela para cada ângulo
# (elevação, azimute, descrição). Os pontos são idênticos nas três, só muda o ponto de vista da câmera virtual.
vistas = [(-75, -90,  'de frente (similar ao Result01)'),
          (-45, -120, 'inclinada (similar ao Result02)'),
          (10, -170,  'de lado (similar ao Result03)')]

for k,(elev,azim,descricao) in enumerate(vistas):
    # Janelas 3, 4 e 5 de 5: nuvem de pontos 3D colorida (cada ponto com a cor do pixel da imagem esquerda)
    # Plot 3D points with their original colors from the image
    fig = plt.figure(figsize=(10,10))
    titulo_janela(fig, 'Janela %d/5 - Nuvem de pontos, vista %d' % (k+3, k+1))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x3d, y3d, z3d, c=pixel_color/255.0)
    ax.set_title('Janela %d/5 - Nuvem de pontos 3D, vista %d: %s\n(mesma reconstrução, ângulo diferente: elev=%d, azim=%d)'
                 % (k+3, k+1, descricao, elev, azim))
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')
    ax.set_xlim(-500,500)
    ax.set_ylim(-500,500)
    ax.set_zlim(1000,2000)
    ax.view_init(elev=elev,azim=azim)
    plt.savefig(os.path.join(pasta, 'point_cloud_view%d.png' % (k+1)), dpi=130)

plt.show()

########################################################################################################################
