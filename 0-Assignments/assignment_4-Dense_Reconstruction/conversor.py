import cv2

img = cv2.imread("right.ppm")
cv2.imwrite("right.png", img)

img = cv2.imread("left.ppm")
cv2.imwrite("left.png", img)