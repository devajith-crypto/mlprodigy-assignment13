import cv2
import numpy as np

img=cv2.imread('wc.jpeg')
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

sobelx=cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=5)
sobely=cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=5)

magnitude=np.sqrt(sobelx**2+sobely**2)
magnitude=cv2.normalize(magnitude,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U)
magnitude=magnitude.astype(np.uint8)

cv2.imwrite("Edges.png",magnitude)

cv2.imshow("Original",img)
cv2.imshow("Grayscale",gray)
cv2.imshow("Sobel X",cv2.convertScaleAbs(sobelx))
cv2.imshow("Sobel Y",cv2.convertScaleAbs(sobely))
cv2.imshow("Edges",magnitude)
cv2.waitKey(0)
cv2.destroyAllWindows()
