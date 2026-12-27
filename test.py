import cv2
import pytesseract

img = cv2.imread('../../../Downloads/printed.png')
img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
denoised = cv2.fastNlMeansDenoising(gray, h=10)
thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
config = "--oem 3 --psm 6"
test = pytesseract.image_to_string(thresh, lang="nep", config=config)
print(test)