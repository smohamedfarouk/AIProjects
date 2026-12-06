import cv2

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

marker = cv2.aruco.generateImageMarker(
    dictionary, 1, 600
)

marker = cv2.copyMakeBorder(
    marker, 100, 100, 100, 100,
    cv2.BORDER_CONSTANT, value=255
)

cv2.imwrite("glasses_marker.png", marker)