# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# model = load_model("model/cnn_model.h5")

# labels = [
# 'A','B','C','D','E','F','G','H','I','K','L','M',
# 'N','O','P','Q','R','S','T','U','V','W','X','Y'
# ]

# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     frame = cv2.flip(frame, 1)

#     roi = frame[100:300, 100:300]
#     roi = cv2.resize(roi, (64,64))
#     roi = roi / 255.0
#     roi = np.expand_dims(roi, axis=0)

#     pred = model.predict(roi)
#     letter = labels[np.argmax(pred)]

#     cv2.putText(frame, letter, (50,50),
#                 cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)

#     cv2.rectangle(frame, (100,100), (300,300), (255,0,0), 2)

#     cv2.imshow("Prediction", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/cnn_model.h5")

# IMPORTANT (24 classes)
labels = [
'A','B','C','D','E','F','G','H','I','K','L','M',
'N','O','P','Q','R','S','T','U','V','W','X','Y'
]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    # ROI (box)
    roi = frame[100:300, 100:300]
    roi = cv2.resize(roi, (64,64))
    roi = roi / 255.0
    roi = np.expand_dims(roi, axis=0)

    pred = model.predict(roi, verbose=0)
    letter = labels[np.argmax(pred)]

    cv2.putText(frame, f"Prediction: {letter}", (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.rectangle(frame, (100,100), (300,300), (255,0,0), 2)

    cv2.imshow("Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()