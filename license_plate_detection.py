import csv
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from collections import defaultdict, deque

#Initialize YOLO and OCR

model = YOLO("license_plate_best.pt")
reader = easyocr.Reader(['en'], gpu=False)

plate_pattern = re.compile(r"[A-Z0-9]{5,10}")

#Correction Logic

def correct_plate_format(ocr_text):

    ocr_text = ocr_text.upper().replace(" ","")
    return ocr_text
    

#OCR helper function (EasyOCR only)

def recognize_plate(plate_crop):
    if plate_crop.size == 0:
        return ""
    
    #preprocess for OCR
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plate_resized = cv2.resize(thresh, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    try:
        ocr_result = reader.readtext(
            plate_resized, detail=0, allowlist = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
        if len(ocr_result) > 0:
            candidate = correct_plate_format(ocr_result[0])
            if candidate and plate_pattern.match(candidate):
                return candidate
    except:
        pass

    return ""

#number plate stabilization buffer
plate_history = defaultdict(lambda: deque(maxlen=10)) #last 10 predictions per box
plate_final = {}

def get_box_id(x1, y1, x2, y2):
    return f"{int(x1/10)}_{int(y1/10)}_{int(y2/10)}"

def get_stable_plate(box_id, new_text):
    if new_text:
        plate_history[box_id].append(new_text)

        most_common = max(set(plate_history[box_id]), key
            =plate_history[box_id].count)
        plate_final[box_id] = most_common
    return plate_final.get(box_id, "")

#video for inferencing
input_video = "temp_video.mp4"
output_video = "output_with_licensev3.mp4"

cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc,
                         cap.get(cv2.CAP_PROP_FPS),
                         (int(cap.get(3)), int(cap.get(4))))
CONF_THRESH = 0.3

# CSV setup
csv_file = open("detected_plates.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Plate Number", "Frame"])

#OPERATING FRAME BY FRAME
frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

   
    print("Processing frame...")

    results = model(frame, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf.cpu().numpy()[0])
            if conf < CONF_THRESH:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
            plate_crop = frame[y1:y2, x1:x2]
            # skip very small plates
            if plate_crop.shape[0] < 30 or plate_crop.shape[1] < 80:
                continue

            #OCR with correction
            text = recognize_plate(plate_crop)

            #stabilize text using history
            box_id = get_box_id(x1, y1, x2, y2)
            stable_text = get_stable_plate(box_id, text)

            #draw simple rectangle around license plate
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 4)

            #show recognized plate text above overlay
            if stable_text:
                cv2.putText(frame, stable_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                csv_writer.writerow([stable_text, frame_count])
                
                        
    out.write(frame)

    # cv2.imshow("Annoated Video", frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #    break

    # close all
cap.release()
out.release()
csv_file.close()
# cv2.destroyAllWindows()

print("Annotated video saved as", output_video)
