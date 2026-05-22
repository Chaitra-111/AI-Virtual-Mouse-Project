import cv2
from cvzone.HandTrackingModule import HandDetector
import pyautogui
import time

# Webcam
cap = cv2.VideoCapture(0)

# Set webcam size
cap.set(3, 1280)
cap.set(4, 720)

# Hand detector
detector = HandDetector(
    detectionCon=0.8,
    maxHands=1
)

# Screen size
screen_width, screen_height = pyautogui.size()

# FPS variables
previous_time = 0

# Prevent fail-safe interruption
pyautogui.FAILSAFE = False

while True:

    # Read webcam frame
    success, frame = cap.read()

    if not success:
        break

    # Flip webcam
    frame = cv2.flip(frame, 1)

    # Detect hands
    hands, frame = detector.findHands(frame)

    frame_height, frame_width, _ = frame.shape

    if hands:

        # First hand
        hand = hands[0]

        # Landmark list
        lmList = hand["lmList"]

        # -----------------------------
        # INDEX FINGER
        # -----------------------------
        index_x, index_y = lmList[8][0], lmList[8][1]

        # Draw circle on index finger
        cv2.circle(frame, (index_x, index_y), 12, (0,255,0), -1)

        # Convert webcam coordinates to screen coordinates
        screen_x = screen_width / frame_width * index_x
        screen_y = screen_height / frame_height * index_y

        # Smooth mouse movement
        pyautogui.moveTo(screen_x, screen_y, duration=0.02)

        # -----------------------------
        # THUMB
        # -----------------------------
        thumb_x, thumb_y = lmList[4][0], lmList[4][1]

        # Draw thumb point
        cv2.circle(frame, (thumb_x, thumb_y), 12, (255,0,0), -1)

        # -----------------------------
        # LEFT CLICK
        # -----------------------------
        left_click_distance = abs(index_x - thumb_x)

        if left_click_distance < 20:

            cv2.putText(
                frame,
                "LEFT CLICK",
                (50,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                3
            )

            pyautogui.click()
            pyautogui.sleep(1)

        # -----------------------------
        # MIDDLE FINGER
        # -----------------------------
        middle_x, middle_y = lmList[12][0], lmList[12][1]

        # Draw middle finger point
        cv2.circle(frame, (middle_x, middle_y), 12, (0,0,255), -1)

        # -----------------------------
        # RIGHT CLICK
        # -----------------------------
        right_click_distance = abs(middle_x - thumb_x)

        if right_click_distance < 20:

            cv2.putText(
                frame,
                "RIGHT CLICK",
                (50,150),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                3
            )

            pyautogui.rightClick()
            pyautogui.sleep(1)

        # -----------------------------
        # SCROLL FEATURE
        # -----------------------------
        if index_y < 150:

            cv2.putText(
                frame,
                "SCROLL UP",
                (50,200),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,0),
                3
            )

            pyautogui.scroll(200)

        elif index_y > 500:

            cv2.putText(
                frame,
                "SCROLL DOWN",
                (50,250),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,0),
                3
            )

            pyautogui.scroll(-200)

    # -----------------------------
    # FPS DISPLAY
    # -----------------------------
    current_time = time.time()

    fps = 1 / (current_time - previous_time)

    previous_time = current_time

    cv2.putText(
        frame,
        f'FPS: {int(fps)}',
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,255),
        2
    )

    # -----------------------------
    # SHOW WINDOW
    # -----------------------------
    cv2.imshow("AI Virtual Mouse", frame)

    # ESC to exit
    if cv2.waitKey(1) == 27:
        break

# Release resources
cap.release()
cv2.destroyAllWindows()