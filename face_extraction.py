import cv2
import os

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_face(image_path, save_cropped_path=None):
    """
    Detects face in an image and extracts the left cheek region.
    Returns cropped left cheek image and filename for visualization.
    """
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not read the image:", image_path)
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
    )

    if len(faces) == 0:
        print("❌ No face detected.")
        return None, None

    # Take the first detected face
    x, y, w, h = faces[0]

    # ---- Left Cheek Region ----
    # Left cheek: from the person's perspective (right side of the image)
    cheek_x1 = int(x + 0.15 * w)       # 15% from left of face
    cheek_x2 = int(x + 0.50 * w)       # middle of face
    cheek_y1 = int(y + 0.55 * h)       # lower half
    cheek_y2 = int(y + 0.80 * h)       # slightly above chin

    cheek_img = img[cheek_y1:cheek_y2, cheek_x1:cheek_x2]

    if cheek_img.size == 0:
        print("❌ Cheek crop failed.")
        return None, None

    boxed_filename = None
    # Save visualization
    if save_cropped_path:
        boxed_img = img.copy()
        cv2.rectangle(boxed_img, (cheek_x1, cheek_y1), (cheek_x2, cheek_y2), (0, 255, 0), 2)
        cv2.imwrite(save_cropped_path, boxed_img)
        boxed_filename = os.path.basename(save_cropped_path)

    return cheek_img, boxed_filename
